"""Taxas do mercado secundário por título e vencimento (BCB/Demab, negócios definitivos no Selic).
LTN: taxa implícita no PU médio. NTN-F e NTN-B: TIR do PU médio (NTN-B: cotação = PU / valor par (VNA)).
Contagem em dias úteis do calendário ANBIMA (pacote bizdays). Saída: secundario_bcb.csv
Validação: compara a TIR calculada da LTN com a TAXA MED publicada e com as taxas do Tesouro Direto."""
import pandas as pd, numpy as np, zipfile, io, glob, os
from bizdays import Calendar
from scipy.optimize import brentq
RAW = '../dados_brutos/leiloes_bcb'
cal = Calendar.load(name='ANBIMA')
# business-day ordinal for fast du counting
dias = pd.date_range('2008-01-01', '2080-12-31')
isb = np.array([cal.isbizday(d) for d in dias.date])
ordn = pd.Series(np.cumsum(isb), index=dias)
def du(a, b): return ordn.reindex(pd.DatetimeIndex(b)).values - ordn.reindex(pd.DatetimeIndex(a)).values

fr = []
for f in sorted(glob.glob(f'{RAW}/bcb_negociacoes/NegT*.ZIP')):
    z = zipfile.ZipFile(f)
    x = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), sep=';', decimal=',', encoding='latin1', dtype={'CODIGO': str})
    fr.append(x[x.CODIGO.isin(['100000', '950199', '760199', '210100'])])   # séries ofertadas em leilão (exclui NTN-B 760197/760198 etc.)
N = pd.concat(fr)
N['data'] = pd.to_datetime(N['DATA MOV'], dayfirst=True); N['venc'] = pd.to_datetime(N.VENCIMENTO, dayfirst=True)
N = N[(N.venc > N.data) & (N['PU MED'] > 0)].copy()
# só as datas necessárias: dia do leilão e os 5 dias úteis anteriores
L = pd.read_csv('leiloes_painel_did.csv', parse_dates=['data'])
need = set()
for d in L.data.unique():
    for k in range(0, 6): need.add(pd.Timestamp(cal.offset(pd.Timestamp(d).date(), -k)))
N = N[N.data.isin(need)].copy()
print('linhas (títulos x dias) usadas:', len(N), '| duplicatas data-título-venc:', int(N.duplicated(['data', 'SIGLA', 'venc']).sum()))
N['du'] = du(N.data, N.venc)

def fluxos(sig, d, v):
    """coupon dates (semiannual, going back from maturity) after d; returns du array and cash flows per 100/1000"""
    cds = [v]; k = 1
    while True:
        c = v - pd.DateOffset(months=6 * k)
        if c <= d: break
        cds.append(c); k += 1
    cds = sorted(cds)
    if sig == 'NTN-F': cf = np.full(len(cds), 1000 * (1.10 ** .5 - 1)); cf[-1] += 1000
    else:              cf = np.full(len(cds), 100 * (1.06 ** .5 - 1)); cf[-1] += 100
    adj = [pd.Timestamp(cal.adjust_next(c.date())) for c in cds]
    return du([d] * len(adj), adj), cf

def tir(sig, d, v, preco):
    t, cf = fluxos(sig, d, v); t = t / 252
    f = lambda y: (cf / (1 + y) ** t).sum() - preco
    try: return brentq(f, -0.5, 2.0)
    except ValueError: return np.nan

y = np.full(len(N), np.nan)
ltn = (N.SIGLA == 'LTN').values; lft = (N.SIGLA == 'LFT').values
y[lft] = N['TAXA MED'].values[lft] / 100   # LFT: deságio médio publicado (% a.a.)
y[ltn] = (1000 / N['PU MED'].values[ltn]) ** (252 / np.maximum(N.du.values[ltn], 1)) - 1
for i in np.where(~ltn & ~lft)[0]:
    r = N.iloc[i]
    preco = r['PU MED'] if r.SIGLA == 'NTN-F' else 100 * r['PU MED'] / r['VALOR PAR']
    y[i] = tir(r.SIGLA, r.data, r.venc, preco)
N['tir'] = y
S = N.rename(columns={'SIGLA': 'titulo', 'NUM DE OPER': 'n_oper', 'QUANT NEGOCIADA': 'q_neg', 'TAXA MED': 'taxa_med_pub'})
S = S[['data', 'titulo', 'venc', 'du', 'n_oper', 'q_neg', 'PU MIN', 'PU MED', 'PU MAX', 'taxa_med_pub', 'tir']]
S.to_csv('secundario_bcb.csv', index=False)

# ---- validation
v = S[S.titulo == 'LTN'].dropna(subset=['taxa_med_pub'])
print('LTN: TIR calculada vs TAXA MED publicada | corr', round(np.corrcoef(v.tir * 100, v.taxa_med_pub)[0, 1], 5),
      '| dif. mediana (p.b.)', round(((v.tir * 100 - v.taxa_med_pub) * 100).median(), 2))
T = pd.read_csv(f'{RAW}/tesouro_direto_taxas.csv', sep=';', decimal=',')
T['titulo'] = T['Tipo Titulo'].map({'Tesouro Prefixado': 'LTN', 'Tesouro Prefixado com Juros Semestrais': 'NTN-F', 'Tesouro IPCA+ com Juros Semestrais': 'NTN-B'})
T = T.dropna(subset=['titulo'])
T['data'] = pd.to_datetime(T['Data Base'], dayfirst=True); T['venc'] = pd.to_datetime(T['Data Vencimento'], dayfirst=True)
T['td_venda'] = T['Taxa Venda Manha'] / 100
m = S.merge(T[['data', 'titulo', 'venc', 'td_venda']], on=['data', 'titulo', 'venc'])
m = m[m.n_oper >= 5]
for t, g in m.groupby('titulo'):
    print(f'{t}: secundário BCB x Tesouro Direto (taxa de resgate) | N {len(g)} | corr {np.corrcoef(g.tir, g.td_venda)[0,1]:.4f} | dif. mediana {1e4*(g.tir-g.td_venda).median():.1f} p.b.')
print('cobertura: linhas', len(S), '| TIR faltante', int(S.tir.isna().sum()))

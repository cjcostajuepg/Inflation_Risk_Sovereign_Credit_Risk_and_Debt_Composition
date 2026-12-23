"""Inflação implícita diária (3 e 5 anos), 2009-2026, a partir dos negócios definitivos no Selic (todos os dias úteis).
Mesmo cálculo de TIR de 4_leiloes_did/09_secundario_bcb.py e mesmas curvas de Nelson-Siegel de 03_bei_selic.py.
Saída: bei_diaria.csv (data, nom_5a, real_5a, bei_5a, bei_3a, n_pre, n_ntnb)."""
import pandas as pd, numpy as np, zipfile, io, glob
from bizdays import Calendar
from scipy.optimize import brentq
RAW = '../dados_brutos/leiloes_bcb'
cal = Calendar.load(name='ANBIMA')
dias = pd.date_range('2008-01-01', '2080-12-31')
ordn = pd.Series(np.cumsum([cal.isbizday(d) for d in dias.date]), index=dias)
def du(a, b): return ordn.reindex(pd.DatetimeIndex(b)).values - ordn.reindex(pd.DatetimeIndex(a)).values
fr = []
for f in sorted(glob.glob(f'{RAW}/bcb_negociacoes/NegT*.ZIP')):
    z = zipfile.ZipFile(f)
    x = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), sep=';', decimal=',', encoding='latin1', dtype={'CODIGO': str})
    fr.append(x[x.CODIGO.isin(['100000', '950199', '760199'])])
N = pd.concat(fr)
N['data'] = pd.to_datetime(N['DATA MOV'], dayfirst=True); N['venc'] = pd.to_datetime(N.VENCIMENTO, dayfirst=True)
N = N[(N.venc > N.data) & (N['PU MED'] > 0) & (N['NUM DE OPER'] >= 3)].copy()
N['du'] = du(N.data, N.venc); N = N[N.du >= 63]
adj_cache = {}
def adj(c):
    if c not in adj_cache: adj_cache[c] = pd.Timestamp(cal.adjust_next(c.date()))
    return adj_cache[c]
def tir(sig, d, v, preco):
    cds = [v]; k = 1
    while True:
        c = v - pd.DateOffset(months=6 * k)
        if c <= d: break
        cds.append(c); k += 1
    cds = sorted(cds)
    cf = np.full(len(cds), 1000 * (1.10 ** .5 - 1) if sig == 'NTN-F' else 100 * (1.06 ** .5 - 1)); cf[-1] += 1000 if sig == 'NTN-F' else 100
    t = du([d] * len(cds), [adj(c) for c in cds]) / 252
    f = lambda y: (cf / (1 + y) ** t).sum() - preco
    try: return brentq(f, -0.5, 2.0)
    except ValueError: return np.nan
y = np.full(len(N), np.nan)
ltn = (N.SIGLA == 'LTN').values
y[ltn] = (1000 / N['PU MED'].values[ltn]) ** (252 / N.du.values[ltn]) - 1
for i in np.where(~ltn)[0]:
    r = N.iloc[i]
    preco = r['PU MED'] if r.SIGLA == 'NTN-F' else 100 * r['PU MED'] / r['VALOR PAR']
    y[i] = tir(r.SIGLA, r.data, r.venc, preco)
N['tir'] = y; N = N[(N.tir > 0) & (N.tir < 0.5)]
N['t'] = N.du / 252
def ns(t, lam):
    f1 = (1 - np.exp(-lam * t)) / (lam * t); return np.column_stack([np.ones_like(t), f1, f1 - np.exp(-lam * t)])
def ajusta(g, lam):
    if len(g) < 4 or g.t.max() < 4: return None
    X = ns(g.t.values, lam); w = np.sqrt(g['NUM DE OPER'].values)
    b = np.linalg.lstsq(X * w[:, None], 100 * g.tir.values * w, rcond=None)[0]
    return ns(np.array([3.0, 5.0]), lam) @ b
out = []
for d, g in N.groupby('data'):
    pre = g[g.SIGLA.isin(['LTN', 'NTN-F'])]; rb = g[g.SIGLA == 'NTN-B']
    a, b = ajusta(pre, 0.5), ajusta(rb, 0.4)
    if a is None or b is None: continue
    out.append(dict(data=d, nom_3a=a[0], nom_5a=a[1], real_3a=b[0], real_5a=b[1], n_pre=len(pre), n_ntnb=len(rb)))
D = pd.DataFrame(out)
for h in ['3a', '5a']: D[f'bei_{h}'] = 100 * ((1 + D[f'nom_{h}'] / 100) / (1 + D[f'real_{h}'] / 100) - 1)
D.to_csv('bei_diaria.csv', index=False)
M = pd.read_csv('bei_selic_mensal.csv'); 
print('dias:', len(D), D.data.min(), D.data.max())
print('dp da variação diária do bei_5a (p.b.):', round(100 * D.bei_5a.diff().std(), 1))

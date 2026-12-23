"""Robustez da decomposição do risco soberano em componente comum e idiossincrático.
Principal: CDS de 5 anos do México, África do Sul, Indonésia e Turquia. Alternativas: só México e
África do Sul; acréscimo do Egito (desde 2011); primeiro componente principal dos quatro pares;
acréscimo do VIX (FRED); só o VIX.
Para cada decomposição: R² diário e em 5 dias, correlação do componente idiossincrático com o
original, DiD nos leilões com a janela semanal do choque (Tabela 3) e 2SLS semanal com a surpresa de CDS nos eventos fiscais (Tabela 8).
Saída: decomposicao_alternativa.csv"""
import pandas as pd, numpy as np, statsmodels.api as sm, warnings, os
from linearmodels.iv.absorbing import AbsorbingLS
from linearmodels.iv import IV2SLS
warnings.filterwarnings('ignore')
U = '../dados_brutos/'
def rd(f):
    d = pd.read_csv(U + f, encoding='utf-8-sig'); d['data'] = pd.to_datetime(d.Date, format='%m/%d/%Y')
    d = d.sort_values('data').drop_duplicates('data').set_index('data')
    return pd.to_numeric(d.Price.astype(str).str.replace(',', ''), errors='coerce')
D = pd.read_csv('cds_br_mx_za_diario_limpo.csv', parse_dates=['data']).set_index('data')
D['eg'] = rd('EGGV5YUSAC_Overview.csv').reindex(D.index).ffill(limit=5)
for c in ['eg']:                        # mesmo filtro de falhas revertidas no dia seguinte
    x = np.log(D[c]); j = x.diff(); r1 = x.shift(-1) - x
    f = (j.abs() > .2) & (np.sign(r1) == -np.sign(j)) & (r1.abs() > .9 * j.abs())
    D.loc[f, c] = np.nan; D[c] = D[c].ffill()
V = pd.to_numeric(pd.read_csv(U + 'VIXCLS.csv', parse_dates=['observation_date']).set_index('observation_date').VIXCLS, errors='coerce')
D['vix'] = V.reindex(D.index).ffill(limit=3); FIM_VIX = V.dropna().index.max()
d = D.diff(); d = d[d.index >= '2009-01-01']
d.loc[d.index < '2011-01-01', 'eg'] = np.nan      # Egito: 76-86% de dias sem negociação em 2008-2010
z = d[['mx', 'za', 'id', 'tr']].dropna(); z = (z - z.mean()) / z.std()
w = np.linalg.eigh(np.cov(z.T))[1][:, -1]; w *= np.sign(w.sum()); d['pc4'] = (z @ w).reindex(d.index)

def decomp(cols, dd):
    X = pd.concat([dd[c] for c in cols] + [dd[c].shift(1).rename(c + '_l') for c in cols], axis=1)
    m = sm.OLS(dd.br, sm.add_constant(X), missing='drop').fit()
    fit = (m.fittedvalues - m.params['const']).reindex(dd.index)
    return pd.DataFrame({'br': dd.br, 'global': fit, 'idio': dd.br - fit}).dropna(), m.rsquared

L0 = pd.read_csv('leiloes_painel_did.csv', parse_dates=['data'])
L0['t0'] = L0.groupby('semana').data.transform('min')   # janela semanal: antes do primeiro leilão da semana
def did(comp, since=None):
    bd = comp.index; cs = comp.cumsum(); X = L0[(L0.data >= bd[6]) & (L0.data <= bd[-1])].copy()
    def win(dt, col):
        i = bd.searchsorted(dt); return np.nan if i - 6 < 0 or i >= len(bd) else cs[col].iloc[i - 1] - cs[col].iloc[i - 6]
    for col in ['global', 'idio']: X[f'pre_{col}'] = [win(t, col) for t in X.t0]
    X = X.dropna(subset=['pre_idio'])
    if since: X = X[X.ano >= since]
    for tag, v in [('idio', 'pre_idio'), ('glob', 'pre_global')]:
        for c in ['PRE', 'INF']: X[f'{tag}_x_{c}'] = X[v] / 10 * (X.classe == c)
    xs = ['idio_x_PRE', 'idio_x_INF', 'glob_x_PRE', 'glob_x_INF', 'log_oferta']
    a = pd.DataFrame({k: pd.Categorical(X[k]) for k in ['semana', 'classe_ano', 'prazo_b']}, index=X.index)
    return AbsorbingLS(X.aceite, X[xs], absorb=a).fit(cov_type='clustered', clusters=pd.Categorical(X.semana).codes)

# 2SLS semanal dos eventos fiscais (mesma construção de 5_eventos_fiscais/04, só a especificação base)
src = open('../5_eventos_fiscais/04_identificacao_robusta.py').read().split("rows = []")[0]
src = src.replace("'leiloes_com_eventos.csv'", "'../5_eventos_fiscais/leiloes_com_eventos.csv'") \
         .replace("'calendario_eventos_fiscais.csv'", "'../5_eventos_fiscais/calendario_eventos_fiscais.csv'") \
         .replace("pd.read_csv('../4_leiloes_did/cds_br_decomposicao_diaria.csv', parse_dates=['data'])", "COMP.reset_index()")
def iv_eventos(comp):
    g = {'COMP': comp.rename_axis('data')}; exec(src, g)
    out = {}
    for y in ['of_fin_cond', 'ven_fin_cond']:
        dd, X = g['design'](y); zz = dd['s_fiscal']
        r = IV2SLS(dd[y], X, dd[['d_idio']], zz.to_frame('z')).fit(cov_type='kernel', kernel='bartlett', bandwidth=4)
        out[y] = (10 * r.params['d_idio'], 10 * r.std_errors['d_idio'])
    return out

base, _ = decomp(['mx', 'za', 'id', 'tr'], d)
rows = []
for nome, cols, ini, fim in [('México, África do Sul, Indonésia e Turquia (principal)', ['mx', 'za', 'id', 'tr'], None, None),
                             ('Só México e África do Sul', ['mx', 'za'], None, None),
                             ('Quatro pares + Egito (desde 2011)', ['mx', 'za', 'id', 'tr', 'eg'], '2011-01-01', None),
                             ('Primeiro componente principal dos quatro pares', ['pc4'], None, None),
                             ('Quatro pares + VIX (até ago/2026)', ['mx', 'za', 'id', 'tr', 'vix'], None, FIM_VIX),
                             ('Só VIX (até ago/2026)', ['vix'], None, FIM_VIX)]:
    dd = d.copy()
    if ini: dd = dd[dd.index >= ini]
    if fim is not None: dd = dd[dd.index <= fim]
    comp, r2 = decomp(cols, dd); s5 = comp.rolling(5).sum()
    rec = dict(decomposicao=nome, r2_diario=r2, r2_5dias=s5.br.corr(s5['global'])**2,
               corr_idio_principal=comp.idio.corr(base.idio.reindex(comp.index)))
    for am, since in [('todos', None), ('2013', 2013)]:
        r = did(comp, since)
        rec.update({f'did_idio_{am}': r.params['idio_x_PRE'], f'did_idio_ep_{am}': r.std_errors['idio_x_PRE'],
                    f'did_comum_{am}': r.params['glob_x_PRE'], f'did_comum_ep_{am}': r.std_errors['glob_x_PRE'], f'N_{am}': int(r.nobs)})
    iv = iv_eventos(comp)
    rec.update(iv_oferta=iv['of_fin_cond'][0], iv_oferta_ep=iv['of_fin_cond'][1], iv_vendas=iv['ven_fin_cond'][0], iv_vendas_ep=iv['ven_fin_cond'][1])
    rows.append(rec)
R = pd.DataFrame(rows); R.to_csv('decomposicao_alternativa.csv', index=False)
pd.set_option('display.width', 250); print(R.round(3).T.to_string())

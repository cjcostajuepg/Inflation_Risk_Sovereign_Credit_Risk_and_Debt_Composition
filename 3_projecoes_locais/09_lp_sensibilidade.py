"""Sensibilidade das projeções locais com choque idiossincrático (Tabela 4) a escolhas de especificação:
número de defasagens, controles, ordenação, amostra, janela de Newey-West e inferência por bootstrap
em blocos. Desfechos: LFT na oferta e nas vendas, h = 0 e 1."""
import pandas as pd, numpy as np, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore')
src = open('03_lp_choque_depurado.py').read().split("CTRL=['d_selic'")[0]
exec(src)                                    # base, choques e função lp()
RNG = np.random.default_rng(20261202); CTRL = ['d_selic', 'd_expinf', 'dlog_fx']

def lp_one(df, y, shock, controls, p=3, h=0, contemp=True, nw=None, boot=0):
    d = pd.DataFrame({'dy': df[y].shift(-h) - df[y].shift(1), 's': df[shock]})
    for k in range(1, p + 1):
        d[f'y_l{k}'] = df[y].shift(k); d[f's_l{k}'] = df[shock].shift(k)
        for c in controls: d[f'{c}_l{k}'] = df[c].shift(k)
    if contemp:
        for c in controls: d[c] = df[c]
    d = d.dropna()
    X = sm.add_constant(d.drop(columns='dy'))
    r = sm.OLS(d.dy, X).fit(cov_type='HAC', cov_kwds={'maxlags': nw if nw else h + 1})
    out = dict(b=r.params['s'] * SCALE, se=r.bse['s'] * SCALE, p=r.pvalues['s'], n=int(r.nobs))
    if boot:   # bootstrap em blocos móveis (blocos de 12 meses) para o coeficiente
        n = len(d); bl = 12; bs = []
        for _ in range(boot):
            idx = np.concatenate([np.arange(st, st + bl) for st in RNG.integers(0, n - bl, n // bl + 1)])[:n]
            dd = d.iloc[idx]
            bs.append(sm.OLS(dd.dy, sm.add_constant(dd.drop(columns='dy'), has_constant='add')).fit().params['s'] * SCALE)
        bs = np.array(bs); out['boot_p'] = 2 * min(np.mean(bs <= 0), np.mean(bs >= 0))
    return out

# decomposição alternativa com o VIX (FRED, VIXCLS; último dado em ago/2026)
V = pd.to_numeric(pd.read_csv('../dados_brutos/VIXCLS.csv', parse_dates=['observation_date']).set_index('observation_date').VIXCLS, errors='coerce').dropna()
F['d_vix'] = V.resample('MS').last().diff().reindex(F.index)
sv = F[['d_cds', 'd_cds_mx', 'd_cds_za', 'd_cds_id', 'd_cds_tr', 'd_vix']].dropna()
F['idio_vix'] = sm.OLS(sv.d_cds, sm.add_constant(sv[['d_cds_mx', 'd_cds_za', 'd_cds_id', 'd_cds_tr', 'd_vix']])).fit().resid
# decomposição alternativa só com México e África do Sul
sp = F[['d_cds', 'd_cds_mx', 'd_cds_za']].dropna()
F['idio_2p'] = sm.OLS(sp.d_cds, sm.add_constant(sp[['d_cds_mx', 'd_cds_za']])).fit().resid
base = F.loc['2009-01':]
SP = [('Especificação da Tabela 4', dict()),
      ('1 defasagem', dict(p=1)), ('6 defasagens', dict(p=6)), ('12 defasagens', dict(p=12)),
      ('Sem controles macro', dict(controls=[])),
      ('Controles só defasados (choque ordenado primeiro)', dict(contemp=False)),
      ('Controla o componente comum do CDS', dict(controls=CTRL + ['cds_global'])),
      ('Amostra a partir de 2013', dict(df=F.loc['2013-01':])),
      ('Exclui 2020', dict(df=base[base.index.year != 2020])),
      ('Exclui 2015–2016', dict(df=base[~base.index.year.isin([2015, 2016])])),
      ('Newey-West com 12 defasagens', dict(nw=12)),
      ('Bootstrap em blocos de 12 meses', dict(boot=999)),
      ('Decomposição só com México e África do Sul', dict(shock='idio_2p')),
      ('Decomposição com VIX (até jul/2026)', dict(shock='idio_vix', df=F.loc['2009-01':'2026-07'])),
      ('Decomposição principal, até jul/2026', dict(df=F.loc['2009-01':'2026-07']))]
rows = []
for y in ['share_oferta_LFT_pct', 'share_emis_LFT_pct']:
    for h in [0, 1]:
        for nm, kw in SP:
            kw = dict(kw); df = kw.pop('df', base); ctrl = kw.pop('controls', CTRL); sh = kw.pop('shock', 'choque_idio')
            r = lp_one(df, y, sh, ctrl, h=h, **kw)
            rows.append(dict(especificacao=nm, desfecho=OUT[y], h=h, **r))
R = pd.DataFrame(rows); R.to_csv('lp_sensibilidade.csv', index=False)
pd.set_option('display.width', 200)
print(R.pivot_table(index='especificacao', columns=['desfecho', 'h'], values='b', sort=False).round(2).to_string())
print(R.pivot_table(index='especificacao', columns=['desfecho', 'h'], values='p', sort=False).round(3).to_string())
print(R[R.especificacao.str.startswith('Bootstrap')][['desfecho', 'h', 'boot_p']])

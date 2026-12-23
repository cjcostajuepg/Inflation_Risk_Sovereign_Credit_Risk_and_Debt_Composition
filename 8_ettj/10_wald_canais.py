"""Comparação formal dos dois indicadores de risco na regressão conjunta da Tabela 11 (h=0):
teste de Wald de igualdade dos coeficientes (por +50 p.b. e por um desvio-padrão), usando a covariância HAC conjunta."""
import sys, pandas as pd, numpy as np, statsmodels.api as sm
exec(open('02_lp_premio.py').read().split('def lp(')[0].replace("sys.argv[1] if len(sys.argv) > 1 else 'anbima'", "'selic'"))
sd_pri = D.e_pri.std(); sd_cds = D.e_cds.std()
out = []
for y in ['share_oferta_LFT_pct', 'share_emis_LFT_pct', 'taxa_aceite_PRE_pct']:
    for h in [0, 3]:
        dy = D[y].diff(); X = pd.DataFrame(index=D.index)
        for c in ['e_pri', 'e_cds']:
            X[c] = D[c]
            for j in range(1, 4): X[f'{c}_l{j}'] = D[c].shift(j)
        for j in range(1, 4): X[f'dy_l{j}'] = dy.shift(j)
        for z in Z:
            for j in range(4): X[f'd_{z}_l{j}'] = D['d_' + z].shift(j)
        yy = D[y].shift(-h) - D[y].shift(1)
        M = pd.concat([yy.rename('y'), X], axis=1).dropna()
        m = sm.OLS(M.y, sm.add_constant(M.drop(columns='y'))).fit(cov_type='HAC', cov_kwds={'maxlags': h + 1})
        w50 = m.t_test('e_pri - e_cds = 0')
        wsd = m.t_test(f'{sd_pri}*e_pri - {sd_cds}*e_cds = 0')
        out.append(dict(y=y, h=h, n=int(m.nobs), b_pri=m.params.e_pri, b_cds=m.params.e_cds,
                        dif50=float(w50.effect[0]), p50=float(w50.pvalue),
                        pri_1dp=m.params.e_pri*sd_pri, cds_1dp=m.params.e_cds*sd_cds,
                        difdp=float(wsd.effect[0]), pdp=float(wsd.pvalue)))
R = pd.DataFrame(out); R.to_csv('wald_canais.csv', index=False)
print('1 dp: prêmio =', round(50*sd_pri,1), 'p.b.; CDS =', round(50*sd_cds,1), 'p.b.')
print(R.round(3).to_string(index=False))

"""Robustez da resposta no mês do choque (h=0): prêmio de 3 anos, sem 2020, prêmio ortogonal ao CDS.
Amostra 2016-2026 (ANBIMA). Saída: lp_premio_robustez.csv"""
import sys
import pandas as pd, numpy as np, statsmodels.api as sm
sys.argv = ['02_lp_premio.py', 'anbima']
exec(open('02_lp_premio.py').read().split("R = []")[0])
P3 = pd.read_csv('premio_inflacao_mensal.csv'); P3['mes'] = pd.PeriodIndex(P3.mes, freq='M'); P3 = P3.set_index('mes')
D['e_pri3'] = P3.pri_3a.reindex(D.index).diff() / 0.5
r = sm.OLS(D.e_pri, sm.add_constant(D.e_cds), missing='drop').fit()
D['e_pri_ort'] = D.e_pri - r.params.iloc[1] * D.e_cds
completo = D.copy(); out = []
for nome, ch, sem2020 in [('base', ['e_pri'], False), ('3 anos', ['e_pri3'], False),
                          ('sem 2020', ['e_pri'], True), ('ortogonal ao CDS', ['e_pri_ort'], False)]:
    D = completo.copy()
    if sem2020:
        for c in ['e_pri', 'e_cds']: D.loc[D.index.year == 2020, c] = np.nan
    for y in ['share_oferta_LFT_pct', 'share_emis_LFT_pct', 'taxa_aceite_PRE_pct']:
        row = [x for x in lp(y, ch, 0) if x['h'] == 0][0]
        out.append(dict(especificacao=nome, y=y, b=row['b'], ep=row['ep'], n=row['n']))
O = pd.DataFrame(out); O.to_csv('lp_premio_robustez.csv', index=False)
print(O.round(2).to_string())

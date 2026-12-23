"""Projeção local dependente de estado: o efeito do choque de EMBI sobre a
participação da LFT no estoque depende do nível da dívida mobiliária em mercado/PIB?
Dívida/PIB: Tabelas de estatísticas fiscais do BCB (pontos disponíveis, interpolados
linearmente no mês). Estado 'dívida alta' = acima da mediana da amostra, defasado.
"""
import pandas as pd, numpy as np, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore')
F = pd.read_csv('../2_brasil_base/base_mensal_brasil_completa.csv', parse_dates=['mes']).set_index('mes')
F = F[F.mes_incompleto == 0]
D = pd.read_csv('../2_brasil_base/dbgg_componentes_bcb.csv', parse_dates=['data']).set_index('data').mobiliaria_mercado_pct_pib
F['div_merc_pib'] = D.reindex(F.index.union(D.index)).interpolate(limit_area='inside').reindex(F.index)
F['d_selic'] = F.selic_meta_fim.diff(); F['d_expinf'] = F.ipca_esperado_12m.diff(); F['dlog_fx'] = 100*np.log(F.cambio_fim).diff()
S = F.loc['2001-01':'2024-07'].copy()
med = S.div_merc_pib.median(); S['alta'] = (S.div_merc_pib.shift(1) > med).astype(float)
S['s_x_alta'] = S.d_embi * S.alta
H = 24; SC = 50; CTRL = ['d_selic', 'd_expinf', 'dlog_fx']
rows = []
for y, lab in [('share_estoque_bcb_LFT_pct', 'LFT'), ('share_estoque_bcb_LTN_pct', 'LTN')]:
    for h in range(H + 1):
        d = pd.DataFrame({'dy': S[y].shift(-h) - S[y].shift(1), 's': S.d_embi, 'sx': S.s_x_alta, 'alta': S.alta})
        for k in range(1, 4):
            d[f'y{k}'] = S[y].shift(k); d[f's{k}'] = S.d_embi.shift(k)
            for c in CTRL: d[f'{c}{k}'] = S[c].shift(k)
        for c in CTRL: d[c] = S[c]
        d = d.dropna()
        r = sm.OLS(d.dy, sm.add_constant(d.drop(columns='dy'))).fit(cov_type='HAC', cov_kwds={'maxlags': h + 1})
        V = r.cov_params(); bh = r.params['s'] + r.params['sx']; seh = np.sqrt(V.loc['s', 's'] + V.loc['sx', 'sx'] + 2 * V.loc['s', 'sx'])
        rows.append(dict(desfecho=lab, h=h, b_divida_baixa=r.params['s'] * SC, p_baixa=r.pvalues['s'],
                         b_divida_alta=bh * SC, p_alta=2 * (1 - __import__('scipy').stats.norm.cdf(abs(bh / seh))),
                         dif=r.params['sx'] * SC, p_dif=r.pvalues['sx'], n=int(r.nobs)))
R = pd.DataFrame(rows); R.to_csv('lp_estoque_estado_divida.csv', index=False)
print(f'Mediana da dívida mobiliária em mercado/PIB: {med:.1f}%')
print('Meses em dívida alta por período:', S.groupby(S.index.year < 2009).alta.mean().round(2).to_dict())
print(R[R.h.isin([6, 12, 18, 24])].round(2).to_string(index=False))

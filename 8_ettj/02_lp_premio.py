"""Projeções locais (eq. 10 do artigo) com o prêmio de risco de inflação de 5 anos como choque.
Amostras: 2016-01 a 2026-11 (ANBIMA via SUSEP; argumento anbima) ou 2009-2026 (negócios no Selic; argumento selic). Choques por +50 p.b.:
  (a) variação mensal do prêmio de inflação; (b) variação mensal do CDS; (c) os dois juntos.
y_{t+h} - y_{t-1} = a + b*choque_t + sum_{j=1..3}(phi_j dy_{t-j} + psi_j choque_{t-j}) + sum_{j=0..3} G_j' dZ_{t-j}
Z = Selic meta, expectativa de IPCA 12m, log do câmbio. Erros de Newey-West com h+1 defasagens."""
import sys
import pandas as pd, numpy as np, statsmodels.api as sm
FONTE = sys.argv[1] if len(sys.argv) > 1 else 'anbima'   # 'anbima' (2016-2026) ou 'selic' (2009-2026)
COL = 'pri_5a' if FONTE == 'anbima' else 'pri_5a_selic'
P = pd.read_csv('premio_inflacao_mensal.csv'); P['mes'] = pd.PeriodIndex(P.mes, freq='M'); P = P.set_index('mes')
B = pd.read_csv('../2_brasil_base/base_mensal_brasil_completa.csv', parse_dates=['mes']); B['mes'] = B.mes.dt.to_period('M'); B = B.set_index('mes')
B = B[B.mes_incompleto == 0]
D = B[['share_oferta_LFT_pct', 'share_emis_LFT_pct', 'taxa_aceite_PRE_pct', 'share_estoque_bcb_LFT_pct',
       'share_estoque_PRE_pct', 'share_estoque_INF_pct', 'selic_meta_fim', 'ipca_esperado_12m', 'cambio_fim', 'cds5a_fim']].join(P[[COL]].rename(columns={COL: 'pri_5a'}), how='inner')
D = D.loc[D.pri_5a.first_valid_index():D.pri_5a.last_valid_index()]
D['lcambio'] = 100 * np.log(D.cambio_fim)
D['e_pri'] = D.pri_5a.diff() / 0.5          # por 50 p.b.
D['e_cds'] = D.cds5a_fim.diff() / 50
Z = ['selic_meta_fim', 'ipca_esperado_12m', 'lcambio']
for z in Z: D['d_' + z] = D[z].diff()

def lp(y, choques, H):
    res = []
    dy = D[y].diff()
    for h in range(H + 1):
        X = pd.DataFrame(index=D.index)
        for c in choques:
            X[c] = D[c]
            for j in range(1, 4): X[f'{c}_l{j}'] = D[c].shift(j)
        for j in range(1, 4): X[f'dy_l{j}'] = dy.shift(j)
        for z in Z:
            for j in range(0, 4): X[f'd_{z}_l{j}'] = D['d_' + z].shift(j)
        yy = D[y].shift(-h) - D[y].shift(1)
        M = pd.concat([yy.rename('y'), X], axis=1).dropna()
        m = sm.OLS(M.y, sm.add_constant(M.drop(columns='y'))).fit(cov_type='HAC', cov_kwds={'maxlags': h + 1})
        for c in choques:
            res.append(dict(y=y, choques='+'.join(choques), choque=c, h=h, b=m.params[c], ep=m.bse[c], n=int(m.nobs)))
    return res

R = []
alvos = {'share_oferta_LFT_pct': 12, 'share_emis_LFT_pct': 12, 'taxa_aceite_PRE_pct': 12,
         'share_estoque_bcb_LFT_pct': 24, 'share_estoque_PRE_pct': 24, 'share_estoque_INF_pct': 24}
for y, H in alvos.items():
    for ch in (['e_pri'], ['e_cds'], ['e_pri', 'e_cds']):
        R += lp(y, ch, H)
R = pd.DataFrame(R); R['t'] = R.b / R.ep
R.to_csv(f'lp_premio_resultados_{FONTE}.csv', index=False)
def tab(y, hs):
    S = R[(R.y == y) & R.h.isin(hs)].copy()
    S['est'] = S.apply(lambda r: f"{r.b:6.2f}{'***' if abs(r.t)>2.58 else '**' if abs(r.t)>1.96 else '*' if abs(r.t)>1.645 else '   '} ({r.ep:4.2f})", axis=1)
    return S.pivot_table(index=['choques', 'choque'], columns='h', values='est', aggfunc='first')
pd.set_option('display.width', 250)
for y, H in alvos.items():
    hs = [0, 1, 3, 6] if H == 12 else [3, 6, 12, 24]
    print(f'\n=== {y}  (n em h=0: {R[(R.y==y)&(R.h==hs[0])].n.iloc[0]})'); print(tab(y, hs).to_string())

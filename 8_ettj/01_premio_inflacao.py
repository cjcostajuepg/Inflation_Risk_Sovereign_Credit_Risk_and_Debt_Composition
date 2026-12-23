"""Prêmio de risco de inflação (PRI) = inflação implícita - inflação esperada (Focus), 3 e 5 anos.
Duas fontes de inflação implícita: ANBIMA (via SUSEP, dez/2015 em diante) e negócios no Selic (2009 em diante, 03_bei_selic.py).
Inflação esperada no horizonte h a partir do fim do mês m do ano Y:
  restante de Y: (1+E[pi_Y])/(1+pi_Y acumulada até m) ;  anos Y+1..: medianas Focus t1..t4 ;
  a fração final do 5º ano usa t4 (o Focus anual vai até t4). Média geométrica anualizada."""
import pandas as pd, numpy as np
E = pd.read_csv('../dados_brutos/ettj/ettj_mensal.csv', parse_dates=['data']); E['mes'] = E.data.dt.to_period('M'); E = E.set_index('mes')
F = pd.read_csv('../dados_brutos/ettj/focus_ipca_anual.csv'); F['mes'] = pd.PeriodIndex(F.mes, freq='M'); F = F.set_index('mes')
B = pd.read_csv('../2_brasil_base/base_mensal_brasil_completa.csv', parse_dates=['mes']); B['mes'] = B.mes.dt.to_period('M'); B = B.set_index('mes')
ytd = (1 + B.ipca_mensal / 100).groupby(B.index.year).cumprod()

def esperada(mes, anos):
    m = mes.month; f = F.loc[mes]
    fator = (1 + f.ipca_t0 / 100) / ytd.loc[mes]             # restante do ano corrente
    resto = anos - (12 - m) / 12                              # anos que faltam depois de dezembro
    for h in range(1, 6):
        if resto <= 0: break
        w = min(1.0, resto); taxa = f.get(f'ipca_t{min(h,4)}')
        fator *= (1 + taxa / 100) ** w; resto -= w
    return 100 * (fator ** (1 / anos) - 1)

S = pd.read_csv('bei_selic_mensal.csv'); S['mes'] = pd.PeriodIndex(S.mes, freq='M'); S = S.set_index('mes')
out = []
for mes in S.index.union(E.index):
    if mes not in F.index or mes not in ytd.index: continue
    g = lambda T, c: T.loc[mes, c] if mes in T.index else np.nan
    out.append(dict(mes=mes, bei_3a=g(E, 'bei_3a'), bei_5a=g(E, 'bei_5a'),
                    bei_3a_selic=g(S, 'bei_3a'), bei_5a_selic=g(S, 'bei_5a'),
                    esp_3a=esperada(mes, 3), esp_5a=esperada(mes, 5),
                    real_5a=g(E, 'real_5a'), nominal_5a=g(E, 'nominal_5a')))
P = pd.DataFrame(out).set_index('mes')
P['pri_3a'] = P.bei_3a - P.esp_3a; P['pri_5a'] = P.bei_5a - P.esp_5a
P['pri_3a_selic'] = P.bei_3a_selic - P.esp_3a; P['pri_5a_selic'] = P.bei_5a_selic - P.esp_5a
P = P.join(B[['share_estoque_bcb_LFT_pct', 'cds5a_fim', 'dbgg_pct_pib', 'selic_meta_fim', 'share_emis_LFT_pct']])
P.to_csv('premio_inflacao_mensal.csv')
A = P.groupby(P.index.year).mean()
print(A[['pri_5a_selic', 'bei_5a', 'esp_5a', 'pri_5a', 'pri_3a', 'cds5a_fim', 'share_estoque_bcb_LFT_pct', 'dbgg_pct_pib']].round(2).to_string())
print('\ncorrelações mensais (níveis):')
print(P[['pri_5a', 'pri_3a', 'cds5a_fim', 'share_estoque_bcb_LFT_pct', 'dbgg_pct_pib']].corr().round(2).to_string())
d = P.diff()
print('\ncorrelações das variações mensais:')
print(d[['pri_5a', 'cds5a_fim', 'share_estoque_bcb_LFT_pct', 'share_emis_LFT_pct']].corr().round(2).to_string())

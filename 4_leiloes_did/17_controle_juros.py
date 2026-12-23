"""Confundidores diferenciais: o efeito do CDS sobre prefixados se mantém controlando pela variação dos juros
nominais (expectativa de Selic) e reais na mesma janela semanal, interagidas com cada classe?
Juros das curvas ajustadas aos negócios no Selic (8_ettj/bei_diaria.csv), média de três dias nas pontas,
janela de cinco dias úteis antes do primeiro leilão da semana, como o choque de CDS. Saída: controle_juros.csv"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
src = open('11_did_janela_semanal.py').read().split('# ---- Table 1')[0]
g = {}; exec(src, g); L = g['L']; fit = g['fit']; row = g['row']; inter = g['inter']
B = pd.read_csv('../8_ettj/bei_diaria.csv', parse_dates=['data']).set_index('data')
S = (100 * B[['nom_3a', 'real_5a', 'bei_5a']]).rolling(3, center=True, min_periods=2).mean()
idx = S.index
def janela(t, col):
    i = idx.searchsorted(t)            # primeiro dia >= t
    if i - 6 < 0: return np.nan
    return S[col].iloc[i - 1] - S[col].iloc[i - 6]
W = L[['semana', 't0']].drop_duplicates('semana') if 't0' in L else None
t0 = L.groupby('semana').data.min()
J = pd.DataFrame({c: [janela(t, c) for t in t0] for c in ['nom_3a', 'real_5a', 'bei_5a']}, index=t0.index)
L = L.join(J, on='semana').dropna(subset=['nom_3a', 'real_5a']).copy()
xb = ['b_x_PRE', 'b_x_INF']
xn = inter(L, 'nom_3a', 'n'); xr = inter(L, 'real_5a', 'r')
R = []
for y in ['aceite', 'log_oferta']:
    m, d = fit(y, L, xb); R += [row(m, d, v, f'base (amostra com juros) {y}', y) for v in xb]
    m, d = fit(y, L, xb + xn); R += [row(m, d, v, f'+ juro nominal 3a x classe {y}', y) for v in xb + xn]
    m, d = fit(y, L, xb + xn + xr); R += [row(m, d, v, f'+ juros nominal 3a e real 5a x classe {y}', y) for v in xb + xn + xr]
R = pd.DataFrame(R); R.to_csv('controle_juros.csv', index=False)
print('corr semanal CDS x juro nominal 3a:', round(np.corrcoef(L.drop_duplicates('semana').w_br, L.drop_duplicates('semana').nom_3a)[0, 1], 2))
print(R[['modelo', 'variavel', 'coef', 'ep', 'p', 'N']].round(4).to_string())

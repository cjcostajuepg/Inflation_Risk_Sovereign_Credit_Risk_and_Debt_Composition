"""Teste da previsão do jogo do leilão (Seção 2.5): quando o custo de deixar a necessidade de financiamento
descoberta é maior (psi efetivo alto), o aceite dos prefixados cai MENOS com o risco e o prêmio de colocação
sobe MAIS. Proxy de psi: vencimentos da DPMFi no mês do leilão e nos dois seguintes (conhecidos de antemão),
relativos à média mensal dos 12 meses anteriores (Tesouro, Anexo 1.1 do RMD). Saída: pressao_vencimentos.csv"""
import pandas as pd, numpy as np, warnings
from linearmodels.iv.absorbing import AbsorbingLS
warnings.filterwarnings('ignore')
X = pd.read_excel('../dados_brutos/emissoes-e-resgates---divida-publica-federal.xlsx', header=None)
hdr = X.iloc[4, 1:]; ven = X.iloc[23, 1:]
mes = {'Jan': 1, 'Fev': 2, 'Mar': 3, 'Abr': 4, 'Mai': 5, 'Jun': 6, 'Jul': 7, 'Ago': 8, 'Set': 9, 'Out': 10, 'Nov': 11, 'Dez': 12}
rows = []
for h, v in zip(hdr, ven):
    if isinstance(h, str) and '/' in h:
        m, y = h.split('/'); rows.append((pd.Timestamp(2000 + int(y), mes[m[:3].title()], 1), float(v)))
V = pd.Series(dict(rows)).sort_index()
P = (V + V.shift(-1) + V.shift(-2)) / 3 / V.rolling(12).mean().shift(1)        # pressão: próximos 3 meses / média 12 m anteriores
P = np.log(P).rename('pressao')
L = pd.read_csv('leiloes_painel_premio.csv', parse_dates=['data'])
W = pd.read_csv('did_semanal_resultados.csv')          # só para checar a amostra
src = open('11_did_janela_semanal.py').read().split('# ---- Table 1')[0]
g = {}; exec(src, g); L = g['L']; fit = g['fit']; row = g['row']; inter = g['inter']
L['mes'] = L.data.dt.to_period('M').dt.to_timestamp(); L = L.merge(P, left_on='mes', right_index=True, how='left')
L = L.dropna(subset=['pressao']).copy()
L['p'] = (L.pressao - L.pressao.mean()) / L.pressao.std()
print('Pressão: correlação com o mês do ano (R² de dummies de mês):',
      round(pd.get_dummies(L.data.dt.month).astype(float).pipe(lambda d: np.corrcoef(L.p, d @ np.linalg.lstsq(d, L.p, rcond=None)[0])[0, 1]**2), 2))
for cl in ['PRE', 'INF']:
    L[f'bp_x_{cl}'] = L.w_br / 10 * L.p * (L.classe == cl); L[f'p_x_{cl}'] = L.p * (L.classe == cl)
xb = ['b_x_PRE', 'b_x_INF']; xs = xb + ['bp_x_PRE', 'bp_x_INF', 'p_x_PRE', 'p_x_INF']
R = []
for y, ctrl in [('aceite', 0), ('premio', 0), ('premio_liq', 0), ('log_oferta', 0)]:   # especificação principal: sem controle de oferta
    m, d = fit(y, L, xs + (['log_oferta'] if ctrl else []))
    R += [row(m, d, v, f'pressao {y}', y) for v in ['b_x_PRE', 'bp_x_PRE', 'b_x_INF', 'bp_x_INF']]
R = pd.DataFrame(R); R.to_csv('pressao_vencimentos.csv', index=False)
print('amostra', L.data.min().date(), L.data.max().date(), len(L)); print(R.round(3).to_string())

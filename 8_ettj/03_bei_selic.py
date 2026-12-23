"""Inflação implícita de 3 e 5 anos a partir dos negócios no Selic (secundario_bcb.csv, 2009-2026),
para estender o prêmio de risco de inflação antes de dez/2015.
Por data: Nelson-Siegel com lambda fixo, ajustado por MQ ponderados (n. de operações) às TIRs de
LTN e NTN-F (curva nominal) e de NTN-B (curva real); avalia em 3 e 5 anos. Usa o último dia de cada mês
com ao menos 4 títulos em cada curva e algum título além de 4 anos. Valida contra a ANBIMA (2016-2026)."""
import pandas as pd, numpy as np
S = pd.read_csv('../4_leiloes_did/secundario_bcb.csv', parse_dates=['data', 'venc'])
S = S[(S.tir > 0) & (S.tir < 0.5) & (S.du >= 63) & (S.n_oper >= 3)].copy()
S['t'] = S.du / 252

def ns(t, lam):
    f1 = (1 - np.exp(-lam * t)) / (lam * t)
    return np.column_stack([np.ones_like(t), f1, f1 - np.exp(-lam * t)])

def ajusta(g, lam, alvos):
    if len(g) < 4 or g.t.max() < 4: return None
    X = ns(g.t.values, lam); w = np.sqrt(g.n_oper.values)
    b = np.linalg.lstsq(X * w[:, None], 100 * g.tir.values * w, rcond=None)[0]
    return ns(np.array(alvos, float), lam) @ b

lin = []
for d, g in S.groupby('data'):
    nom = ajusta(g[g.titulo.isin(['LTN', 'NTN-F'])], 0.5, [3, 5])
    real = ajusta(g[g.titulo == 'NTN-B'], 0.4, [3, 5])
    if nom is None or real is None: continue
    lin.append(dict(data=d, nom_3a=nom[0], nom_5a=nom[1], real_3a=real[0], real_5a=real[1]))
D = pd.DataFrame(lin).set_index('data')
D['mes'] = D.index.to_period('M')
M = D.groupby('mes').last()
for h in ['3a', '5a']:
    M[f'bei_{h}'] = 100 * ((1 + M[f'nom_{h}'] / 100) / (1 + M[f'real_{h}'] / 100) - 1)
M.to_csv('bei_selic_mensal.csv')
A = pd.read_csv('../dados_brutos/ettj/ettj_mensal.csv', parse_dates=['data']); A['mes'] = A.data.dt.to_period('M'); A = A.set_index('mes')
C = M.join(A[['bei_3a', 'bei_5a', 'nominal_5a', 'real_5a']], rsuffix='_anbima', how='inner')
print('meses:', M.index.min(), '-', M.index.max(), len(M), '| comum com ANBIMA:', len(C))
for v in ['bei_5a', 'bei_3a']:
    print(f'{v}: corr nível {C[v].corr(C[v+"_anbima"]):.2f}  corr variação {C[v].diff().corr(C[v+"_anbima"].diff()):.2f}  dif. média {(C[v]-C[v+"_anbima"]).mean():.2f}  dp dif {(C[v]-C[v+"_anbima"]).std():.2f}')
print('nominal 5a corr', round(C.nom_5a.corr(C.nominal_5a), 3), ' real 5a corr', round(C.real_5a.corr(C.real_5a_anbima), 3))
print(M.groupby(M.index.year)[['bei_5a', 'nom_5a', 'real_5a']].mean().round(2).to_string())

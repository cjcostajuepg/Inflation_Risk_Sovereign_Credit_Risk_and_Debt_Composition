"""Online Appendix B and checks cited in the text (baseline specification: no offer control).
(1) Wald tests of beta_Fixed = beta_NTN-B (Table 2);
(2) CDS shock split into common and unexplained components, 2009-26 and 2013-26 (Table B.1);
(3) decomposed placebo (CDS components over the five business days after the week's last auction);
(4) fractional logit with week fixed effects (IRLS on a sparse design, cluster-robust by week);
(5) whether the presence of each bond class in a week responds to the weekly CDS change;
(6) auction weekday by bond class.
Outputs: resultados_apendice.csv, dia_semana_classe.csv"""
import pandas as pd, numpy as np, warnings, scipy.sparse as sp, statsmodels.api as sm
from scipy.special import expit
from scipy.stats import norm
warnings.filterwarnings('ignore')
src = open('11_did_janela_semanal.py').read().split('# ---- Table 1')[0]
g = {}; exec(src, g); L, fit, row, inter = g['L'], g['fit'], g['row'], g['inter']
xb = ['b_x_PRE', 'b_x_INF']; xi = ['i_x_PRE', 'i_x_INF']; xg = ['g_x_PRE', 'g_x_INF']; R = []

# (1) beta_Fixed = beta_NTN-B in each Table 2 column
for lab, y, xs in [('aceite', 'aceite', xb), ('aceite com controle', 'aceite', xb + ['log_oferta']),
                   ('parcial', 'parcial', xb), ('sem_venda', 'sem_venda', xb), ('log_oferta', 'log_oferta', xb)]:
    m, d = fit(y, L, xs)
    R.append(dict(modelo=f'igualdade PRE=INF {lab}', variavel='p', coef=float(m.wald_test(formula='b_x_PRE = b_x_INF').pval),
                  ep=m.params['b_x_PRE'] - m.params['b_x_INF']))

# (2) decomposition without the offer control
for nm, df in [('2009-26', L), ('2013-26', L[L.ano >= 2013])]:
    m, d = fit('aceite', df, xi + xg); R += [row(m, d, x, f'decomposto {nm}', 'aceite') for x in xi + xg]
    R.append(dict(modelo=f'decomposto {nm}', variavel='p igualdade', coef=float(m.wald_test(formula='i_x_PRE = g_x_PRE').pval)))
    w = d.drop_duplicates('semana')
    R.append(dict(modelo=f'decomposto {nm}', variavel='efeito por DP: não explicado; comum',
                  coef=m.params['i_x_PRE'] * w.w_idio.std() / 10, ep=m.params['g_x_PRE'] * w.w_global.std() / 10))
    R.append(dict(modelo=f'decomposto {nm}', variavel='DP semanal: não explicado; comum', coef=w.w_idio.std(), ep=w.w_global.std()))

# (3) decomposed placebo, without the offer control
Lf = L.dropna(subset=['wf_idio', 'wf_global']).copy()
xfi = inter(Lf, 'wf_idio', 'fi'); xfg = inter(Lf, 'wf_global', 'fg')
m, d = fit('aceite', Lf, xfi + xfg); R += [row(m, d, x, 'placebo decomposto', 'aceite') for x in ['fi_x_PRE', 'fg_x_PRE']]
xi2 = inter(Lf, 'w_idio', 'pi'); xg2 = inter(Lf, 'w_global', 'pg')
m, d = fit('aceite', Lf, xi2 + xg2 + xfi + xfg); R += [row(m, d, x, 'placebo decomposto, janelas juntas', 'aceite') for x in ['pi_x_PRE', 'fi_x_PRE']]
w = Lf.drop_duplicates('semana'); R.append(dict(modelo='placebo decomposto', variavel='corr semanal não explicado antes x depois', coef=w.w_idio.corr(w.wf_idio)))

# (4) fractional logit with week fixed effects
F = L.copy(); F['y'] = F.aceite / 100
v = F.groupby('semana').y.agg(['min', 'max']); keep = v.index[~((v['min'] == 1) | (v['max'] == 0))]
F = F[F.semana.isin(keep)].reset_index(drop=True)
def dummies(s, drop_first=True):
    c = pd.Categorical(s); M = sp.csr_matrix((np.ones(len(s)), (np.arange(len(s)), c.codes)), shape=(len(s), len(c.categories)))
    return M[:, 1:] if drop_first else M
cy = F.classe_ano.where(F.classe != 'LFT')                       # LFT-by-year effects are spanned by the week effects
CY = dummies(cy.fillna('LFT'))
X = sp.hstack([sp.csr_matrix(F[xb].values), sp.csr_matrix(np.ones((len(F), 1))), dummies(F.semana), CY, dummies(F.prazo_b)]).tocsr()
y = F.y.values; beta = np.zeros(X.shape[1]); beta[2] = np.log(y.mean() / (1 - y.mean()))
def qll(b):
    p = np.clip(expit(X @ b), 1e-12, 1 - 1e-12); return np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
ll = qll(beta)
for it in range(200):
    eta = X @ beta; p = expit(eta); W = p * (1 - p)
    H = (X.T @ sp.diags(W) @ X).toarray(); sc = X.T @ (y - p)
    step = np.linalg.solve(H + 1e-10 * np.eye(len(H)), sc); t = 1.0
    while qll(beta + t * step) < ll - 1e-10 and t > 1e-6: t /= 2
    beta = beta + t * step; ll_new = qll(beta)
    if abs(ll_new - ll) < 1e-10: ll = ll_new; break
    ll = ll_new
p = expit(X @ beta); W = p * (1 - p)
A = (X.T @ sp.diags(W) @ X).toarray(); Ainv = np.linalg.inv(A)
S = X.multiply((y - p)[:, None]).tocsc()
G = dummies(F.semana, drop_first=False).T.tocsr()               # clusters x obs
Sg = (G @ S).toarray(); nG = Sg.shape[0]; k = X.shape[1]
V = Ainv @ (Sg.T @ Sg) @ Ainv * nG / (nG - 1)
pre = (F.classe == 'PRE').values
ame = beta[0] * np.mean(W[pre]) * 100
grad = np.zeros(k); grad[0] = np.mean(W[pre]) * 100
grad += beta[0] * 100 * np.asarray(X[pre].multiply(((1 - 2 * p) * W)[pre][:, None]).mean(axis=0)).ravel()
ame_se = np.sqrt(grad @ V @ grad)
R.append(dict(modelo='logit fracionário, EF semana', variavel='b_x_PRE', coef=beta[0], ep=np.sqrt(V[0, 0]),
              p=2 * norm.sf(abs(beta[0] / np.sqrt(V[0, 0]))), N=len(F), media_y=ame))
R.append(dict(modelo='logit fracionário, EF semana', variavel='efeito marginal médio PRE (p.p.); e.p.', coef=ame, ep=ame_se,
              p=2 * norm.sf(abs(ame / ame_se))))
R.append(dict(modelo='logit fracionário, EF semana', variavel='semanas excluídas (sem variação); iterações', coef=len(v) - len(keep), ep=it + 1))
m, d = fit('aceite', F, xb); R.append(row(m, d, 'b_x_PRE', 'MQO na amostra do logit', 'aceite'))

# (5) does the presence of a bond class in a week respond to the weekly CDS change?
Wk = L.groupby('semana').agg(w_br=('w_br', 'first'), ano=('ano', 'first'), cls=('classe', lambda s: set(s))).reset_index()
for c in ['PRE', 'LFT', 'INF']:
    Wk['has'] = 100 * Wk.cls.apply(lambda s: c in s)
    Xw = pd.concat([Wk.w_br / 10, pd.get_dummies(Wk.ano, prefix='a', drop_first=True).astype(float)], axis=1)
    r = sm.OLS(Wk.has, sm.add_constant(Xw)).fit(cov_type='HC1')
    R.append(dict(modelo=f'semana com leilão de {c} (p.p.)', variavel='w_br/10', coef=r.params['w_br'], ep=r.bse['w_br'], p=r.pvalues['w_br'],
                  N=len(Wk), media_y=Wk.has.mean()))

D = (pd.crosstab(L.classe, L.data.dt.day_name(), normalize='index') * 100).round(1); D.to_csv('dia_semana_classe.csv')
# (7) auction format: share of auctions with a sale in which the average accepted rate equals the cutoff rate
V = L[(L.aceito_q > 0) & L.taxa_media.notna() & L.taxa_corte.notna()]
for c, gq in V.groupby('classe'):
    R.append(dict(modelo=f'taxa média = taxa de corte ({c})', variavel='% dos leilões com venda', coef=100 * ((gq.taxa_media - gq.taxa_corte).abs() < 1e-9).mean(), N=len(gq)))
R = pd.DataFrame(R); R.to_csv('resultados_apendice.csv', index=False)
pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 60); print(R.round(4).to_string()); print(D)

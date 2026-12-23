"""Sensibilidade da diferença em diferenças nos leilões (Tabela 2, coluna principal):
agrupamento dos erros, janela do choque, ponderação, exclusão de cada ano e inferência por
randomização (datas de leilão permutadas). Coeficiente: s_x_PRE (aceite dos prefixados relativo à LFT
por +10 p.b. de CDS)."""
import pandas as pd, numpy as np, warnings
from linearmodels.iv.absorbing import AbsorbingLS
warnings.filterwarnings('ignore')
RNG = np.random.default_rng(20261202); NPERM = 500
L = pd.read_csv('leiloes_painel_did.csv', parse_dates=['data'])
C = pd.read_csv('cds_br_diario.csv', parse_dates=['data']).set_index('data').cds; bd = C.index
def dcds(dt, a, b):
    i = bd.searchsorted(dt)
    return np.nan if i - a < 0 else C.iloc[i - b] - C.iloc[i - a]
L['d_cds_3'] = [dcds(d, 4, 1) for d in L.data]; L['d_cds_10'] = [dcds(d, 11, 1) for d in L.data]
L['mes'] = L.data.dt.to_period('M').astype(str)
ABS = ['semana', 'classe_ano', 'prazo_b']

def fit(df, shock='d_cds_pre', cl='semana', w=None, ret=False):
    df = df.dropna(subset=[shock]).copy()
    df['s_x_PRE'] = df[shock] / 10 * (df.classe == 'PRE'); df['s_x_INF'] = df[shock] / 10 * (df.classe == 'INF')
    a = pd.DataFrame({k: pd.Categorical(df[k]) for k in ABS}, index=df.index)
    m = AbsorbingLS(df.aceite, df[['s_x_PRE', 's_x_INF', 'log_oferta']], absorb=a, weights=w if w is None else df[w])
    if cl == 'duplo':
        cls = pd.DataFrame({'s': pd.Categorical(df.semana).codes, 't': pd.Categorical(df.titulo + df.venc.astype(str)).codes}, index=df.index)
    else:
        cls = pd.Categorical(df[cl]).codes
    r = m.fit(cov_type='clustered', clusters=cls)
    return (r.params['s_x_PRE'], r.std_errors['s_x_PRE'], r.pvalues['s_x_PRE'], int(r.nobs)) if not ret else r

rows = []
def add(nm, *res): rows.append(dict(especificacao=nm, coef=res[0], ep=res[1], p=res[2], N=res[3]))
add('Principal (erros agrupados por semana)', *fit(L))
add('Erros agrupados por mês', *fit(L, cl='mes'))
add('Erros agrupados por semana e por título', *fit(L, cl='duplo'))
add('Choque em 3 dias úteis', *fit(L, 'd_cds_3'))
add('Choque em 10 dias úteis', *fit(L, 'd_cds_10'))
L['peso'] = L.oferta_q / L.groupby('classe').oferta_q.transform('mean')
add('Ponderado pela oferta', *fit(L, w='peso'))
loo = [fit(L[L.ano != y])[0] for y in sorted(L.ano.unique())]
rows.append(dict(especificacao='Exclui um ano por vez: mínimo', coef=min(loo)))
rows.append(dict(especificacao='Exclui um ano por vez: máximo', coef=max(loo)))
# randomização: o choque de cada data de leilão é trocado pelo de outra data sorteada
b0 = fit(L)[0]; datas = L.data.drop_duplicates().values
sh = L.drop_duplicates('data').set_index('data').d_cds_pre
perm = []
for _ in range(NPERM):
    mp = pd.Series(RNG.permutation(sh.values), index=sh.index)
    perm.append(fit(L.assign(d_cds_perm=L.data.map(mp)), 'd_cds_perm')[0])
perm = np.array(perm)
rows.append(dict(especificacao='Randomização (500 permutações das datas)', coef=b0, p=np.mean(np.abs(perm) >= abs(b0))))
R = pd.DataFrame(rows); R.to_csv('did_sensibilidade.csv', index=False)
print(R.round(3).to_string())

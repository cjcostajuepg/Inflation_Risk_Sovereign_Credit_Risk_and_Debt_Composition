"""Especificação principal revista (resposta ao parecer): uma única janela de CDS por semana,
encerrada antes do PRIMEIRO leilão da semana (t-6 a t-1 do primeiro leilão), comum a todos os títulos da semana.
Assim o efeito fixo de semana absorve todo o choque e só a interação com a classe é identificada.
Produz: tabela principal (colocação + desfechos de preço/2ª volta), decomposição, comparação de especificações,
robustez, inferência por randomização e descritivas. Saídas: did_semanal_*.csv"""
import pandas as pd, numpy as np, warnings
from linearmodels.iv.absorbing import AbsorbingLS
warnings.filterwarnings('ignore'); rng = np.random.default_rng(20261203)
L = pd.read_csv('leiloes_painel_premio.csv', parse_dates=['data', 'venc'])
comp = pd.read_csv('cds_br_decomposicao_diaria.csv', parse_dates=['data']).set_index('data')
bd = comp.index; cs = comp.cumsum()
def win(dt, a, b, col):          # level(t-b) - level(t-a), t = dt (or next business day)
    i = bd.searchsorted(dt)
    if i - a < 0 or i - b >= len(bd): return np.nan
    return cs[col].iloc[i - b] - cs[col].iloc[i - a]
L['t0'] = L.groupby('semana').data.transform('min'); L['t1'] = L.groupby('semana').data.transform('max')
W = L[['semana', 't0', 't1']].drop_duplicates('semana').copy()
for col in ['br', 'global', 'idio']:
    W[f'w_{col}'] = [win(t, 6, 1, col) for t in W.t0]               # main: 5 days before first auction of week
    W[f'w3_{col}'] = [win(t, 4, 1, col) for t in W.t0]
    W[f'w10_{col}'] = [win(t, 11, 1, col) for t in W.t0]
    W[f'wf_{col}'] = [win(t, 0, -5, col) for t in W.t1]             # placebo: 5 days after last auction of week
L = L.merge(W.drop(columns=['t0', 't1']), on='semana')
L['mesmo_br'] = [win(t, 1, 0, 'br') for t in L.data]                 # change on auction day itself (per auction)
L['d_cds_pre'] = [win(t, 6, 1, 'br') for t in L.data]               # janela por leilão com a mesma série limpa da janela semanal
L = L.dropna(subset=['w_br']).copy()
L['dia'] = L.data.astype(str); L['mes'] = L.data.dt.to_period('M').astype(str)
def inter(df, var, tag):
    for c in ['PRE', 'INF']: df[f'{tag}_x_{c}'] = df[var] / 10 * (df.classe == c)
    return [f'{tag}_x_PRE', f'{tag}_x_INF']
FE = ['semana', 'classe_ano', 'prazo_b']
def fit(y, df, xs, absorb=FE, cl='semana', w=None):
    df = df.dropna(subset=[y] + xs)
    a = pd.DataFrame({k: pd.Categorical(df[k]) for k in absorb}, index=df.index)
    if isinstance(cl, list):
        c = pd.DataFrame({k: pd.Categorical(df[k]).codes for k in cl}, index=df.index)
    else: c = pd.Categorical(df[cl]).codes
    m = AbsorbingLS(df[y], df[xs], absorb=a, weights=None if w is None else df[w], drop_absorbed=True)
    return m.fit(cov_type='clustered', clusters=c), df
def row(m, df, x, label, y):
    return dict(modelo=label, desfecho=y, variavel=x, coef=m.params[x], ep=m.std_errors[x], p=m.pvalues[x], N=int(m.nobs),
                media_y=df[y].mean())
xb = inter(L, 'w_br', 'b'); xi = inter(L, 'w_idio', 'i'); xg = inter(L, 'w_global', 'g')
R = []
# ---- Table 1: main outcomes, raw weekly shock
for y, ctrl in [('aceite', True), ('aceite', False), ('parcial', True), ('sem_venda', True), ('log_oferta', False)]:
    xs = xb + (['log_oferta'] if ctrl else []); m, d = fit(y, L, xs)
    lab = f'T1 {y}' + ('' if ctrl else ' sem controle de oferta')
    R += [row(m, d, x, lab, y) for x in xb]
# decomposed
for nm, df in [('2009-26', L), ('2013-26', L[L.ano >= 2013])]:
    m, d = fit('aceite', df, xi + xg + ['log_oferta'])
    R += [row(m, d, x, f'T1 decomposto {nm}', 'aceite') for x in xi + xg]
    w = m.wald_test(formula='i_x_PRE = g_x_PRE')
    R.append(dict(modelo=f'T1 decomposto {nm}', variavel='p igualdade idio=comum (PRE)', coef=float(w.pval)))
    sd_i, sd_g = d.drop_duplicates('semana').w_idio.std(), d.drop_duplicates('semana').w_global.std()
    R.append(dict(modelo=f'T1 decomposto {nm}', variavel='DP semanal idio; comum (p.b.)', coef=sd_i, ep=sd_g))
    R.append(dict(modelo=f'T1 decomposto {nm}', variavel='efeito por DP idio; comum (p.p.)',
                  coef=m.params['i_x_PRE'] * sd_i / 10, ep=m.params['g_x_PRE'] * sd_g / 10))
R.append(dict(modelo='T1', variavel='DP semanal bruto (p.b.)', coef=L.drop_duplicates('semana').w_br.std()))
# ---- Table 2: placement / price outcomes (raw weekly shock)
for y in ['premio', 'premio_liq', 'segunda']:
    m, d = fit(y, L, xb + ['log_oferta']); R += [row(m, d, x, f'T2 {y}', y) for x in xb]
m, d = fit('aceite', L[L.premio.notna()], xb + ['log_oferta']); R += [row(m, d, x, 'T2 aceite | leilões com prêmio observado', 'aceite') for x in xb]
m, d = fit('aceite', L[L.ano >= 2016], xb + ['log_oferta']); R += [row(m, d, x, 'T2 aceite 2016+', 'aceite') for x in xb]
P = L[L.classe == 'PRE'].copy(); P['ano_s'] = P.ano.astype(str); P['wbr'] = P.w_br / 10
m, d = fit('cauda', P, ['wbr', 'log_oferta'], absorb=['ano_s', 'prazo_b', 'titulo']); R.append(row(m, d, 'wbr', 'T2 cauda (só prefixados)', 'cauda'))
# ---- Table 3: specifications compared (acceptance, raw shock)
Lp = L.copy()   # janela por leilão, como na versão anterior
for c in ['PRE', 'INF']: Lp[f'a_x_{c}'] = Lp.d_cds_pre / 10 * (Lp.classe == c)
Lp['s_main'] = Lp.d_cds_pre / 10
m, d = fit('aceite', Lp, ['a_x_PRE', 'a_x_INF', 'log_oferta']); R.append(row(m, d, 'a_x_PRE', 'T3 janela por leilão (publicada)', 'aceite'))
m, d = fit('aceite', Lp, ['s_main', 'a_x_PRE', 'a_x_INF', 'log_oferta']); R.append(row(m, d, 'a_x_PRE', 'T3 janela por leilão + termo principal', 'aceite'))
m, d = fit('aceite', L, xb + ['log_oferta']); R.append(row(m, d, 'b_x_PRE', 'T3 janela única semanal (principal)', 'aceite'))
both = L.groupby('data').classe.agg(lambda s: {'LFT', 'PRE'} <= set(s)); S = L[L.data.map(both)].copy()
for c in ['PRE', 'INF']: S[f'a_x_{c}'] = S.d_cds_pre / 10 * (S.classe == c)
m, d = fit('aceite', S, ['a_x_PRE', 'a_x_INF', 'log_oferta'], absorb=['dia', 'classe_ano', 'prazo_b'], cl='dia')
r = row(m, d, 'a_x_PRE', 'T3 mesmo dia (LFT e prefixado), EF de data', 'aceite'); r['datas'] = S.data.nunique(); r['anos'] = f'{S.ano.min()}-{S.ano.max()}'; R.append(r)
# ---- Robustness (raw weekly shock, acceptance)
def rob(label, df=L, xs=None, **k):
    xs = xs or xb + ['log_oferta']; m, d = fit('aceite', df, xs, **k); return row(m, d, xs[0], f'R {label}', 'aceite')
R.append(rob('cluster mês', cl='mes'))
R.append(rob('cluster semana e título', cl=['semana', 'titulo']))
for k in ['w3', 'w10']:
    xk = inter(L, f'{k}_br', k); R.append(rob(f'janela {k}', xs=xk + ['log_oferta']))
L['peso'] = L.oferta_q / L.groupby('classe').oferta_q.transform('mean'); R.append(rob('ponderado pela oferta', w='peso'))
R.append(rob('sem 2020', df=L[L.ano != 2020])); R.append(rob('desde 2013', df=L[L.ano >= 2013]))
L['bc_x_PRE'] = L.w_br / 10 * ((L.classe == 'PRE') & (L.prazo <= 2)); L['bl_x_PRE'] = L.w_br / 10 * ((L.classe == 'PRE') & (L.prazo > 2))
m, d = fit('aceite', L, ['bc_x_PRE', 'bl_x_PRE', 'b_x_INF', 'log_oferta'])
R += [row(m, d, x, 'R prazo', 'aceite') for x in ['bc_x_PRE', 'bl_x_PRE']]
xm = inter(L, 'mesmo_br', 'm'); R.append(rob('falsificação: dia do leilão', xs=xm + ['log_oferta']))
xf = inter(L, 'wf_br', 'f'); R.append(rob('falsificação: 5 dias após o último leilão da semana', xs=xf + ['log_oferta']))
loo = [fit('aceite', L[L.ano != a], xb + ['log_oferta'])[0].params['b_x_PRE'] for a in sorted(L.ano.unique())]
R.append(dict(modelo='R excluindo um ano (mín; máx)', variavel='b_x_PRE', coef=min(loo), ep=max(loo)))
# randomization inference: permute weekly shocks across weeks
base = fit('aceite', L, xb + ['log_oferta'])[0].params['b_x_PRE']
wk = L.drop_duplicates('semana')[['semana', 'w_br']].reset_index(drop=True); cnt = 0; NP = 500
for _ in range(NP):
    mp = dict(zip(wk.semana, rng.permutation(wk.w_br.values))); Lq = L.copy(); Lq['wp'] = Lq.semana.map(mp)
    xq = inter(Lq, 'wp', 'q'); cnt += abs(fit('aceite', Lq, xq + ['log_oferta'])[0].params['q_x_PRE']) >= abs(base)
R.append(dict(modelo='R inferência por randomização', variavel=f'p ({NP} permutações)', coef=(cnt + 1) / (NP + 1)))
# ---- Robustez SEM controle de oferta (efeito total; especificação principal do artigo)
def rob0(label, df=L, xs=None, **k):
    xs = xs or xb; m, d = fit('aceite', df, xs, **k); return row(m, d, xs[0], f'R0 {label}', 'aceite')
R.append(rob0('principal')); R.append(rob0('com controle de oferta', xs=xb + ['log_oferta']))
R.append(rob0('cluster mês', cl='mes')); R.append(rob0('cluster semana e título', cl=['semana', 'titulo']))
for k in ['w3', 'w10']: R.append(rob0(f'janela {k}', xs=[f'{k}_x_PRE', f'{k}_x_INF']))
R.append(rob0('ponderado pela oferta', w='peso'))
R.append(rob0('sem 2020', df=L[L.ano != 2020])); R.append(rob0('desde 2013', df=L[L.ano >= 2013]))
m, d = fit('aceite', L, ['bc_x_PRE', 'bl_x_PRE', 'b_x_INF']); R += [row(m, d, x, 'R0 prazo', 'aceite') for x in ['bc_x_PRE', 'bl_x_PRE']]
R.append(rob0('falsificação: dia do leilão', xs=['m_x_PRE', 'm_x_INF']))
R.append(rob0('falsificação: 5 dias após o último leilão da semana', xs=['f_x_PRE', 'f_x_INF']))
loo0 = [fit('aceite', L[L.ano != a], xb)[0].params['b_x_PRE'] for a in sorted(L.ano.unique())]
R.append(dict(modelo='R0 excluindo um ano (mín; máx)', variavel='b_x_PRE', coef=min(loo0), ep=max(loo0)))
base0 = fit('aceite', L, xb)[0].params['b_x_PRE']; cnt0 = 0; rng0 = np.random.default_rng(20261204)
for _ in range(NP):
    mp = dict(zip(wk.semana, rng0.permutation(wk.w_br.values))); Lq = L.copy(); Lq['wp'] = Lq.semana.map(mp)
    xq = inter(Lq, 'wp', 'q'); cnt0 += abs(fit('aceite', Lq, xq)[0].params['q_x_PRE']) >= abs(base0)
R.append(dict(modelo='R0 inferência por randomização', variavel=f'p ({NP} permutações)', coef=(cnt0 + 1) / (NP + 1)))
for y in ['parcial', 'sem_venda']:
    m, d = fit(y, L, xb); R += [row(m, d, x, f'T1s {y}', y) for x in xb]
# placement outcomes / specification comparison without offer control
for y in ['premio', 'premio_liq', 'segunda']:
    m, d = fit(y, L, xb); R += [row(m, d, x, f'T2s {y}', y) for x in xb]
m, d = fit('aceite', L[L.premio.notna()], xb); R += [row(m, d, x, 'T2s aceite | leilões com prêmio observado', 'aceite') for x in xb]
m, d = fit('cauda', P, ['wbr'], absorb=['ano_s', 'prazo_b', 'titulo']); R.append(row(m, d, 'wbr', 'T2s cauda (só prefixados)', 'cauda'))
m, d = fit('aceite', Lp, ['a_x_PRE', 'a_x_INF']); R.append(row(m, d, 'a_x_PRE', 'T3s janela por leilão', 'aceite'))
m, d = fit('aceite', Lp, ['s_main', 'a_x_PRE', 'a_x_INF']); R.append(row(m, d, 'a_x_PRE', 'T3s janela por leilão + termo principal', 'aceite'))
m, d = fit('aceite', S, ['a_x_PRE', 'a_x_INF'], absorb=['dia', 'classe_ano', 'prazo_b'], cl='dia'); R.append(row(m, d, 'a_x_PRE', 'T3s mesmo dia, janela por leilão, EF data', 'aceite'))
for c in ['PRE', 'INF']: S[f'sw_x_{c}'] = S.w_br / 10 * (S.classe == c)
m, d = fit('aceite', S, ['sw_x_PRE', 'sw_x_INF'], absorb=['dia', 'classe_ano', 'prazo_b'], cl='dia'); R.append(row(m, d, 'sw_x_PRE', 'T3s mesmo dia, janela semanal, EF data', 'aceite'))
L['intra'] = [0.0 if t == t0 else (cs['br'].iloc[bd.searchsorted(t) - 1] - cs['br'].iloc[bd.searchsorted(t0) - 1]) for t, t0 in zip(L.data, L.t0)]
xin = inter(L, 'intra', 'n'); m, d = fit('aceite', L, xb + xin)
R += [row(m, d, x, 'T3s controle: CDS do 1º leilão da semana até a véspera', 'aceite') for x in ['b_x_PRE', 'n_x_PRE']]
R.append(dict(modelo='T3s', variavel='datas mesmo dia; fração que não é o 1º leilão da semana', coef=S.data.nunique(), ep=(S.drop_duplicates('data').data != S.drop_duplicates('data').t0).mean()))
R.append(dict(modelo='T3s', variavel='corr janela semanal x por leilão nas datas mesmo dia', coef=S.drop_duplicates('data')[['w_br', 'd_cds_pre']].corr().iloc[0, 1]))

R = pd.DataFrame(R); R.to_csv('did_semanal_resultados.csv', index=False)
# ---- descriptives
Dsc = L.groupby('classe').agg(leiloes=('aceite', 'size'), aceite=('aceite', 'mean'), parcial=('parcial', 'mean'),
                              sem_venda=('sem_venda', 'mean'), oferta_mil=('oferta_q', lambda x: x.median() / 1e3),
                              prazo=('prazo', 'median'), premio=('premio', 'mean'), premio_dp=('premio', 'std'),
                              segunda=('segunda', 'mean'))
Dsc.loc['semanas'] = L.semana.nunique(); Dsc.to_csv('did_semanal_descritivas.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
print(R.round(3).to_string()); print(Dsc.round(2).to_string()); print('última data:', L.data.max().date(), '| N', len(L))

# ---- tabelas do artigo longo (janela semanal): resultados por coluna, com prefixado e NTN-B
A = []
def put(lab, y, df, xs, vars_):
    m, d = fit(y, df, xs)
    for v in vars_: A.append(row(m, d, v, lab, y))
for lab, y, df, ctrl in [('did aceite', 'aceite', L, 1), ('did parcial', 'parcial', L, 1), ('did sem_venda', 'sem_venda', L, 1),
                         ('did aceite sem 2020', 'aceite', L[L.ano != 2020], 1), ('did aceite desde 2013', 'aceite', L[L.ano >= 2013], 1),
                         ('did oferta', 'log_oferta', L, 0)]:
    put(lab, y, df, xb + (['log_oferta'] if ctrl else []), xb)
xd = xi + xg
for lab, y, df, ctrl in [('dep aceite', 'aceite', L, 1), ('dep sem controle', 'aceite', L, 0), ('dep sem 2020', 'aceite', L[L.ano != 2020], 1),
                         ('dep desde 2013', 'aceite', L[L.ano >= 2013], 1), ('dep oferta', 'log_oferta', L, 0)]:
    put(lab, y, df, xd + (['log_oferta'] if ctrl else []), xd)
# decomposição na especificação principal (sem controle de oferta): tabela do artigo longo
for lab, y, df, ctrl in [('dep0 aceite', 'aceite', L, 0), ('dep0 com controle', 'aceite', L, 1), ('dep0 sem 2020', 'aceite', L[L.ano != 2020], 0),
                         ('dep0 desde 2013', 'aceite', L[L.ano >= 2013], 0), ('dep0 oferta', 'log_oferta', L, 0)]:
    put(lab, y, df, xd + (['log_oferta'] if ctrl else []), xd)
xfi = inter(L, 'wf_idio', 'i'); xfg = inter(L, 'wf_global', 'g')   # placebo: mesmos nomes, choques futuros
put('dep placebo 5 dias seguintes', 'aceite', L.dropna(subset=['wf_idio']), xfi + xfg + ['log_oferta'], xfi + xfg)
put('dep0 placebo 5 dias seguintes', 'aceite', L.dropna(subset=['wf_idio']), xfi + xfg, xfi + xfg)
Lj = L.dropna(subset=['wf_idio']).copy(); xi2 = inter(Lj, 'w_idio', 'i'); xg2 = inter(Lj, 'w_global', 'g')
xfi2 = inter(Lj, 'wf_idio', 'fi'); xfg2 = inter(Lj, 'wf_global', 'fg')
put('dep janelas juntas', 'aceite', Lj, xi2 + xg2 + xfi2 + xfg2 + ['log_oferta'], ['i_x_PRE', 'fi_x_PRE'])
w1 = Lj.drop_duplicates('semana'); A.append(dict(modelo='corr semanal idio anterior x seguinte', coef=w1.w_idio.corr(w1.wf_idio)))
pd.DataFrame(A).to_csv('did_semanal_artigo.csv', index=False)
print(pd.DataFrame(A).round(3).to_string())


# ---------- Respostas por classe sem efeitos fixos de semana (tabela de níveis)
for c in ['PRE', 'INF', 'LFT']: L[f'n_{c}'] = L.w_br / 10 * (L.classe == c)
NV = []
for y in ['aceite', 'log_oferta']:
    m, d = fit(y, L, ['n_PRE', 'n_INF', 'n_LFT'], absorb=['classe_ano', 'prazo_b'])
    for k in ['n_PRE', 'n_INF', 'n_LFT']:
        NV.append(dict(desfecho=y, classe=k[2:], coef=m.params[k], ep=m.std_errors[k], p=m.pvalues[k], N=int(m.nobs)))
pd.DataFrame(NV).to_csv('niveis_por_classe.csv', index=False)
print(pd.DataFrame(NV).round(3).to_string())

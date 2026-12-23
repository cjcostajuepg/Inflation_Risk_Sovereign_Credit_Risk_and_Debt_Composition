"""Amplificação pela dívida (limiar D* da Seção 2): a resposta relativa dos prefixados ao CDS cresce com a dívida?
(1) Interação tripla contínua: w_br x PRE x D_{t-1}, com D = dívida bruta do governo geral (% PIB) do mês anterior,
    padronizada; mesmos efeitos fixos e agrupamento por semana da especificação principal (11_did_janela_semanal.py).
(2) Limiar: para cada tau na grade (percentis 15 a 85 da dívida), w_br x PRE x 1(D>tau); escolhe-se o tau de menor
    soma de quadrados; relata-se o perfil, o número de leilões em cada regime e um p-valor por permutação de blocos
    anuais da série de dívida (sup do |t| sobre a grade).
Saídas: amplificacao_divida.csv e amplificacao_limiar.csv"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
src = open('11_did_janela_semanal.py').read().split('# ---- Table 1')[0]
g = {}; exec(src, g); L = g['L']; fit = g['fit']; row = g['row']
M = pd.read_csv('../8_ettj/premio_inflacao_mensal.csv'); M['mes'] = pd.PeriodIndex(M.mes, freq='M')
div = M.set_index('mes').dbgg_pct_pib
L['divida'] = (L.data.dt.to_period('M') - 1).map(div)
L = L.dropna(subset=['divida']).copy()
L['dz'] = (L.divida - L.divida.mean()) / L.divida.std()
for c in ['PRE', 'INF']:
    L[f'bd_x_{c}'] = L.w_br / 10 * L.dz * (L.classe == c); L[f'd_x_{c}'] = L.dz * (L.classe == c)
xs = ['b_x_PRE', 'b_x_INF', 'bd_x_PRE', 'bd_x_INF', 'd_x_PRE', 'd_x_INF']
R = []
for y in ['aceite', 'log_oferta']:
    m, d = fit(y, L, xs); R += [row(m, d, v, f'interação contínua {y}', y) for v in xs[:4]]
R.append(dict(modelo='dívida', variavel='média; dp (% PIB)', coef=L.divida.mean(), ep=L.divida.std()))
pd.DataFrame(R).to_csv('amplificacao_divida.csv', index=False)
print(pd.DataFrame(R).round(4).to_string())

# ---- limiar
taus = np.unique(np.round(np.percentile(L.divida, np.arange(15, 86, 2.5)), 1))
def perfil(df, y, divcol='divida'):
    out = []
    for t in taus:
        a = (df[divcol] > t).astype(float)
        for c in ['PRE', 'INF']:
            df[f'bh_x_{c}'] = df.w_br / 10 * a * (df.classe == c); df[f'h_x_{c}'] = a * (df.classe == c)
        x = ['b_x_PRE', 'b_x_INF', 'bh_x_PRE', 'bh_x_INF', 'h_x_PRE', 'h_x_INF']
        m, d = fit(y, df, x)
        out.append(dict(desfecho=y, tau=t, ssr=float((m.resids ** 2).sum()), coef=m.params['bh_x_PRE'], ep=m.std_errors['bh_x_PRE'],
                        t=m.tstats['bh_x_PRE'], n_acima=int((d[divcol] > t).sum()), n_abaixo=int((d[divcol] <= t).sum()),
                        base=m.params['b_x_PRE']))
    return pd.DataFrame(out)
T = []
rng = np.random.default_rng(1)
anos = sorted(L.ano.unique())
for y in ['aceite', 'log_oferta']:
    P = perfil(L.copy(), y); best = P.loc[P.ssr.idxmin()]; supt = P.t.abs().max()
    # permutação: embaralha a série anual de dívida entre anos (preserva a variação dentro do ano)
    dm = L.groupby('ano').divida.mean(); sup_perm = []
    for b in range(99):
        perm = dict(zip(anos, rng.permutation(anos)))
        Lb = L.copy(); Lb['divida'] = Lb.divida - Lb.ano.map(dm) + Lb.ano.map(perm).map(dm)
        sup_perm.append(perfil(Lb, y).t.abs().max())
    P['tau_escolhido'] = best.tau; P['sup_t'] = supt; P['p_perm'] = (1 + np.sum(np.array(sup_perm) >= supt)) / 100
    T.append(P)
    print(f'\n{y}: tau* = {best.tau} (acima {best.n_acima}, abaixo {best.n_abaixo}); base {best.base:.3f}; '
          f'adicional acima {best.coef:.3f} ({best.ep:.3f}); sup|t| = {supt:.2f}; p perm = {P.p_perm.iloc[0]:.2f}')
    print(P[['tau', 'coef', 'ep', 't', 'n_acima']].round(3).to_string(index=False))
pd.concat(T).to_csv('amplificacao_limiar.csv', index=False)

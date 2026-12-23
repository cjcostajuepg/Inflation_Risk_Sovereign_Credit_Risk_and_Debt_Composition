"""Robustez da identificação no estudo de eventos fiscais (frequência semanal).

Ameaças tratadas:
 (1) Exclusão: notícias fiscais podem alterar a necessidade de financiamento do
     Tesouro diretamente, e não só via prêmio de risco (Proposição 1(c)).
     -> eventos separados em 'financiamento' x 'credibilidade';
     -> controles de vencimentos da semana (proxy pelo volume emitido de cada título);
     -> teste de volume: eventos alteram a oferta total?
     -> limites de Conley, Hansen e Rossi (2012) para efeito direto gamma != 0.
 (2) Instrumentos fracos (16 eventos):
     -> F efetivo (Montiel Olea e Pflueger, 2013; com um instrumento = F robusto);
     -> intervalos de Anderson-Rubin com erros HAC;
     -> inferência por randomização (datas de evento placebo);
     -> instrumento contínuo: surpresa do CDS idiossincrático na janela do evento;
     -> identificação por heteroscedasticidade (Rigobon e Sack, 2004), que usa todas as semanas.
Saídas: identificacao_resultados.csv, identificacao_ar_rs_chr.csv, identificacao_placebo.csv
"""
import pandas as pd, numpy as np, statsmodels.api as sm, warnings
from linearmodels.iv import IV2SLS
warnings.filterwarnings('ignore')
RNG = np.random.default_rng(20261202); NPLAC = 1000; BW = 4

# ---------------------------------------------------------------- base semanal
L = pd.read_csv('leiloes_com_eventos.csv', parse_dates=['data', 'venc'])
L['pu'] = L.fin / L.aceito_q.replace(0, np.nan)
L['pu'] = L.pu.fillna(L.groupby(['titulo', 'venc']).pu.transform('median'))
L['of_fin'] = L.oferta_q * L.pu; L['ven_fin'] = L.fin
L['wk'] = L.data.dt.to_period('W-FRI')
W = L.pivot_table(index='wk', columns='classe', values=['of_fin', 'ven_fin', 'aceite'],
                  aggfunc={'of_fin': 'sum', 'ven_fin': 'sum', 'aceite': 'mean'})
W.columns = [f'{a}_{b}' for a, b in W.columns]
W = W.reindex(pd.period_range(W.index.min(), W.index.max(), freq='W-FRI'))
for v in ['of_fin', 'ven_fin']:
    tot = W[[f'{v}_{c}' for c in ['LFT', 'PRE', 'INF']]].sum(axis=1, min_count=1)
    W[f'sh_{v}_LFT'] = 100 * W[f'{v}_LFT'] / tot
    W[f'log_{v}_tot'] = 100 * np.log(tot)
W['aceite_gap'] = W.aceite_PRE - W.aceite_LFT

# vencimentos: soma do financeiro emitido de cada título que vence nas 4 semanas seguintes (R$ bi)
V = L.groupby(['classe', 'venc']).fin.sum().reset_index(); V['wk'] = V.venc.dt.to_period('W-FRI')
for c in ['LFT', 'PRE', 'INF']:
    v = V[V.classe == c].groupby('wk').fin.sum().reindex(W.index, fill_value=0) / 1e9
    W[f'venc4_{c}'] = sum(v.shift(-j).fillna(0) for j in range(4))
VENC = ['venc4_LFT', 'venc4_PRE', 'venc4_INF']

# CDS semanal (soma das variações diárias; componente idiossincrático e comum)
C = pd.read_csv('../4_leiloes_did/cds_br_decomposicao_diaria.csv', parse_dates=['data'])
C['wk'] = C.data.dt.to_period('W-FRI')
Cw = C.groupby('wk')[['idio', 'global']].sum()
W['d_idio'] = Cw.idio.reindex(W.index); W['d_glob'] = Cw['global'].reindex(W.index)

# eventos: semana, sinal, surpresa (variação de 2 dias do CDS idiossincrático, cds_janela_eventos)
E = pd.read_csv('calendario_eventos_fiscais.csv', parse_dates=['data'])
E['wk'] = E.data.dt.to_period('W-FRI')
E.loc[(E.data.dt.dayofweek == 4) & E.horario.fillna('').str.contains('noite|após'), 'wk'] += 1
cs = C.set_index('data').idio.cumsum(); bd = cs.index
E['surp'] = [cs.iloc[min(i + 1, len(cs) - 1)] - cs.iloc[i - 1] for i in [bd.searchsorted(d) for d in E.data]]

def zvars(ev, pref):
    z = pd.Series(0.0, index=W.index); s = pd.Series(0.0, index=W.index)
    for _, e in ev.iterrows():
        if e.wk in z.index: z[e.wk] += e.sinal; s[e.wk] += e.surp
    W[f'z_{pref}'] = z; W[f's_{pref}'] = s
Ef = E[E.tipo == 'fiscal']
GR = {'fiscal': Ef, 'financ': Ef[Ef.canal == 'financiamento'], 'cred': Ef[Ef.canal == 'credibilidade'],
      'cred_estrito': Ef[(Ef.canal == 'credibilidade') & (Ef.canal_ambiguo == 0)],
      'financ_estrito': Ef[(Ef.canal == 'financiamento') & (Ef.canal_ambiguo == 0)],
      'rating': E[E.tipo == 'rating']}
for k, ev in GR.items(): zvars(ev, k)

# desfecho: janela de duas semanas (t e t+1), como no estudo de eventos (k = 0 e 1).
# 'cond': só semanas em que houve oferta de LFT na janela, como na Tabela 6 do artigo;
# 'incond': LFT não ofertada conta como zero (o calendário de LFT era quinzenal ou mensal em 2010-2019).
for v in ['of_fin', 'ven_fin']:
    lft = W[f'{v}_LFT'].fillna(0); tot = W[[f'{v}_{c}' for c in ['LFT', 'PRE', 'INF']]].fillna(0).sum(axis=1)
    lft2 = lft + lft.shift(-1); tot2 = tot + tot.shift(-1)
    W[f'{v}_incond'] = (100 * lft2 / tot2).where(tot2 > 0)
    W[f'{v}_cond'] = W[f'{v}_incond'].where(lft2 > 0)
    W[f'log_{v}_tot2'] = (100 * np.log(tot2)).where(tot2 > 0)
W['gap_m'] = pd.concat([W.aceite_gap, W.aceite_gap.shift(-1)], axis=1).mean(axis=1)
Y = {'of_fin_cond': 'LFT na oferta (p.p.)', 'ven_fin_cond': 'LFT nas vendas (p.p.)', 'gap_m': 'Aceite PRE − LFT (p.p.)',
     'of_fin_incond': 'LFT na oferta, incondicional (p.p.)', 'ven_fin_incond': 'LFT nas vendas, incondicional (p.p.)'}
W['ano'] = W.index.year

def design(y, extra=()):
    cols = [y, 'd_idio', 'ano'] + list(extra) + [c for c in W.columns if c.startswith(('z_', 's_'))]
    d = W[cols].dropna(subset=[y, 'd_idio'] + list(extra)).copy()
    fe = pd.get_dummies(d.ano, prefix='a', drop_first=True).astype(float)
    return d, pd.concat([pd.Series(1.0, index=d.index, name='const'), fe] + [d[list(extra)]] if extra else
                        [pd.Series(1.0, index=d.index, name='const'), fe], axis=1)

def ols(yv, X):
    return sm.OLS(yv, X).fit(cov_type='HAC', cov_kwds={'maxlags': BW})

rows = []
def reg(nome, y, inst, grupo, extra=()):
    d, X = design(y, extra)
    z = d[f'{inst}_{grupo}']
    rf = ols(d[y], pd.concat([X, z.rename('z')], axis=1))            # forma reduzida
    fs = ols(d.d_idio, pd.concat([X, z.rename('z')], axis=1))         # primeiro estágio
    iv = IV2SLS(d[y], X, d[['d_idio']], z.to_frame('z')).fit(cov_type='kernel', kernel='bartlett', bandwidth=BW)
    rows.append(dict(especificacao=nome, desfecho=Y[y], instrumento=inst, grupo=grupo,
                     n_eventos=len(GR[grupo]), n_ev_amostra=int((z != 0).sum()), N=int(rf.nobs), controles='+'.join(extra) if extra else 'efeitos de ano',
                     rf=rf.params['z'], rf_ep=rf.bse['z'], rf_p=rf.pvalues['z'],
                     pe=fs.params['z'], pe_ep=fs.bse['z'], F_efetivo=(fs.params['z'] / fs.bse['z'])**2,
                     iv_10pb=10 * iv.params['d_idio'], iv_ep_10pb=10 * iv.std_errors['d_idio'], iv_p=iv.pvalues['d_idio']))
    return d, X, z

# --- (A) formas reduzidas e 2SLS, por grupo e instrumento
for y in Y:
    for g in ['fiscal', 'financ', 'cred', 'financ_estrito', 'cred_estrito']:
        for inst in ['z', 's']:
            reg('base', y, inst, g)
    for inst in ['z', 's']:
        reg('vencimentos', y, inst, 'fiscal', VENC)
        reg('vencimentos + CDS comum', y, inst, 'fiscal', VENC + ['d_glob'])
# teste de volume: eventos mudam a oferta total da semana?
for g in ['fiscal', 'financ', 'cred']:
    d, X = design('log_of_fin_tot2')
    m = ols(d.log_of_fin_tot2, pd.concat([X, d[f'z_{g}'].rename('z')], axis=1))
    rows.append(dict(especificacao='volume', desfecho='Oferta total em duas semanas (100·log)', instrumento='z', grupo=g, n_eventos=len(GR[g]),
                     n_ev_amostra=int((d[f'z_{g}'] != 0).sum()),
                     N=int(m.nobs), controles='efeitos de ano', rf=m.params['z'], rf_ep=m.bse['z'], rf_p=m.pvalues['z']))
R = pd.DataFrame(rows); R.to_csv('identificacao_resultados.csv', index=False)

# --- (B) Anderson-Rubin (HAC), randomização, Conley-Hansen-Rossi, Rigobon-Sack
GRID = np.linspace(-6, 6, 2401)   # p.p. por p.b.
def ar_ci(y, inst, grupo, extra=()):
    d, X = design(y, extra); z = d[f'{inst}_{grupo}'].rename('z'); XZ = pd.concat([X, z], axis=1)
    acc = [b for b in GRID if ols(d[y] - b * d.d_idio, XZ).pvalues['z'] > 0.05]
    if not acc: return (np.nan, np.nan, 'vazio')
    lo, hi = min(acc), max(acc)
    tipo = 'ilimitado' if (lo <= GRID[0] or hi >= GRID[-1]) else ('desconexo' if len(acc) < round((hi - lo) / (GRID[1] - GRID[0])) + 1 else 'fechado')
    return 10 * lo, 10 * hi, tipo

def placebo(y, grupo):
    """Sorteia semanas sem evento fiscal, mantendo sinais e surpresas; p-valor bicaudal das estatísticas t
    da forma reduzida (dummy) e do 2SLS (surpresa)."""
    d, X = design(y); ev = GR[grupo]; n = len(ev)
    pool = d.index[(d[[f'z_{g}' for g in ['fiscal', 'rating']]].abs().sum(axis=1) == 0)]
    def stats(zd, zs):
        t_rf = ols(d[y], pd.concat([X, zd.rename('z')], axis=1)).tvalues['z']
        iv = IV2SLS(d[y], X, d[['d_idio']], zs.to_frame('z')).fit(cov_type='kernel', kernel='bartlett', bandwidth=BW)
        return t_rf, iv.tstats['d_idio']
    t0 = stats(d[f'z_{grupo}'], d[f's_{grupo}'])
    T = []
    for _ in range(NPLAC):
        wks = RNG.choice(pool, size=n, replace=False)
        zd = pd.Series(0.0, index=d.index); zs = pd.Series(0.0, index=d.index)
        zd[wks] = ev.sinal.values
        # surpresa placebo: variação semanal efetivamente observada nessas semanas (mesma escala)
        zs[wks] = d.d_idio[wks].values
        T.append(stats(zd, zs))
    T = np.array(T)
    return dict(t_rf=t0[0], p_rand_rf=np.mean(np.abs(T[:, 0]) >= abs(t0[0])),
                t_iv=t0[1], p_rand_iv=np.mean(np.abs(T[:, 1]) >= abs(t0[1])))

def chr_bound(y, inst, grupo):
    """Conley-Hansen-Rossi (2012), 'union of confidence intervals': efeito direto do evento
    gamma em [0, f*RF], f = fração da forma reduzida atribuída ao canal da necessidade de financiamento.
    Retorna a maior fração f para a qual o IC de 95% do 2SLS ainda exclui zero."""
    d, X = design(y); z = d[f'{inst}_{grupo}']
    rf = ols(d[y], pd.concat([X, z.rename('z')], axis=1)).params['z']
    out = []
    for f in np.linspace(0, 1, 101):
        lo_all, hi_all = np.inf, -np.inf
        for g in np.linspace(0, f * rf, 11):
            iv = IV2SLS(d[y] - g * z, X, d[['d_idio']], z.to_frame('z')).fit(cov_type='kernel', kernel='bartlett', bandwidth=BW)
            b, se = iv.params['d_idio'], iv.std_errors['d_idio']
            lo_all, hi_all = min(lo_all, b - 1.96 * se), max(hi_all, b + 1.96 * se)
        out.append((f, lo_all, hi_all))
    ok = [f for f, lo, hi in out if lo > 0 or hi < 0]
    return max(ok) if ok else 0.0

def rigobon_sack(y, grupo='fiscal', B=2000):
    """beta = [Cov_E(x,y) - Cov_N(x,y)] / [Var_E(x) - Var_N(x)], x = d_idio, y residualizado em efeitos de ano;
    E = semanas com evento fiscal (k=0), N = demais. IC por bootstrap estratificado."""
    d, X = design(y)
    ry = sm.OLS(d[y], X).fit().resid; rx = sm.OLS(d.d_idio, X).fit().resid
    ev = d[f'z_{grupo}'].abs() > 0
    def est(ix_e, ix_n):
        ce = np.cov(rx[ix_e], ry[ix_e])[0, 1]; cn = np.cov(rx[ix_n], ry[ix_n])[0, 1]
        ve = rx[ix_e].var(ddof=1); vn = rx[ix_n].var(ddof=1)
        return (ce - cn) / (ve - vn), ve / vn
    ie, inn = np.where(ev)[0], np.where(~ev)[0]
    b0, ratio = est(rx.index[ie], rx.index[inn])
    bs = []
    for _ in range(B):
        se_ = RNG.choice(ie, len(ie)); sn_ = RNG.choice(inn, len(inn))
        bs.append(est(rx.index[se_], rx.index[sn_])[0])
    bs = np.array(bs)
    return dict(rs_10pb=10 * b0, rs_ic_lo=10 * np.percentile(bs, 2.5), rs_ic_hi=10 * np.percentile(bs, 97.5),
                razao_var=ratio, n_semanas_evento=int(ev.sum()))

B2 = []
for y in Y:
    for g in ['fiscal', 'cred']:
        rec = dict(desfecho=Y[y], grupo=g)
        for inst in ['z', 's']:
            lo, hi, tp = ar_ci(y, inst, g); rec[f'ar_{inst}_lo'], rec[f'ar_{inst}_hi'], rec[f'ar_{inst}_tipo'] = lo, hi, tp
            rec[f'chr_fracao_max_{inst}'] = chr_bound(y, inst, g)
        rec.update(placebo(y, g))
        rec.update(rigobon_sack(y, g))
        B2.append(rec)
B2 = pd.DataFrame(B2); B2.to_csv('identificacao_ar_rs_chr.csv', index=False)

pd.set_option('display.width', 260); pd.set_option('display.max_columns', 30)
print(R[R.especificacao != 'volume'][['especificacao', 'desfecho', 'instrumento', 'grupo', 'n_ev_amostra', 'rf', 'rf_p', 'F_efetivo', 'iv_10pb', 'iv_ep_10pb', 'iv_p']].round(3).to_string())
print(R[R.especificacao == 'volume'][['grupo', 'rf', 'rf_ep', 'rf_p']].round(3).to_string())
print(B2.round(3).T.to_string())

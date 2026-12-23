"""Projeções locais com a composição do ESTOQUE (série do BCB, desde 2000).

A. Choque idiossincrático de CDS (resíduo de ΔCDS_BR sobre ΔCDS do México, África do Sul, Indonésia e Turquia),
   2009–2026, e componente global para comparação.
B. Choque de EMBI (ΔEMBI+ Brasil, bruto), 2001–2024, com e sem 2002–2003.
C. Episódio de 2002: previsão fora da amostra a partir dos coeficientes de B
   estimados em 2004–2024, comparada com a variação observada.
Mesma especificação das projeções locais da Seção 4 (3 defasagens, controles
macro contemporâneos e defasados, erros HAC), com horizonte de 24 meses.
"""
import pandas as pd, numpy as np, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore')
U = '../dados_brutos/'
def cds(f):
    c = pd.read_csv(U + f); c.index = pd.to_datetime(c.Date, format='%m/%d/%Y'); return c.Price.astype(float).sort_index()
def cds_d(f):   # CDS diário -> último valor do mês
    c=pd.read_csv(U+f,encoding='utf-8-sig'); c.index=pd.to_datetime(c.Date,format='%m/%d/%Y')
    return pd.to_numeric(c.Price.astype(str).str.replace(',',''),errors='coerce').sort_index().resample('MS').last()

F = pd.read_csv('../2_brasil_base/base_mensal_brasil_completa.csv', parse_dates=['mes']).set_index('mes')
F = F[F.mes_incompleto == 0]
F['cds_mx'] = cds('MXGV5YUSAC_Overview.csv'); F['cds_za'] = cds('ZAGV5YUSAC_Overview.csv')
F['d_cds_mx'] = F.cds_mx.diff(); F['d_cds_za'] = F.cds_za.diff()
for _n in ['ID','TR']: F[f'd_cds_{_n.lower()}']=cds_d(f'{_n}GV5YUSAC_Overview.csv').diff().reindex(F.index)
F['d_selic'] = F.selic_meta_fim.diff(); F['d_expinf'] = F.ipca_esperado_12m.diff()
F['dlog_fx'] = 100 * np.log(F.cambio_fim).diff()
s = F[['d_cds','d_cds_mx','d_cds_za','d_cds_id','d_cds_tr']].dropna()
r = sm.OLS(s.d_cds, sm.add_constant(s[['d_cds_mx','d_cds_za','d_cds_id','d_cds_tr']])).fit()
F['choque_idio'] = r.resid; F['cds_global'] = r.fittedvalues

H = 24; SCALE = 50; CTRL = ['d_selic', 'd_expinf', 'dlog_fx']
def lp(df, y, shock, controls=CTRL, p=3, H=H):
    rows = []
    for h in range(H + 1):
        d = pd.DataFrame({'dy': df[y].shift(-h) - df[y].shift(1), 's': df[shock]})
        for k in range(1, p + 1):
            d[f'y_l{k}'] = df[y].shift(k); d[f's_l{k}'] = df[shock].shift(k)
            for c in controls: d[f'{c}_l{k}'] = df[c].shift(k)
        for c in controls: d[c] = df[c]
        d = d.dropna()
        r = sm.OLS(d.dy, sm.add_constant(d.drop(columns='dy'))).fit(cov_type='HAC', cov_kwds={'maxlags': h + 1})
        rows.append(dict(h=h, b=r.params['s'] * SCALE, se=r.bse['s'] * SCALE, p=r.pvalues['s'], n=int(r.nobs),
                         inicio=d.index.min().date(), fim=d.index.max().date()))
    return pd.DataFrame(rows)

OUT = {'share_estoque_bcb_LFT_pct': 'LFT no estoque (p.p.)', 'share_estoque_bcb_LTN_pct': 'LTN no estoque (p.p.)'}
SPEC = {
    'A1 CDS idiossincrático, 2009–2026': ('choque_idio', F.loc['2009-01':]),
    'A2 CDS componente global, 2009–2026': ('cds_global', F.loc['2009-01':]),
    'B1 EMBI, 2001–2024': ('d_embi', F.loc[:'2024-07']),
    'B2 EMBI, 2004–2024 (sem 2002–2003)': ('d_embi', F.loc['2004-01':'2024-07']),
}
res = []
for sn, (sh, df) in SPEC.items():
    for y, lab in OUT.items():
        t = lp(df, y, sh); t['desfecho'] = lab; t['especificacao'] = sn; res.append(t)
R = pd.concat(res); R.to_csv('lp_estoque_resultados.csv', index=False)

pd.set_option('display.width', 250)
for sn in SPEC:
    t = R[R.especificacao == sn]
    tab = t[t.h.isin([0, 3, 6, 12, 18, 24])].pivot_table(index='desfecho', columns='h', values='b').round(2)
    pv = t[t.h.isin([0, 3, 6, 12, 18, 24])].pivot_table(index='desfecho', columns='h', values='p')
    print(f'\n== {sn} | N(h=0)={int(t[t.h==0].n.iloc[0])} | {t[t.h==0].inicio.iloc[0]} a {t[t.h==0].fim.iloc[0]}')
    print((tab.astype(str) + pv.map(lambda v: '**' if v < .05 else ('*' if v < .1 else ''))).to_string())

# --- C. Episódio de 2002: previsão fora da amostra (coeficientes de B2) ------------
# Em 2002 a depreciação cambial elevou o valor das NTN-D (indexadas ao dólar), o que reduz
# mecanicamente a participação de LFT e LTN no total. Por isso reporta-se também a LTN,
# cuja queda não decorre dessa valorização, e a razão LFT/(LFT+LTN), livre do efeito.
t0 = pd.Timestamp('2002-04-01'); emb = F.d_embi
F['lft_sobre_lft_ltn'] = 100 * F.share_estoque_bcb_LFT_pct / (F.share_estoque_bcb_LFT_pct + F.share_estoque_bcb_LTN_pct)
coef = {k: R[(R.especificacao.str.startswith('B2')) & (R.desfecho == OUT[k])].set_index('h').b / SCALE for k in OUT}
rows = []
for h in [3, 6, 9, 12]:
    th = t0 + pd.DateOffset(months=h); tb = t0 - pd.DateOffset(months=1)
    rec = dict(horizonte_meses=h, ate=th.strftime('%Y-%m'), var_embi_pb=F.embi_fim[th] - F.embi_fim[tb])
    for k, nm in [('share_estoque_bcb_LFT_pct', 'LFT'), ('share_estoque_bcb_LTN_pct', 'LTN')]:
        rec[f'{nm}_prevista_pp'] = sum(coef[k][h - j] * emb[t0 + pd.DateOffset(months=j)] for j in range(h + 1))
        rec[f'{nm}_observada_pp'] = F[k][th] - F[k][tb]
    rec['LFT_sobre_LFT_LTN_observada_pp'] = F.lft_sobre_lft_ltn[th] - F.lft_sobre_lft_ltn[tb]
    rows.append(rec)
E = pd.DataFrame(rows); E.to_csv('episodio_2002_previsao.csv', index=False)
print('\n== Episódio 2002 (início abr/2002; coeficientes estimados em 2004–2024)'); print(E.round(1).to_string(index=False))

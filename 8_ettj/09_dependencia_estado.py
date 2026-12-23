"""Teste de dependência de estado (Bassetto e Miller, 2025): a inflação implícita reage mais às notícias fiscais
quando a situação fiscal é pior?
(3) Mudança de regime: a sensibilidade semanal desde 2021 em relação ao período anterior.

(1) Semanal, 2009-2026: variação semanal da inflação implícita de 5 anos (média de três dias nas pontas, como no
    artigo) sobre a variação semanal do componente idiossincrático do CDS (notícia fiscal), interagida com a dívida
    bruta do governo geral (% do PIB) do mês anterior, padronizada. Controle: componente comum do CDS e sua
    interação. Erros de Newey-West (4 defasagens). Também por subamostra (dívida acima/abaixo da mediana).
(2) Eventos: variação da inflação implícita na janela de dois dias dos anúncios fiscais (com sinal: piora = +1,
    melhora = -1) sobre a dívida bruta do mês anterior.
Saídas: dependencia_estado.csv e dependencia_estado_eventos.csv"""
import pandas as pd, numpy as np
import statsmodels.formula.api as smf

B = pd.read_csv('bei_diaria.csv', parse_dates=['data']).set_index('data')
bei = (100 * B.bei_5a).rolling(3, center=True, min_periods=2).mean()          # p.b., média de três dias
C = pd.read_csv('../4_leiloes_did/cds_br_decomposicao_diaria.csv', parse_dates=['data']).set_index('data')
M = pd.read_csv('premio_inflacao_mensal.csv')
M['mes'] = pd.PeriodIndex(M.mes, freq='M')
divida = M.set_index('mes').dbgg_pct_pib

# ---------- (1) semanal
W = pd.DataFrame({'bei': bei.resample('W-FRI').last(),
                  'idio': C.idio.resample('W-FRI').sum(min_count=1),
                  'glob': C['global'].resample('W-FRI').sum(min_count=1)})
W['d_bei'] = W.bei.diff()
W['mes_ant'] = (W.index.to_period('M') - 1)
W['divida'] = W.mes_ant.map(divida)
W = W.dropna(subset=['d_bei', 'idio', 'glob', 'divida'])
W['div_z'] = (W.divida - W.divida.mean()) / W.divida.std()
W['alta'] = (W.divida > W.divida.median()).astype(int)
W['idio10'] = W.idio / 10; W['glob10'] = W['glob'] / 10                    # por 10 p.b. de CDS

linhas = []
def guarda(nome, r, termos, n):
    for t in termos:
        linhas.append(dict(especificacao=nome, termo=t, coef=r.params[t], ep=r.bse[t], p=r.pvalues[t], n=n))

nw = dict(cov_type='HAC', cov_kwds={'maxlags': 4})
r0 = smf.ols('d_bei ~ idio10 + glob10', W).fit(**nw)
guarda('Sem interação', r0, ['idio10', 'glob10'], len(W))
r1 = smf.ols('d_bei ~ idio10 * div_z + glob10 * div_z', W).fit(**nw)
guarda('Interação com a dívida (padronizada)', r1, ['idio10', 'idio10:div_z', 'glob10', 'glob10:div_z'], len(W))
for k, nome in [(0, 'Dívida abaixo da mediana'), (1, 'Dívida acima da mediana')]:
    S = W[W.alta == k]
    r = smf.ols('d_bei ~ idio10 + glob10', S).fit(**nw)
    guarda(nome, r, ['idio10', 'glob10'], len(S))
# diferença entre subamostras
r2 = smf.ols('d_bei ~ idio10 * alta + glob10 * alta', W).fit(**nw)
guarda('Diferença (acima - abaixo)', r2, ['idio10:alta', 'glob10:alta'], len(W))
# dívida em queda vs em alta: variação em 12 meses
W['ddiv12'] = W.mes_ant.map(divida.diff(12))
W2 = W.dropna(subset=['ddiv12']).copy()
W2['ddiv_z'] = (W2.ddiv12 - W2.ddiv12.mean()) / W2.ddiv12.std()
r3 = smf.ols('d_bei ~ idio10 * ddiv_z + glob10 * ddiv_z', W2).fit(**nw)
guarda('Interação com a variação da dívida em 12 meses', r3, ['idio10', 'idio10:ddiv_z'], len(W2))
# subperíodos
for a, b, nome in [('2009', '2014', '2009-2014'), ('2015', '2020', '2015-2020'), ('2021', '2026', '2021-2026')]:
    S = W.loc[a:b]
    r = smf.ols('d_bei ~ idio10 + glob10', S).fit(**nw)
    guarda(f'Subperíodo {nome}', r, ['idio10'], len(S))

# mudança de regime: desde 2021 versus antes, com e sem a interação com a dívida
W['pos2021'] = (W.index >= '2021-01-01').astype(int)
r4 = smf.ols('d_bei ~ idio10 * pos2021 + glob10 * pos2021', W).fit(**nw)
guarda('Diferença (desde 2021 - antes)', r4, ['idio10', 'idio10:pos2021'], len(W))
r5 = smf.ols('d_bei ~ idio10 * pos2021 + idio10 * div_z + glob10 * pos2021 + glob10 * div_z', W).fit(**nw)
guarda('Diferença desde 2021, controlando pela dívida', r5, ['idio10:pos2021', 'idio10:div_z'], len(W))
R = pd.DataFrame(linhas)
R.to_csv('dependencia_estado.csv', index=False)
print(R.round(3).to_string(index=False))
print('dívida: média', round(W.divida.mean(), 1), 'dp', round(W.divida.std(), 1), 'mediana', round(W.divida.median(), 1))

# ---------- (2) eventos
s = 100 * B.bei_5a; ma = s.rolling(3, center=True, min_periods=2).mean(); idx = s.index
E = pd.read_csv('../5_eventos_fiscais/calendario_eventos_fiscais.csv', parse_dates=['data'])
E = E[E.tipo != 'rating'].copy()
def jan(serie, d):
    i = idx.searchsorted(d)
    if i - 1 < 0 or i + 1 >= len(idx): return np.nan
    return serie.iloc[i + 1] - serie.iloc[i - 1]
E['d_bei_ma'] = [jan(ma, d) for d in E.data]
E['divida'] = (E.data.dt.to_period('M') - 1).map(divida)
E = E.dropna(subset=['d_bei_ma', 'divida'])
E['resp'] = E.sinal * E.d_bei_ma                                            # reação na direção da notícia
re_ = smf.ols('resp ~ divida', E).fit(cov_type='HC1')
corr = np.corrcoef(E.divida, E.resp)[0, 1]
out = pd.DataFrame([dict(n=len(E), coef_divida=re_.params['divida'], ep=re_.bse['divida'], p=re_.pvalues['divida'],
                         correlacao=corr,
                         media_divida_baixa=E.loc[E.divida <= E.divida.median(), 'resp'].mean(),
                         media_divida_alta=E.loc[E.divida > E.divida.median(), 'resp'].mean())])
out.to_csv('dependencia_estado_eventos.csv', index=False)
print(out.round(3).to_string(index=False))
print(E[['data', 'sinal', 'divida', 'd_bei_ma', 'resp']].round({'divida': 1, 'd_bei_ma': 1, 'resp': 1}).to_string(index=False))

"""Diferença em diferenças nos leilões (eq. 9 do artigo) com a variação da inflação implícita de 5 anos na janela
semanal (do 6º ao 1º dia útil antes do primeiro leilão da semana), sozinha e junto com a do CDS.
Mesma amostra, efeitos fixos (semana, classe x ano, faixa de prazo) e agrupamento por semana de 11_did_janela_semanal.py.
Choques por 10 p.b. Saída: did_inflacao_implicita.csv"""
import pandas as pd, numpy as np, warnings
from linearmodels.iv.absorbing import AbsorbingLS
warnings.filterwarnings('ignore')
L = pd.read_csv('../4_leiloes_did/leiloes_painel_premio.csv', parse_dates=['data', 'venc'])
comp = pd.read_csv('../4_leiloes_did/cds_br_decomposicao_diaria.csv', parse_dates=['data']).set_index('data')
B = pd.read_csv('bei_diaria.csv', parse_dates=['data']).set_index('data')
def janela(serie, dt, a, b):
    idx = serie.index; i = idx.searchsorted(dt)
    if i - a < 0 or i - b >= len(idx): return np.nan
    return serie.iloc[i - b] - serie.iloc[i - a]
cds = comp['br'].cumsum()
bei = 100 * B['bei_5a']                      # p.b.
bei3 = 100 * B['bei_3a']
bei_ma = bei.rolling(3, center=True, min_periods=2).mean()   # média de três dias: reduz o ruído de ajuste das curvas
L['t0'] = L.groupby('semana').data.transform('min'); L['t1'] = L.groupby('semana').data.transform('max')
W = L[['semana', 't0', 't1']].drop_duplicates('semana').copy()
W['w_cds'] = [janela(cds, t, 6, 1) for t in W.t0]
W['w_bei'] = [janela(bei, t, 6, 1) for t in W.t0]
W['w_bei3'] = [janela(bei3, t, 6, 1) for t in W.t0]
W['w_bei_ma'] = [janela(bei_ma, t, 6, 1) for t in W.t0]
W['wf_bei'] = [janela(bei, t, 0, -5) for t in W.t1]      # placebo: cinco dias após o último leilão
L = L.merge(W.drop(columns=['t0', 't1']), on='semana').dropna(subset=['w_cds', 'w_bei']).copy()
def inter(var, tag):
    for c in ['PRE', 'INF']: L[f'{tag}_x_{c}'] = L[var] / 10 * (L.classe == c)
    return [f'{tag}_x_PRE', f'{tag}_x_INF']
FE = ['semana', 'classe_ano', 'prazo_b']
def fit(y, xs, df=None):
    df = (L if df is None else df).dropna(subset=[y] + xs)
    a = pd.DataFrame({k: pd.Categorical(df[k]) for k in FE}, index=df.index)
    m = AbsorbingLS(df[y], df[xs], absorb=a, drop_absorbed=True)
    return m.fit(cov_type='clustered', clusters=pd.Categorical(df['semana']).codes), df
xc = inter('w_cds', 'c'); xb = inter('w_bei', 'b'); xb3 = inter('w_bei3', 'b3'); xm = inter('w_bei_ma', 'm'); xf = inter('wf_bei', 'f')
R = []
for y in ['aceite', 'log_oferta', 'parcial']:
    for nome, xs in [('inflação implícita', xb), ('CDS (mesma amostra)', xc), ('ambos', xb + xc),
                     ('inflação implícita 3 anos', xb3), ('média de 3 dias', xm), ('média de 3 dias + CDS', xm + xc), ('placebo: 5 dias depois', xf), ('ambos, desde 2016', xb + xc)]:
        df = L[L.ano >= 2016] if 'desde 2016' in nome else None
        m, d = fit(y, xs, df)
        for x in xs:
            if x.endswith('_PRE') or x.endswith('_INF'):
                R.append(dict(especificacao=nome, desfecho=y, variavel=x, coef=m.params[x], ep=m.std_errors[x], p=m.pvalues[x], N=int(m.nobs), semanas=d.semana.nunique()))
R = pd.DataFrame(R); R.to_csv('did_inflacao_implicita.csv', index=False)
ws = L.drop_duplicates('semana')
print('autocorrelação da variação diária:', round(bei.diff().autocorr(), 2))
print('semanas:', ws.semana.nunique(), '| dp semanal: inflação implícita', round(ws.w_bei.std(), 1), 'p.b.; CDS', round(ws.w_cds.std(), 1), 'p.b.; corr', round(ws.w_bei.corr(ws.w_cds), 2))
R['est'] = R.apply(lambda r: f"{r.coef:7.3f} ({r.ep:5.3f}) p={r.p:.3f}", axis=1)
print(R.pivot_table(index=['desfecho', 'especificacao'], columns='variavel', values='est', aggfunc='first').to_string())

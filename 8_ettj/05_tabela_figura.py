"""Tabela (tabela_premio_inflacao_pt.tex) e figura (premio_inflacao_cds_lft.png) da subseção sobre o
prêmio de risco de inflação. Uso: python 05_tabela_figura.py ../artigo/tabelas ../artigo/figuras"""
import sys, pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
dt = sys.argv[1] if len(sys.argv) > 1 else '.'; df = sys.argv[2] if len(sys.argv) > 2 else '.'
A = pd.read_csv('lp_premio_resultados_anbima.csv'); S = pd.read_csv('lp_premio_resultados_selic.csv')
def cel(T, y, ch, c, h):
    r = T[(T.y == y) & (T.choques == ch) & (T.choque == c) & (T.h == h)].iloc[0]
    t = abs(r.b / r.ep); st = '***' if t > 2.576 else '**' if t > 1.96 else '*' if t > 1.645 else ''
    f = lambda x: f'{x:.2f}'.replace('.', '{,}').replace('-', '$-$')
    return f(r.b) + st, '(' + f(r.ep) + ')', int(r.n)
cols = [(A, 'e_pri', 'e_pri'), (S, 'e_pri', 'e_pri'), (S, 'e_pri+e_cds', 'e_pri'), (S, 'e_pri+e_cds', 'e_cds')]
def linhas(rot, y, h):
    v = [cel(T, y, ch, c, h) for T, ch, c in cols]
    return [rot + ' & ' + ' & '.join(x[0] for x in v) + r' \\', ' & ' + ' & '.join(x[1] for x in v) + r' \\[2pt]'], [x[2] for x in v]
L = [r'\begin{table}[htbp]', r'\centering', r'\begin{threeparttable}',
     r'\caption{Projeções locais: prêmio de risco de inflação e CDS (choques de +50 p.b.)}', r'\label{tab:premio}',
     r'\footnotesize', r'\begin{tabular}{lcccc}', r'\toprule',
     r' & (1) & (2) & (3) & (4) \\',
     r'Choque & Prêmio & Prêmio & Prêmio & CDS \\',
     r'Inflação implícita & ANBIMA & Selic & \multicolumn{2}{c}{Selic, conjuntamente} \\',
     r'Amostra & 2016--2026 & 2009--2026 & \multicolumn{2}{c}{2009--2026} \\', r'\midrule',
     r'\multicolumn{5}{l}{\textit{A. Emissões, mês do choque (p.p.)}} \\']
for rot, y in [('LFT na oferta', 'share_oferta_LFT_pct'), ('LFT nas vendas', 'share_emis_LFT_pct'), ('Aceite dos prefixados', 'taxa_aceite_PRE_pct')]:
    l, n = linhas(rot, y, 0); L += l
L += [r'Observações & ' + ' & '.join(str(x) for x in n) + r' \\', r'\midrule',
      r'\multicolumn{5}{l}{\textit{B. Estoque, 24 meses (p.p.)}} \\']
for rot, y in [('LFT (BCB)', 'share_estoque_bcb_LFT_pct'), ('Prefixados (Tesouro)', 'share_estoque_PRE_pct'), ('NTN-B (Tesouro)', 'share_estoque_INF_pct')]:
    l, n = linhas(rot, y, 24); L += l
L += [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}\footnotesize',
      r'\item Nota: coeficientes $\beta_h$ da equação~(\ref{eq:lp}) com a variação mensal do prêmio de risco de inflação de cinco anos '
      r'(inflação implícita menos a expectativa do Focus para o mesmo horizonte) ou do CDS como choque, escalados para +50 p.b. '
      r'Nas colunas (3) e (4), os dois choques entram na mesma regressão. A inflação implícita vem das curvas da ANBIMA, '
      r'divulgadas pela SUSEP, ou de curvas de Nelson-Siegel ajustadas aos negócios no Selic. No painel B, as participações '
      r'de prefixados (LTN e NTN-F) e de NTN-B vêm da série do Tesouro, disponível desde setembro de 2017, e as estimativas '
      r'usam cerca de 100 meses em todas as colunas. Erros-padrão de Newey-West entre parênteses. *** $p<0{,}01$; ** $p<0{,}05$; * $p<0{,}1$.',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}']
open(f'{dt}/tabela_premio_inflacao_pt.tex', 'w').write('\n'.join(L) + '\n')

P = pd.read_csv('premio_inflacao_mensal.csv'); P['mes'] = pd.PeriodIndex(P.mes, freq='M').to_timestamp(); P = P.set_index('mes').loc[:'2026-11']
fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
ax[0].plot(P.index, P.pri_5a_selic, color='#8fb3d9', lw=1.6, label='Negócios no Selic')
ax[0].plot(P.index, P.pri_5a, color='#1f4e79', lw=2, label='ANBIMA')
ax[0].axhline(0, color='#999', lw=0.8); ax[0].legend(frameon=False, fontsize=8, loc='upper left')
ax[0].set_title('Prêmio de risco de inflação, 5 anos (p.p.)', loc='left', fontsize=10)
ax[1].plot(P.index, P.cds5a_fim, color='#555555', lw=2); ax[1].set_title('CDS soberano de 5 anos (p.b.)', loc='left', fontsize=10)
ax[2].plot(P.index, P.share_estoque_bcb_LFT_pct, color='#b5522b', lw=2)
ax[2].set_title('Participação da LFT na dívida mobiliária (%)', loc='left', fontsize=10)
for a in ax:
    a.spines[['top', 'right']].set_visible(False); a.grid(axis='y', color='#e5e5e5', lw=0.8); a.tick_params(labelsize=9)
    a.axvspan(pd.Timestamp('2021-01-01'), P.index.max(), color='#f2f2f2', zorder=0)
fig.tight_layout(); fig.savefig(f'{df}/premio_inflacao_cds_lft.png', dpi=170)
print('ok')

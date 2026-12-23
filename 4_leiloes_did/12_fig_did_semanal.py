"""Figura do artigo longo (aceite dos prefixados em relação à LFT: especificações alternativas e falsificação),
em português (a versão em inglês, Figura 2 do artigo, é gerada por paper/figures_en.py). Lê did_semanal_resultados.csv (linhas R0). Saída: did_coeficientes.png"""
import pandas as pd, matplotlib, sys, os
matplotlib.use('Agg'); import matplotlib.pyplot as plt
PKG = '.'
OUT = '.'
LANG = 'pt'
R = pd.read_csv(f'{PKG}/did_semanal_resultados.csv')
def g(mod, var):
    r = R[(R.modelo == mod) & (R.variavel == var)].iloc[0]; return r.coef, r.ep
PT = {'Baseline':'Principal','Clustered by month':'Erros agrupados por mês','Clustered by week and bond':'Erros agrupados por semana e título','CDS window: 3 days':'Janela do CDS: 3 dias','CDS window: 10 days':'Janela do CDS: 10 dias','Weighted by amount offered':'Ponderado pela oferta','With offer control':'Com controle de oferta','Excluding 2020':'Sem 2020','Since 2013':'Desde 2013','Fixed-rate, maturity ≤ 2 years':'Prefixados até 2 anos','Fixed-rate, maturity > 2 years':'Prefixados acima de 2 anos','Falsification: CDS change on auction day':'Falsificação: CDS no dia do leilão','Falsification: CDS change, 5 days after':'Falsificação: CDS nos 5 dias seguintes'}
rows = [('Baseline', g('R0 principal', 'b_x_PRE'), 'm'),
        ('Clustered by month', g('R0 cluster mês', 'b_x_PRE'), 'm'),
        ('Clustered by week and bond', g('R0 cluster semana e título', 'b_x_PRE'), 'm'),
        ('CDS window: 3 days', g('R0 janela w3', 'w3_x_PRE'), 'm'),
        ('CDS window: 10 days', g('R0 janela w10', 'w10_x_PRE'), 'm'),
        ('Weighted by amount offered', g('R0 ponderado pela oferta', 'b_x_PRE'), 'm'),
        ('With offer control', g('R0 com controle de oferta', 'b_x_PRE'), 'm'),
        ('Excluding 2020', g('R0 sem 2020', 'b_x_PRE'), 'm'),
        ('Since 2013', g('R0 desde 2013', 'b_x_PRE'), 'm'),
        ('Fixed-rate, maturity ≤ 2 years', g('R0 prazo', 'bc_x_PRE'), 'm'),
        ('Fixed-rate, maturity > 2 years', g('R0 prazo', 'bl_x_PRE'), 'm'),
        ('Falsification: CDS change on auction day', g('R0 falsificação: dia do leilão', 'm_x_PRE'), 'f'),
        ('Falsification: CDS change, 5 days after', g('R0 falsificação: 5 dias após o último leilão da semana', 'f_x_PRE'), 'f')]
if LANG == 'pt': rows = [(PT[l], v, t) for l, v, t in rows]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
fig, ax = plt.subplots(figsize=(7.0, 4.6))
for k, (lab, (b, se), t) in enumerate(rows):
    y = len(rows) - 1 - k; c = '#1f5fa8' if t == 'm' else '#8a8a8a'
    ax.plot([b - 1.96 * se, b + 1.96 * se], [y, y], color=c, lw=1.8)
    ax.plot(b, y, 'o', color=c, ms=5.5)
    ax.annotate((f'{b:.2f} ({se:.2f})').replace('.', ',').replace('-', '−') if LANG == 'pt' else f'{b:.2f} ({se:.2f})', xy=(1.02, y), xycoords=('axes fraction', 'data'), va='center', fontsize=8, color='#333333', annotation_clip=False)
ax.axvline(0, color='#666666', lw=0.8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
ax.set_xlim(-5.2, 2.8); ax.set_xlabel('Aceite dos prefixados relativo à LFT, p.p. por +10 p.b. de CDS' if LANG == 'pt' else 'Fixed-rate acceptance relative to LFT, pp per +10 bp of CDS')
ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='x', color='#eeeeee', lw=0.6)
fig.tight_layout(rect=[0, 0, 0.88, 1])
os.makedirs(OUT, exist_ok=True)
suf = '_pt' if LANG == 'pt' else ''
fig.savefig('did_coeficientes.png', dpi=300)
print('ok')

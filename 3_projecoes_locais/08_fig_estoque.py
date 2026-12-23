"""Figuras com a composição do estoque (BCB, 2000–2026):
 (a) motivação: participação de LFT, LTN e NTN no estoque e dívida mobiliária/PIB;
 (b) projeções locais da participação no estoque (choques de EMBI e de CDS)."""
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#bbbbbb','xtick.color':'#666666','ytick.color':'#666666'})
F=pd.read_csv('../2_brasil_base/base_mensal_brasil_completa.csv',parse_dates=['mes']).set_index('mes')
D=pd.read_csv('../2_brasil_base/dbgg_componentes_bcb.csv',parse_dates=['data']).set_index('data').mobiliaria_mercado_pct_pib
D=D[D.index.month==12]
C={'LFT':'#257de0','LTN':'#f47230','NTN':'#8a8a8a'}
fig,(a1,a2)=plt.subplots(2,1,figsize=(10,6.2),sharex=True,gridspec_kw={'height_ratios':[2.2,1]})
for k,lab in [('LFT','LFT (Selic)'),('LTN','LTN (prefixada)'),('NTN','NTN (NTN-F, NTN-B e outras)')]:
    s=F[f'share_estoque_bcb_{k}_pct'].dropna(); a1.plot(s.index,s,color=C[k],lw=2,label=lab)
    a1.annotate(lab,(s.index[-1],s.iloc[-1]),xytext=(4,0),textcoords='offset points',color='#333333',fontsize=8,va='center')
for x0,x1,t in [('2002-05','2003-04','eleição de 2002'),('2015-01','2016-06','crise fiscal 2015–16'),('2024-04','2025-01','revisão das metas fiscais')]:
    for a in (a1,a2): a.axvspan(pd.Timestamp(x0),pd.Timestamp(x1),color='#000000',alpha=0.06,lw=0)
    a1.text(pd.Timestamp(x0),82,t,fontsize=7.5,color='#555555')
a1.set_ylim(0,88); a1.set_ylabel('% do estoque'); a1.legend(frameon=False,loc='upper right',ncol=3,fontsize=8,bbox_to_anchor=(1,0.93))
a2.plot(D.index,D,color='#333333',lw=2,marker='o',ms=3); a2.set_ylabel('% do PIB'); a2.set_title('Dívida mobiliária em mercado (dezembro)',fontsize=9,loc='left')
for a in (a1,a2): a.grid(axis='y',color='#eeeeee',lw=0.6); a.spines[['top','right']].set_visible(False)
a1.set_title('Composição da dívida mobiliária federal por título (média mensal do estoque)',fontsize=9,loc='left')
a2.set_xlim(pd.Timestamp('2000-01'),pd.Timestamp('2028-06'))
fig.text(0.01,0.005,'Fonte: BCB, Notas Econômico-financeiras (BM12_LTNFBC12, BM12_LFTFBC12, BM12_NTNFBC12) e Tabelas de estatísticas fiscais.',fontsize=7.5,color='#666666')
fig.tight_layout(rect=[0,0.03,1,1]); fig.savefig('estoque_composicao_2000_2026.png',dpi=170)

R=pd.read_csv('lp_estoque_resultados.csv')
S={'B1 EMBI, 2001–2024':('EMBI, 2001–2024','#257de0','o'),
   'B2 EMBI, 2004–2024 (sem 2002–2003)':('EMBI, 2004–2024 (sem 2002–03)','#7c3aed','^'),
   'A1 CDS idiossincrático, 2009–2026':('CDS idiossincrático, 2009–2026','#f47230','s')}
fig,axs=plt.subplots(1,2,figsize=(10,3.9),sharey=True)
for ax,o in zip(axs,['LFT no estoque (p.p.)','LTN no estoque (p.p.)']):
    for sp,(lab,c,mk) in S.items():
        t=R[(R.desfecho==o)&(R.especificacao==sp)].sort_values('h')
        ax.fill_between(t.h,t.b-1.645*t.se,t.b+1.645*t.se,color=c,alpha=0.10,linewidth=0)
        ax.plot(t.h,t.b,color=c,lw=2,marker=mk,ms=3,markevery=3,label=lab)
    ax.axhline(0,color='#999999',lw=0.8); ax.set_title(o,fontsize=9.5,loc='left'); ax.set_xlabel('meses após o choque')
    ax.grid(axis='y',color='#eeeeee',lw=0.6); ax.spines[['top','right']].set_visible(False)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper left',ncol=3,frameon=False,bbox_to_anchor=(0.01,0.94),fontsize=8)
fig.suptitle('Resposta da composição do estoque a +50 p.b. de risco soberano',x=0.01,ha='left',fontsize=11)
fig.text(0.01,0.005,'Faixas: 90% (Newey-West). Controles: Selic, expectativa de inflação e câmbio, contemporâneos e defasados.',fontsize=7.5,color='#666666')
fig.tight_layout(rect=[0,0.03,1,0.89]); fig.savefig('irf_estoque.png',dpi=170)
print('ok')

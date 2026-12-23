"""Figura 3 do artigo: projeções locais com choque de CDS decomposto (idiossincrático x comum)."""
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=pd.read_csv('lp_resultados_choque_depurado.csv')
S={'choque idiossincrático (2009–2026)':('Risco brasileiro (idiossincrático)','#257de0','o'),
   'componente global (comparação)':('Risco comum aos emergentes','#f47230','s')}
order=['LFT nas vendas (p.p.)','LFT na oferta do Tesouro (p.p.)','Aceite dos prefixados (p.p.)',
       'Prazo médio das emissões prefixadas (anos)','Selic na dívida bruta (p.p.)','Aceite da LFT (p.p.)']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.edgecolor':'#bbbbbb','xtick.color':'#666666','ytick.color':'#666666'})
fig,axs=plt.subplots(2,3,figsize=(11,6.5),sharex=True)
for ax,o in zip(axs.ravel(),order):
    for sp,(lab,c,mk) in S.items():
        t=R[(R.desfecho==o)&(R.especificacao==sp)].sort_values('h')
        ax.fill_between(t.h,t.b-1.645*t.se,t.b+1.645*t.se,color=c,alpha=0.12,linewidth=0)
        ax.plot(t.h,t.b,color=c,lw=2,marker=mk,ms=3.5,label=lab)
    ax.axhline(0,color='#999999',lw=0.8); ax.set_title(o,fontsize=9.5,loc='left')
    ax.grid(axis='y',color='#eeeeee',lw=0.6); ax.spines[['top','right']].set_visible(False)
for ax in axs[1]: ax.set_xlabel('meses após o choque')
h,l=axs[0,0].get_legend_handles_labels(); fig.legend(h,l,loc='upper left',ncol=2,frameon=False,bbox_to_anchor=(0.01,0.95))
fig.suptitle('Resposta a +50 p.b. no CDS do Brasil, separando risco brasileiro e risco comum aos emergentes (2009–2026)',x=0.01,ha='left',fontsize=11)
fig.text(0.01,0.005,'Choque idiossincrático: resíduo de ΔCDS Brasil sobre ΔCDS México, África do Sul, Indonésia e Turquia. Faixas: 90% (Newey-West).',fontsize=7.5,color='#666666')
fig.tight_layout(rect=[0,0.03,1,0.9]); fig.savefig('irf_cds_depurado.png',dpi=170)

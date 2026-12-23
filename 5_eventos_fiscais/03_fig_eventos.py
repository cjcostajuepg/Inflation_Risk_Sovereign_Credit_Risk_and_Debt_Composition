import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O=pd.read_csv('semanal_eventos.csv'); O=O[O.eventos=='fiscal']
P=[('sh_of_fin_LFT','LFT na oferta (p.p.)'),('sh_ven_fin_LFT','LFT nas vendas (p.p.)'),('aceite_gap','Aceite prefixados − LFT (p.p.)')]
fig,axs=plt.subplots(1,3,figsize=(10,3.3),sharex=True)
for ax,(y,t) in zip(axs,P):
    g=O[O.y==y].copy(); g=pd.concat([g,pd.DataFrame({'k':[-1],'coef':[0],'ep':[0]})]).sort_values('k')
    ax.fill_between(g.k,g.coef-1.96*g.ep,g.coef+1.96*g.ep,color='#257de0',alpha=.15,lw=0)
    ax.plot(g.k,g.coef,color='#257de0',lw=2,marker='o',ms=4)
    ax.axhline(0,color='#999',lw=1); ax.axvline(-0.5,color='#ccc',lw=1,ls='--')
    ax.set_title(t,fontsize=9,loc='left'); ax.set_xticks(range(-3,7))
    for s in ['top','right']: ax.spines[s].set_visible(False)
    ax.grid(axis='y',color='#eee'); ax.tick_params(labelsize=8)
axs[1].set_xlabel('semanas em relação ao evento fiscal (semana −1 = referência)',fontsize=8)
fig.suptitle('Leilões do Tesouro em torno de 16 eventos de política fiscal, 2009–2026',fontsize=10,x=0.01,ha='left')
fig.text(0.01,0.005,'Efeito de um evento de piora (melhora com sinal trocado). EF de ano; IC de 95% com erros de Newey-West (4 defasagens).',fontsize=7,color='#666')
plt.tight_layout(rect=(0,0.04,1,0.95)); plt.savefig('eventos_semanal.png',dpi=200)

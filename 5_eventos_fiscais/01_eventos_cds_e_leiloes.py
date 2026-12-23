"""Estudo de eventos fiscais: resposta do CDS (idiossincrático/comum) e dos leilões do Tesouro."""
import pandas as pd, numpy as np, warnings, statsmodels.api as sm
from linearmodels.iv.absorbing import AbsorbingLS
warnings.filterwarnings('ignore')
E=pd.read_csv('calendario_eventos_fiscais.csv',parse_dates=['data'])
C=pd.read_csv('../4_leiloes_did/cds_br_decomposicao_diaria.csv',parse_dates=['data']).set_index('data')
bd=C.index; cs=C.cumsum()
def lvl(i,col): return cs[col].iloc[i]
E['i0']=[bd.searchsorted(d) for d in E.data]   # first business day >= event
# 1) event-window CDS changes: [-1,+1] = level(t+1)-level(t-1)
for col in ['br','global','idio']:
    E[f'd_{col}']=[lvl(i+1,col)-lvl(i-1,col) for i in E.i0]
# placebo: random non-event days distribution of 2-day idio change
d2=(cs.shift(-1)-cs.shift(1)).dropna()
print('DP da variação de 2 dias (todos os dias): ',d2.std().round(2).to_dict())
print(E[['data','sinal','tipo','d_br','d_global','d_idio']].round(1).to_string())
R=[]
for nm,s in [('Todos',E),('Fiscais',E[E.tipo=='fiscal']),('Ratings',E[E.tipo=='rating'])]:
    for sg in [1,-1]:
        x=s[s.sinal==sg]
        for col in ['br','global','idio']:
            m,se=x[f'd_{col}'].mean(), x[f'd_{col}'].std(ddof=1)/np.sqrt(len(x))
            R.append(dict(grupo=nm,sinal='piora' if sg==1 else 'melhora',n=len(x),comp=col,media=m,ep=se,t=m/se))
    # signed regression: idio change on sign, vs global
R=pd.DataFrame(R); print(R.round(2).to_string()); R.to_csv('cds_janela_eventos.csv',index=False)
# 2) cumulative path [-10,+15] for plotting (signed: negative events as is, positive multiplied by -1 => 'deterioration direction')
P=[]
for _,e in E.iterrows():
    for k in range(-10,16):
        j=e.i0+k
        if 0<=j<len(bd) and e.i0-1>=0:
            P.append(dict(data=e.data,sinal=e.sinal,tipo=e.tipo,k=k,**{c:lvl(j,c)-lvl(e.i0-1,c) for c in ['br','global','idio']}))
P=pd.DataFrame(P); P.to_csv('trajetoria_eventos.csv',index=False)
# 3) auctions: fiscal shock measured by event-window idiosyncratic CDS change
L=pd.read_csv('../4_leiloes_did/leiloes_painel_did_depurado.csv',parse_dates=['data'])
L['ia']=[bd.searchsorted(d) for d in L.data]
def assign(lo,hi):
    """for each auction, sum over events with event day e in [a-hi, a-lo] business days"""
    neg=np.zeros(len(L)); pos=np.zeros(len(L)); sh=np.zeros(len(L))
    for _,e in E.iterrows():
        k=L.ia.values-e.i0
        w=(k>=lo)&(k<=hi)
        if e.sinal==1: neg+=w
        else: pos+=w
        sh+=w*e.d_idio
    return (neg>0).astype(float),(pos>0).astype(float),sh
for lo,hi,tag in [(2,10,'w2_10'),(2,5,'w2_5'),(6,15,'w6_15'),(-5,-1,'pre')]:
    L[f'neg_{tag}'],L[f'pos_{tag}'],L[f'sh_{tag}']=assign(lo,hi)
print('Leilões após piora (2-10 du):',int(L.neg_w2_10.sum()),'| após melhora:',int(L.pos_w2_10.sum()))
def X(df,v,tag):
    out=[]
    for c in ['PRE','INF']:
        df[f'{tag}_x_{c}']=df[v]*(df.classe==c); out.append(f'{tag}_x_{c}')
    return out
def est(y,df,xs,label):
    a=pd.DataFrame({k:pd.Categorical(df[k]) for k in ['semana','classe_ano','prazo_b']},index=df.index)
    m=AbsorbingLS(df[y],df[xs],absorb=a).fit(cov_type='clustered',clusters=pd.Categorical(df.semana).codes)
    return [dict(modelo=label,desfecho=y,variavel=x,coef=m.params[x],ep=m.std_errors[x],p=m.pvalues[x],N=int(m.nobs)) for x in xs],m
Res=[]
# a) dummies after deterioration/improvement events
xs=X(L,'neg_w2_10','piora')+X(L,'pos_w2_10','melhora')
r,_=est('aceite',L,xs+['log_oferta'],'1. Dummies: 2-10 dias úteis após o evento'); Res+=r
r,_=est('log_oferta',L,xs,'2. Oferta (log): 2-10 dias após'); Res+=r
xs=X(L,'neg_w2_5','piora')+X(L,'pos_w2_5','melhora')
r,_=est('aceite',L,xs+['log_oferta'],'3. Dummies: 2-5 dias após'); Res+=r
xs=X(L,'neg_w6_15','piora')+X(L,'pos_w6_15','melhora')
r,_=est('aceite',L,xs+['log_oferta'],'4. Dummies: 6-15 dias após'); Res+=r
xs=X(L,'neg_pre','piora')+X(L,'pos_pre','melhora')
r,_=est('aceite',L,xs+['log_oferta'],'5. Placebo: 1-5 dias ANTES do evento'); Res+=r
# b) continuous: event-window idio CDS change (p.b./10)
L['shf']=L.sh_w2_10/10
xs=X(L,'shf','fiscal')
r,_=est('aceite',L,xs+['log_oferta'],'6. Choque fiscal: Δ CDS idio na janela do evento (2-10 dias após)'); Res+=r
# c) only fiscal-policy events (excluding ratings)
Ef=E.copy(); E=E[E.tipo=='fiscal']
a,b,c=assign(2,10); L['neg_f'],L['pos_f']=a,b; E=Ef
xs=X(L,'neg_f','piora')+X(L,'pos_f','melhora')
r,_=est('aceite',L,xs+['log_oferta'],'7. Só eventos de política fiscal (sem ratings), 2-10 dias'); Res+=r
Res=pd.DataFrame(Res); Res.to_csv('leiloes_eventos_resultados.csv',index=False)
pd.set_option('display.width',220); print(Res[Res.variavel!='log_oferta'].round(3).to_string())
L.to_csv('leiloes_com_eventos.csv',index=False)

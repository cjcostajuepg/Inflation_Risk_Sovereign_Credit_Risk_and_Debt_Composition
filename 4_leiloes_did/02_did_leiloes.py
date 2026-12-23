"""Diferença em diferenças no nível do leilão: o risco soberano afeta mais a demanda por prefixados do que por LFT?
Unidade: leilão de venda (1ª volta) de LFT, prefixados (LTN, NTN-F) e NTN-B, 2009–2026.
Choque: variação do CDS 5a nos 5 dias úteis anteriores ao leilão (t-6 a t-1), em p.b./10."""
import pandas as pd, numpy as np, warnings
from linearmodels.iv.absorbing import AbsorbingLS
warnings.filterwarnings('ignore')
L=pd.read_pickle('../2_brasil_base/leiloes_raw.pkl')
L=L.rename(columns={'Data do leilão':'data','Título':'titulo','Tipo de leilão':'tipo','Volta':'volta','Data de vencimento':'venc','Oferta':'oferta_q','Venda':'aceito_q','Financeiro (R$)':'fin','Taxa de corte':'taxa_corte'})
for c in ['oferta_q','aceito_q','fin','taxa_corte']: L[c]=pd.to_numeric(L[c],errors='coerce')
L['data']=pd.to_datetime(L.data); L['venc']=pd.to_datetime(L.venc,errors='coerce')
L=L[L.tipo.isin(['Venda','Extra Venda'])&L.volta.astype(str).str.startswith('1')&(L.oferta_q>0)]
L['classe']=L.titulo.map({'LFT':'LFT','LTN':'PRE','NTN-F':'PRE','NTN-B':'INF'}); L=L.dropna(subset=['classe'])
L['aceite']=100*np.minimum(L.aceito_q/L.oferta_q,1); L['parcial']=100*(L.aceito_q<L.oferta_q); L['sem_venda']=100*(L.aceito_q==0)
L['prazo']=(L.venc-L.data).dt.days/365.25
L['prazo_b']=pd.cut(L.prazo,[0,1,2,3,5,10,50],labels=False)
L['log_oferta']=np.log(L.oferta_q)
C=pd.read_csv('cds_br_diario.csv',parse_dates=['data']).set_index('data').cds
bd=C.index
def dcds(dt,a,b):
    i=bd.searchsorted(dt)          # index of auction day (or next)
    if i-a<0 or i-b<0: return np.nan
    return C.iloc[i-b]-C.iloc[i-a]
L['d_cds_pre']=[dcds(d,6,1) for d in L.data]     # t-6 -> t-1 (antes do leilão)
L['d_cds_mesmo']=[dcds(d,1,0) for d in L.data]   # t-1 -> t (dia do leilão)
L=L[(L.data>='2009-01-01')].dropna(subset=['d_cds_pre'])
L['semana']=L.data.dt.to_period('W').astype(str); L['ano']=L.data.dt.year
L['classe_ano']=L.classe+'_'+L.ano.astype(str)
L['s']=L.d_cds_pre/10
for c in ['PRE','INF']: L[f's_x_{c}']=L.s*(L.classe==c)
print('Leilões:',len(L),'| semanas:',L.semana.nunique(),'| por classe:',L.classe.value_counts().to_dict())
print('Aceite médio por classe:',L.groupby('classe').aceite.mean().round(1).to_dict(),'| DP do choque (p.b.):',round(L.d_cds_pre.std(),1))
def est(y,df,xs,absorb,label):
    a=pd.DataFrame({k:pd.Categorical(df[k]) for k in absorb},index=df.index)
    m=AbsorbingLS(df[y],df[xs],absorb=a).fit(cov_type='clustered',clusters=pd.Categorical(df.semana).codes)
    return [dict(modelo=label,desfecho=y,variavel=x,coef=m.params[x],ep=m.std_errors[x],p=m.pvalues[x],N=int(m.nobs)) for x in xs]
res=[]
X=['s_x_PRE','s_x_INF','log_oferta']
for y in ['aceite','parcial','sem_venda']:
    res+=est(y,L,X,['semana','classe_ano','prazo_b'],'A. Principal: EF semana + classe×ano + faixa de prazo')
res+=est('aceite',L.assign(s_x_PRE=L.d_cds_mesmo/10*(L.classe=='PRE'),s_x_INF=L.d_cds_mesmo/10*(L.classe=='INF')),X,['semana','classe_ano','prazo_b'],'B. Choque no próprio dia do leilão')
res+=est('aceite',L[~L.ano.isin([2020])],X,['semana','classe_ano','prazo_b'],'C. Sem 2020')
res+=est('aceite',L[L.ano>=2013],X,['semana','classe_ano','prazo_b'],'D. Desde 2013')
# heterogeneity by maturity of fixed-rate bonds
L['s_x_PRE_curto']=L.s*((L.classe=='PRE')&(L.prazo<=2)); L['s_x_PRE_longo']=L.s*((L.classe=='PRE')&(L.prazo>2))
res+=est('aceite',L,['s_x_PRE_curto','s_x_PRE_longo','s_x_INF','log_oferta'],['semana','classe_ano','prazo_b'],'E. Prefixados curtos (≤2a) x longos')
# supply side: does the Treasury cut fixed-rate offers relative to LFT?
res+=est('log_oferta',L,['s_x_PRE','s_x_INF'],['semana','classe_ano','prazo_b'],'F. Oferta do Tesouro (log quantidade ofertada)')
R=pd.DataFrame(res); R.to_csv('did_resultados.csv',index=False)
pd.set_option('display.width',220); print(R[R.variavel!='log_oferta'].round(3).to_string())
L.to_csv('leiloes_painel_did.csv',index=False)
# ---- robustness: without offer control (bad-control check) and placebo with future CDS change
res2=[]
res2+=est('aceite',L,['s_x_PRE','s_x_INF'],['semana','classe_ano','prazo_b'],'G. Sem controle de oferta')
L['d_cds_fut']=[ (lambda i: C.iloc[min(i+5,len(C)-1)]-C.iloc[i] if i<len(C) else np.nan)(bd.searchsorted(d)) for d in L.data]
Lp=L.assign(s_x_PRE=L.d_cds_fut/10*(L.classe=='PRE'),s_x_INF=L.d_cds_fut/10*(L.classe=='INF'))
res2+=est('aceite',Lp,['s_x_PRE','s_x_INF','log_oferta'],['semana','classe_ano','prazo_b'],'H. Placebo: variação do CDS nos 5 dias SEGUINTES')
R2=pd.DataFrame(res2); print(R2[R2.variavel!='log_oferta'].round(3).to_string())
pd.concat([R,R2]).to_csv('did_resultados.csv',index=False)

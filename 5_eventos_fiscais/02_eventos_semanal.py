"""Estudo de eventos em frequência semanal: composição da oferta e das vendas do Tesouro em torno de eventos fiscais."""
import pandas as pd, numpy as np, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore')
L=pd.read_csv('leiloes_com_eventos.csv',parse_dates=['data'])
L['pu']=L.fin/L.aceito_q.replace(0,np.nan)
L['pu']=L.pu.fillna(L.groupby(['titulo','venc']).pu.transform('median'))
L['of_fin']=L.oferta_q*L.pu; L['ven_fin']=L.fin
L['wk']=L.data.dt.to_period('W-FRI')
W=L.pivot_table(index='wk',columns='classe',values=['of_fin','ven_fin','aceite'],aggfunc={'of_fin':'sum','ven_fin':'sum','aceite':'mean'})
W.columns=[f'{a}_{b}' for a,b in W.columns]
allw=pd.period_range(W.index.min(),W.index.max(),freq='W-FRI'); W=W.reindex(allw)
for v in ['of_fin','ven_fin']:
    tot=W[[f'{v}_{c}' for c in ['LFT','PRE','INF']]].sum(axis=1,min_count=1)
    W[f'sh_{v}_LFT']=100*W[f'{v}_LFT']/tot; W[f'sh_{v}_PRE']=100*W[f'{v}_PRE']/tot
W['aceite_gap']=W.aceite_PRE-W.aceite_LFT
E=pd.read_csv('calendario_eventos_fiscais.csv',parse_dates=['data'])
E['wk']=E.data.dt.to_period('W-FRI')
# events announced after close on Friday shift to next week
E.loc[(E.data.dt.dayofweek==4)&E.horario.fillna('').str.contains('noite|após'),'wk']+=1
W['t']=np.arange(len(W))
def es(y,ev,K=(-3,6)):
    D=pd.DataFrame(index=W.index)
    for k in range(K[0],K[1]+1):
        if k==-1: continue
        D[f'k{k}']=0.0
        for _,e in ev.iterrows():
            tgt=e.wk+k
            if tgt in D.index: D.loc[tgt,f'k{k}']+=e.sinal   # +1 piora, -1 melhora => coef = efeito de piora
    df=pd.concat([W[y],D],axis=1).dropna()
    # year FE to absorb slow-moving strategy
    yr=pd.get_dummies(pd.Series(df.index.year,index=df.index),prefix='a',drop_first=True).astype(float)
    Xm=sm.add_constant(pd.concat([D.loc[df.index],yr],axis=1))
    m=sm.OLS(df[y],Xm).fit(cov_type='HAC',cov_kwds={'maxlags':4})
    ks=[c for c in D.columns]
    return pd.DataFrame({'k':[int(c[1:]) for c in ks],'coef':m.params[ks].values,'ep':m.bse[ks].values,'p':m.pvalues[ks].values}),m.nobs
out=[]
for evset,nm in [(E[E.tipo=='fiscal'],'fiscal'),(E,'todos')]:
    for y in ['sh_of_fin_LFT','sh_ven_fin_LFT','sh_of_fin_PRE','aceite_gap']:
        r,n=es(y,evset); r['y']=y; r['eventos']=nm; r['N']=n; out.append(r)
O=pd.concat(out); O.to_csv('semanal_eventos.csv',index=False)
for (ev,y),g in O.groupby(['eventos','y'],sort=False):
    print(ev,y,' '.join(f"{k}:{c:+.1f}{'*' if p<.1 else ''}" for k,c,p in zip(g.k,g.coef,g.p)))
# cumulative k=0..4 test

# ---- robustness: only deterioration events; excluding 2015-16; joint tests
def es2(y,ev,K=(-3,6)):
    D=pd.DataFrame(index=W.index)
    for k in range(K[0],K[1]+1):
        if k==-1: continue
        D[f'k{k}']=0.0
        for _,e in ev.iterrows():
            tgt=e.wk+k
            if tgt in D.index: D.loc[tgt,f'k{k}']+=e.sinal
    df=pd.concat([W[y],D],axis=1).dropna()
    yr=pd.get_dummies(pd.Series(df.index.year,index=df.index),prefix='a',drop_first=True).astype(float)
    m=sm.OLS(df[y],sm.add_constant(pd.concat([D.loc[df.index],yr],axis=1))).fit(cov_type='HAC',cov_kwds={'maxlags':4})
    pre=m.f_test('k-3 = 0, k-2 = 0').pvalue
    avg=m.t_test('(k0 + k1)/2 = 0'); 
    return float(np.ravel(avg.effect)[0]),float(np.ravel(avg.sd)[0]),float(np.ravel(avg.pvalue)[0]),float(pre),int(m.nobs)
Ef=E[E.tipo=='fiscal']
rows=[]
for nm,ev in [('Fiscais (piora e melhora)',Ef),('Fiscais: só piora',Ef[Ef.sinal==1]),('Fiscais: só melhora',Ef[Ef.sinal==-1]),
              ('Fiscais sem 2015-16',Ef[~Ef.data.dt.year.isin([2015,2016])]),('Ratings',E[E.tipo=='rating']),('Todos',E)]:
    for y in ['sh_of_fin_LFT','sh_ven_fin_LFT','aceite_gap']:
        a,s,p,pre,n=es2(y,ev); rows.append(dict(eventos=nm,n_ev=len(ev),y=y,media_k0_k1=a,ep=s,p=p,p_pretend=pre,N=n))
T=pd.DataFrame(rows); T.to_csv('semanal_robustez.csv',index=False); print(T.round(3).to_string())

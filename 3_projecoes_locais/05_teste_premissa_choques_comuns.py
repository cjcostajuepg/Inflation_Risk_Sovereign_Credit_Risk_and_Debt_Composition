"""Teste da premissa da Proposição 3: choques comuns elevam a incerteza sobre a taxa real/Selic mais
que choques idiossincráticos. Incerteza medida pela volatilidade realizada nos 6 meses seguintes das
variações mensais (i) da meta Selic e (ii) do juro real ex ante (Selic menos IPCA esperado 12m)."""
import pandas as pd, numpy as np, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore')
U='../dados_brutos/'
def cds(f):
    c=pd.read_csv(U+f); c.index=pd.to_datetime(c.Date,format='%m/%d/%Y'); return c.Price.astype(float).sort_index()
def cds_d(f):   # CDS diário -> último valor do mês
    c=pd.read_csv(U+f,encoding='utf-8-sig'); c.index=pd.to_datetime(c.Date,format='%m/%d/%Y')
    return pd.to_numeric(c.Price.astype(str).str.replace(',',''),errors='coerce').sort_index().resample('MS').last()
F=pd.read_csv('../2_brasil_base/base_mensal_brasil_completa.csv',parse_dates=['mes']).set_index('mes'); F=F[F.mes_incompleto==0]
F['cds_mx']=cds('MXGV5YUSAC_Overview.csv'); F['cds_za']=cds('ZAGV5YUSAC_Overview.csv')
for _n in ['ID','TR']: F[f'cds_{_n.lower()}']=cds_d(f'{_n}GV5YUSAC_Overview.csv').reindex(F.index)
s=F[['d_cds']].join(F[['cds_mx','cds_za','cds_id','cds_tr']].diff().add_prefix('d_')).dropna()
r=sm.OLS(s.d_cds,sm.add_constant(s[['d_cds_mx','d_cds_za','d_cds_id','d_cds_tr']])).fit()
F['idio']=r.resid; F['glob']=r.fittedvalues
F['d_selic']=F.selic_meta_fim.diff(); F['d_real']=F.juro_real_exante.diff()
H=6; out=[]
for v,nm in [('d_selic','Meta Selic'),('d_real','Juro real ex ante')]:
    F['vol_fut']=pd.concat([F[v].shift(-h) for h in range(1,H+1)],axis=1).std(axis=1)
    F['vol_pas']=pd.concat([F[v].shift(h) for h in range(0,H)],axis=1).std(axis=1)
    d=F.loc['2009-01':,['vol_fut','vol_pas','idio','glob']].dropna()
    for x in ['idio','glob']: d['abs_'+x]=d[x].abs()/10          # por 10 p.b. de choque, em valor absoluto
    m=sm.OLS(d.vol_fut,sm.add_constant(d[['abs_glob','abs_idio','vol_pas']])).fit(cov_type='HAC',cov_kwds={'maxlags':H})
    t=m.t_test('abs_glob - abs_idio = 0')
    for x in ['abs_glob','abs_idio']:
        out.append(dict(medida=nm,variavel=x,coef=m.params[x],ep=m.bse[x],p=m.pvalues[x],p_igualdade=float(t.pvalue),media_vol=d.vol_fut.mean(),N=int(m.nobs)))
O=pd.DataFrame(out); O.to_csv('teste_premissa_choques_comuns.csv',index=False); print(O.round(4).to_string())

# Persistência alternativa: quanto de cada choque permanece no nível do CDS após h meses
# (projeção local do nível acumulado de cada componente sobre o próprio choque)
P=[]
G=F.loc['2009-01':,['idio','glob']].dropna().copy(); G['ci']=G.idio.cumsum(); G['cg']=G.glob.cumsum()
for h in [0,3,6,12]:
    for comp,sh,lv in [('idiossincrático','idio','ci'),('comum','glob','cg')]:
        y=G[lv].shift(-h)-G[lv].shift(1); d=pd.concat([y.rename('y'),G[sh]],axis=1).dropna()
        m=sm.OLS(d.y,sm.add_constant(d[sh])).fit(cov_type='HAC',cov_kwds={'maxlags':h+1})
        P.append(dict(componente=comp,h=h,fracao_remanescente=m.params[sh],ep=m.bse[sh]))
P=pd.DataFrame(P); P.to_csv('persistencia_componentes_cds.csv',index=False); print(P.round(2).to_string())

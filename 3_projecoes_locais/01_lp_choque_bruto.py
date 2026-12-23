"""Projeções locais (Jordà, 2005): resposta da composição das emissões a um choque de risco soberano.
Entrada: base_mensal_brasil_completa.csv. Choque: variação mensal do CDS 5 anos (normalizada para +50 p.b.)."""
import pandas as pd, numpy as np, statsmodels.api as sm, warnings, sys
warnings.filterwarnings('ignore')
F=pd.read_csv(sys.argv[1] if len(sys.argv)>1 else '../2_brasil_base/base_mensal_brasil_completa.csv',parse_dates=['mes']).set_index('mes')
F=F[F.mes_incompleto==0]
F['d_selic']=F.selic_meta_fim.diff(); F['d_expinf']=F.ipca_esperado_12m.diff(); F['dlog_fx']=100*np.log(F.cambio_fim).diff()
F['d_dbgg']=F.dbgg_pct_pib.diff()
OUT={'share_oferta_LFT_pct':'LFT na oferta do Tesouro (p.p.)','share_emis_LFT_pct':'LFT nas vendas (p.p.)',
     'taxa_aceite_PRE_pct':'Aceite dos prefixados (p.p.)','taxa_aceite_LFT_pct':'Aceite da LFT (p.p.)',
     'prazo_medio_emis_anos_PRE':'Prazo médio das emissões prefixadas (anos)','dbgg_share_selic_pct':'Selic na dívida bruta (p.p.)'}
H=12; SCALE=50
def lp(df,y,shock,controls,p=3,H=H):
    rows=[]
    for h in range(H+1):
        d=pd.DataFrame({'dy':df[y].shift(-h)-df[y].shift(1),'s':df[shock]})
        for k in range(1,p+1):
            d[f'y_l{k}']=df[y].shift(k); d[f's_l{k}']=df[shock].shift(k)
            for c in controls: d[f'{c}_l{k}']=df[c].shift(k)
        for c in controls: d[c]=df[c]   # contemporaneous macro controls (shock ordered last)
        d=d.dropna()
        if len(d)<40: rows.append(dict(h=h,b=np.nan,se=np.nan,n=len(d))); continue
        r=sm.OLS(d.dy,sm.add_constant(d.drop(columns='dy'))).fit(cov_type='HAC',cov_kwds={'maxlags':h+1})
        rows.append(dict(h=h,b=r.params['s']*SCALE,se=r.bse['s']*SCALE,p=r.pvalues['s'],n=int(r.nobs)))
    return pd.DataFrame(rows)
specs={
 'principal (CDS, 2008–2026)':dict(df=F.loc['2008-02':],shock='d_cds'),
 'sem pandemia (exclui 2020)':dict(df=F.loc['2008-02':].drop(F.loc['2020-01':'2020-12'].index),shock='d_cds'),
 'desde 2013 (CDS de melhor qualidade)':dict(df=F.loc['2013-01':],shock='d_cds'),
 'EMBI+, 2001–jul/2024':dict(df=F.loc['2001-08':'2024-07'],shock='d_embi'),
}
CTRL=['d_selic','d_expinf','dlog_fx']
res=[]
for sn,sp in specs.items():
    for y in OUT:
        df=sp['df']
        if y=='dbgg_share_selic_pct': df=df.loc['2011-02':]
        r=lp(df,y,sp['shock'],CTRL); r['desfecho']=OUT[y]; r['especificacao']=sn; res.append(r)
R=pd.concat(res); R.to_csv('lp_resultados.csv',index=False)
pd.set_option('display.width',200)
for sn in specs:
    t=R[R.especificacao==sn].pivot_table(index='desfecho',columns='h',values='b')[[0,1,3,6,9,12]].round(2)
    pv=R[R.especificacao==sn].pivot_table(index='desfecho',columns='h',values='p')[[0,1,3,6,9,12]]
    print('\n==',sn); print(t.astype(str)+pv.map(lambda p:'*' if p<0.1 else '').astype(str))
print('\nDP de d_cds (2008–2026):',round(F.loc['2008-02':,'d_cds'].std(),1))

"""Projeções locais com choque de risco idiossincrático do Brasil:
resíduo de ΔCDS_BR sobre ΔCDS do México, África do Sul, Indonésia e Turquia (mesmo mês). Robustez: choque defasado (timing)."""
import pandas as pd, numpy as np, statsmodels.api as sm, warnings, importlib.util
warnings.filterwarnings('ignore')
U='../dados_brutos/'
def cds(f):
    c=pd.read_csv(U+f); c.index=pd.to_datetime(c.Date,format='%m/%d/%Y'); return c.Price.astype(float).sort_index()
def cds_d(f):   # CDS diário -> último valor do mês
    c=pd.read_csv(U+f,encoding='utf-8-sig'); c.index=pd.to_datetime(c.Date,format='%m/%d/%Y')
    return pd.to_numeric(c.Price.astype(str).str.replace(',',''),errors='coerce').sort_index().resample('MS').last()
F=pd.read_csv('../2_brasil_base/base_mensal_brasil_completa.csv',parse_dates=['mes']).set_index('mes'); F=F[F.mes_incompleto==0]
F['cds_mx']=cds('MXGV5YUSAC_Overview.csv'); F['cds_za']=cds('ZAGV5YUSAC_Overview.csv')
F['d_cds_mx']=F.cds_mx.diff(); F['d_cds_za']=F.cds_za.diff()
for _n in ['ID','TR']: F[f'd_cds_{_n.lower()}']=cds_d(f'{_n}GV5YUSAC_Overview.csv').diff().reindex(F.index)
F['d_selic']=F.selic_meta_fim.diff(); F['d_expinf']=F.ipca_esperado_12m.diff(); F['dlog_fx']=100*np.log(F.cambio_fim).diff()
s=F[['d_cds','d_cds_mx','d_cds_za','d_cds_id','d_cds_tr']].dropna()
r=sm.OLS(s.d_cds,sm.add_constant(s[['d_cds_mx','d_cds_za','d_cds_id','d_cds_tr']])).fit()
print('Purga: R2 =',round(r.rsquared,2),'| coef MX, ZA =',r.params[1:].round(2).to_dict(),'| N =',int(r.nobs))
F['choque_idio']=r.resid; F['choque_idio_lag']=F.choque_idio.shift(1)
F['cds_global']=r.fittedvalues
print('DP choque bruto',round(s.d_cds.std(),1),'| DP idiossincrático',round(F.choque_idio.std(),1))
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

CTRL=['d_selic','d_expinf','dlog_fx']
specs={'choque idiossincrático (2009–2026)':('choque_idio',F.loc['2009-01':]),
       'choque idiossincrático defasado (timing)':('choque_idio_lag',F.loc['2009-01':]),
       'componente global (comparação)':('cds_global',F.loc['2009-01':])}
res=[]
for sn,(sh,df) in specs.items():
    for y in OUT:
        d=df.loc['2011-02':] if y=='dbgg_share_selic_pct' else df
        t=lp(d,y,sh,CTRL); t['desfecho']=OUT[y]; t['especificacao']=sn; res.append(t)
R=pd.concat(res); R.to_csv('lp_resultados_choque_depurado.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
for sn in specs:
    t=R[R.especificacao==sn]; b=t.pivot_table(index='desfecho',columns='h',values='b').round(1); p=t.pivot_table(index='desfecho',columns='h',values='p')
    print('\n==',sn,'N=',int(t[t.h==0].n.min())); print((b.astype(str)+p.map(lambda v:'*' if v<0.1 else '')).iloc[:,:9].to_string())

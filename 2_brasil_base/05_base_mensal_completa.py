import pandas as pd, numpy as np
U='../dados_brutos/'
def sgs(f):
    d=pd.read_csv(U+f,sep=';',encoding='latin-1',dtype=str); d=d[~d.iloc[:,0].str.startswith('Fonte',na=False)].dropna(subset=[d.columns[0]])
    for c in d.columns[1:]: d[c]=pd.to_numeric(d[c].str.strip().str.replace('.','',regex=False).str.replace(',','.',regex=False).replace('-',np.nan),errors='coerce')
    return d
def ipea(f):
    d=pd.read_csv(U+f,encoding='utf-8-sig'); d['d']=pd.to_datetime(d.Data,format='%d/%m/%Y'); return d.set_index('d').iloc[:,-1].sort_index().dropna()
M=pd.read_csv('base_mensal_brasil_dpf.csv',parse_dates=['mes']).set_index('mes')
idx=M.index
# Selic meta (daily)
s=sgs('STP-20261202110016147.csv'); s['d']=pd.to_datetime(s.Data,format='%d/%m/%Y'); s=s.set_index('d').iloc[:,1]
X=pd.DataFrame(index=idx)
X['selic_meta_fim']=s.resample('MS').last(); X['selic_meta_media']=s.resample('MS').mean()
# IPCA
i=sgs('STP-20261202104608063.csv'); i.index=pd.to_datetime(i.Data,format='%m/%Y'); i=i.iloc[:,1]
X['ipca_mensal']=i; X['ipca_12m']=100*((1+i/100).rolling(12).apply(np.prod,raw=True)-1)
e=ipea('serie_BM12_IPCAEXP1212.csv'); e.index=e.index.to_period('M').to_timestamp(); X['ipca_esperado_12m']=e
X['juro_real_exante']=100*((1+X.selic_meta_fim/100)/(1+X.ipca_esperado_12m/100)-1)
g=sgs('STP-20261202110523602.csv'); g.index=pd.to_datetime(g.Data,format='%m/%Y'); X['dbgg_pct_pib']=g.iloc[:,1]
# risk
c=pd.read_csv(U+'BRGV5YUSAC_Overview.csv'); c.index=pd.to_datetime(c.Date,format='%m/%d/%Y'); X['cds5a_fim']=c.Price.astype(float)
X['cds_qualidade_baixa']=((c.Open==c.High)&(c.High==c.Low)).astype(int).reindex(X.index)
X.loc['2008-04-01':'2008-08-01','cds_qualidade_baixa']=1
em=ipea('serie_JPM366_EMBI366.csv'); X['embi_fim']=em.resample('MS').last(); X['embi_media']=em.resample('MS').mean()
fx=ipea('serie_GM366_ERV366.csv'); fx=fx[fx>0]; X['cambio_fim']=fx.resample('MS').last(); X['cambio_media']=fx.resample('MS').mean()
# money
m=sgs('STP-20261202110206370.csv'); m.index=pd.to_datetime(m.Data,format='%m/%Y'); m=m.iloc[:,1:]/1e6
m.columns=['m1_media_bi','m2_bi','m3_bi','m4_bi']; X=X.join(m)
X['share_m4_remunerado_pct']=100*(X.m4_bi-X.m1_media_bi)/X.m4_bi
p=sgs('STP-20261202110421100.csv'); p.index=pd.to_datetime(p.Data,format='%m/%Y')
X['compromissadas_publico_tit_publicos_bi']=p.iloc[:,1]/1e6; X['compromissadas_publico_tit_privados_bi']=p.iloc[:,2]/1e6
# BCB fiscal notes
A=pd.read_csv('dbgg_componentes_bcb.csv',parse_dates=['data']).set_index('data')
X['compromissadas_bc_bi']=A.compromissadas_rs_mi/1e3; X['compromissadas_bc_pct_pib']=A.compromissadas_pct_pib
B=pd.read_csv('dbgg_indexadores_bcb.csv',parse_dates=['data']).set_index('data')
X['dbgg_share_selic_pct']=B.share_selic; X['dbgg_share_pre_pct']=B.share_pre; X['dbgg_share_ipca_pct']=B.share_ipca
F=M.join(X)
F['d_cds']=F.cds5a_fim.diff(); F['d_embi']=F.embi_fim.diff()
F=F[F.index>='2000-01-01']
F.reset_index().to_csv('base_mensal_brasil_completa.csv',index=False)
cov=F.apply(lambda s: pd.Series({'inicio':s.first_valid_index(),'fim':s.last_valid_index(),'n':s.notna().sum()})).T
print(cov.loc[['share_emis_LFT_pct','selic_meta_fim','ipca_12m','ipca_esperado_12m','dbgg_pct_pib','cds5a_fim','embi_fim','cambio_fim','m4_bi','compromissadas_bc_pct_pib','dbgg_share_selic_pct','share_estoque_LFT_pct']].to_string())
print(F.loc['2024-06-01':'2025-02-01',['share_emis_LFT_pct','taxa_aceite_PRE_pct','cds5a_fim','selic_meta_fim','dbgg_share_selic_pct']].round(1).to_string())

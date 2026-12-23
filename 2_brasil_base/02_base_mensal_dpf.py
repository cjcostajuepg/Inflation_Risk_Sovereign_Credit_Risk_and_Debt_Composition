import pandas as pd, numpy as np
cls={'LFT':'LFT','LTN':'PRE','NTN-F':'PRE','NTN-B':'INF','NTN-C':'INF','NTN-D':'CAM'}
# ---------------- auctions ----------------
L=pd.read_pickle('leiloes_raw.pkl')
L=L.rename(columns={'Data do leilão':'data','Título':'titulo','Tipo de leilão':'tipo','Volta':'volta','Data de vencimento':'venc','Oferta':'oferta_q','Taxa média':'taxa_media','Taxa de corte':'taxa_corte','Venda':'aceito_q','Financeiro (R$)':'fin','Venda para Bacen':'bacen_q','Financeiro para Bacen (R$)':'fin_bacen'})
for c in ['oferta_q','taxa_media','taxa_corte','aceito_q','fin','bacen_q','fin_bacen']: L[c]=pd.to_numeric(L[c],errors='coerce')
L['data']=pd.to_datetime(L.data); L['venc']=pd.to_datetime(L.venc,errors='coerce'); L['classe']=L.titulo.map(cls)
L['mes']=L.data.dt.to_period('M')
L['prazo_anos']=(L.venc-L.data).dt.days/365.25
# unit price: from rows with accepted quantity; fill by title-maturity nearest date
L['pu']=np.where(L.aceito_q>0,L.fin/L.aceito_q,np.nan)
L=L.sort_values(['titulo','venc','data'])
L['pu']=L.groupby(['titulo','venc']).pu.transform(lambda s:s.ffill().bfill())
L['oferta_fin']=L.oferta_q*L.pu
V=L[L.tipo.isin(['Venda','Extra Venda'])].copy()
V['parcial']=(V.aceito_q<V.oferta_q).astype(int); V['zero']=(V.aceito_q==0).astype(int)
first=V[V.volta.astype(str).str.startswith('1')]   # 1st round = competitive offer
g=V.groupby(['mes','classe'])
A=pd.DataFrame({'emis_fin':g.fin.sum()/1e6,'oferta_fin':g.oferta_fin.sum()/1e6})
g1=first.groupby(['mes','classe'])
A['n_leiloes_1volta']=g1.size(); A['pct_colocacao_parcial']=100*g1.parcial.mean(); A['pct_sem_venda']=100*g1.zero.mean()
A['prazo_medio_emis_anos']=V.assign(w=V.fin).groupby(['mes','classe']).apply(lambda d:np.average(d.prazo_anos,weights=d.w) if d.w.sum()>0 else np.nan)
A['taxa_media_pond']=V[V.fin>0].groupby(['mes','classe']).apply(lambda d:100*np.average(d.taxa_media,weights=d.fin))
A=A.unstack('classe'); A.columns=[f'{a}_{b}' for a,b in A.columns]
for c in ['LFT','PRE','INF']:
    A[f'taxa_aceite_{c}_pct']=100*A[f'emis_fin_{c}']/A[f'oferta_fin_{c}']
A['emis_fin_total']=A[[f'emis_fin_{c}' for c in ['LFT','PRE','INF','CAM'] if f'emis_fin_{c}' in A]].sum(1,min_count=1)
for c in ['LFT','PRE','INF']: A[f'share_emis_{c}_pct']=100*A[f'emis_fin_{c}'].fillna(0)/A.emis_fin_total
A['oferta_fin_total']=A[[f'oferta_fin_{c}' for c in ['LFT','PRE','INF']]].sum(1,min_count=1)
for c in ['LFT','PRE','INF']: A[f'share_oferta_{c}_pct']=100*A[f'oferta_fin_{c}'].fillna(0)/A.oferta_fin_total
B=L[L.tipo.isin(['Compra','Extra Compra'])].groupby('mes').fin.sum()/1e6
A['recompras_fin']=B
A['n_leiloes_extra']=L[L.tipo.str.startswith('Extra')].groupby('mes').data.nunique()
A['vendas_bacen_fin']=V.groupby('mes').fin_bacen.sum()/1e6
A=A.drop(columns=[c for c in A.columns if c.endswith('_CAM') and not c.startswith('emis_fin')])
A.index=A.index.to_timestamp(); A.index.name='mes'
# ---------------- stock ----------------
S=pd.read_csv('../dados_brutos/estoquedpf.csv',sep=';',decimal=',',encoding='latin-1')
S.columns=['titulo','venc','valor','qtd','mes','carteira','tipo']
S['mes']=pd.to_datetime(S.mes,format='%m/%Y'); S['interna']=S.tipo.str.contains('Interna')
S['pref']=S.titulo.str.extract(r'^(LFT|LTN|NTN-F|NTN-B|NTN-C)\b')[0]; S['classe']=S.pref.map(cls).fillna('OUTROS')
S.loc[~S.interna,'classe']='EXTERNA'
T=S.groupby(['mes','carteira','classe']).valor.sum().unstack(['carteira','classe'])/1e9
E=pd.DataFrame(index=T.index)
m=T['Mercado']; E['estoque_dpmfi_mercado_bi']=m.drop(columns=['EXTERNA'],errors='ignore').sum(1)
for c in ['LFT','PRE','INF','OUTROS']: E[f'share_estoque_{c}_pct']=100*m.get(c,0)/E.estoque_dpmfi_mercado_bi
E['estoque_dpfe_bi']=m.get('EXTERNA')
b=T['Banco Central']; E['carteira_bc_bi']=b.sum(1)
for c in ['LFT','PRE','INF']: E[f'share_carteira_bc_{c}_pct']=100*b.get(c,0)/E.carteira_bc_bi
E.index.name='mes'
# ---------------- issuance & redemptions by channel ----------------
X=pd.read_excel('../dados_brutos/emissoes-e-resgates---divida-publica-federal.xlsx',header=None)
hdr=X.iloc[4]; keep=[j for j in range(1,X.shape[1]) if isinstance(hdr[j],str) and '/' in hdr[j]]
mp={'Jan':1,'Fev':2,'Mar':3,'Abr':4,'Mai':5,'Jun':6,'Jul':7,'Ago':8,'Set':9,'Out':10,'Nov':11,'Dez':12}
dates=[pd.Timestamp(2000+int(hdr[j].strip()[-2:]),mp[hdr[j].strip()[:3]],1) for j in keep]
rows={9:'emis_oferta_publica',10:'emis_direta_com_fin',11:'emis_direta_sem_fin',12:'emis_trocas',13:'emis_tesouro_direto',22:'resg_dpmfi_total',23:'resg_vencimentos',24:'resg_compras',37:'emissao_liquida_dpmfi'}
C=pd.DataFrame({n:pd.to_numeric(X.iloc[r,keep].values,errors='coerce') for r,n in rows.items()},index=dates); C.index.name='mes'
C['emis_dpmfi_total']=pd.to_numeric(X.iloc[8,keep].values,errors='coerce')
# ---------------- merge ----------------
M=A.join(E,how='outer').join(C,how='outer').sort_index()
M=M[M.index>='2000-01-01']
M.insert(0,'ano',M.index.year); M.insert(1,'mes_num',M.index.month)
M.reset_index().to_csv('base_mensal_brasil_dpf.csv',index=False)
print(M.shape, M.index.min(), M.index.max())
y=M.groupby('ano')[['share_emis_LFT_pct','share_emis_PRE_pct','share_emis_INF_pct','taxa_aceite_LFT_pct','taxa_aceite_PRE_pct','taxa_aceite_INF_pct','prazo_medio_emis_anos_PRE','taxa_media_pond_LFT']].mean().round(1)
ya=M.groupby('ano')[['emis_fin_LFT','emis_fin_total']].sum(); y['share_LFT_anual_pct']=(100*ya.emis_fin_LFT/ya.emis_fin_total).round(1)
print(y.to_string())
print(M[['share_estoque_LFT_pct','share_estoque_PRE_pct','share_estoque_INF_pct']].dropna().iloc[[0,-13,-1]].round(1))
chk=M.loc['2025-01-01':'2025-12-01',['emis_oferta_publica']].sum().iloc[0], M.loc['2025-01-01':'2025-12-01','emis_fin_total'].sum()
print('check 2025 oferta pública (anexo) vs soma leilões:',chk)

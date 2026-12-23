import pandas as pd, glob, re, warnings, unicodedata; warnings.filterwarnings('ignore')
def norm(s): return unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower().strip()
MES={'jan':1,'fev':2,'mar':3,'abr':4,'mai':5,'jun':6,'jul':7,'ago':8,'set':9,'out':10,'nov':11,'dez':12}
files=sorted(glob.glob('../dados_brutos/*_Tabelas_de_estatisticas_fiscais.xls*'), key=lambda f:re.search(r'(\d{6})_Tab',f).group(1))
T17=[];T21=[];log=[]
for f in files:
    fid=re.search(r'(\d{6})_Tab',f).group(1); x=pd.ExcelFile(f)
    for s in x.sheet_names:
        d=x.parse(s,header=None)
        title=norm(' '.join(str(v) for v in d.iloc[:3].values.ravel() if str(v)!='nan'))
        # ---- table "divida liquida e bruta do governo geral"
        if 'liquida e bruta' in title:
            hr=[i for i in range(12) if norm(d.iat[i,0]).startswith('discrimina')]
            if not hr: continue
            hr=hr[0]; yrow=d.iloc[hr].copy(); yrow[0]=None; yrow=yrow.ffill()
            mrow=None
            for k in range(hr,hr+5):
                if any(norm(v)[:3] in MES for v in d.iloc[k,1:] if str(v)!='nan'): mrow=k;break
            cols=[(j,int(re.sub(r'[^0-9.]','',str(yrow[j])).split('.')[0]),MES[norm(d.iat[mrow,j])[:3]]) for j in range(1,d.shape[1]) if str(d.iat[mrow,j])!='nan' and norm(d.iat[mrow,j])[:3] in MES]
            labels=d[0].map(norm)
            def row(pat,excl=None):
                idx=[i for i,l in labels.items() if i>mrow and re.search(pat,l) and (excl is None or not re.search(excl,l)) and len(l)<90]
                return idx[0] if idx else None
            rc=row(r'compromissadas'); rb=row(r'^divida bruta do governo geral.*bacen') or row(r'^divida bruta do governo geral',r'fmi'); rcart=row(r'carteira do bacen'); rmerc=row(r'mobiliaria em mercado')
            for j,y,m in cols:
                rec=dict(arquivo=fid,data=pd.Timestamp(y,m,1))
                for nm,r in [('compromissadas',rc),('dbgg_bacen',rb),('carteira_bacen',rcart),('mobiliaria_mercado',rmerc)]:
                    if r is not None:
                        rec[nm+'_rs_mi']=pd.to_numeric(d.iat[r,j],errors='coerce'); rec[nm+'_pct_pib']=pd.to_numeric(d.iat[r,j+1],errors='coerce')
                T17.append(rec)
            log.append((fid,s,'T17',len(cols),rc is not None))
        # ---- table DBGG participation by indexer
        if 'bruta do governo geral' in title and 'indexador' in norm(' '.join(str(v) for v in d.iloc[:4].values.ravel())) and 'participa' in norm(' '.join(str(v) for v in d.iloc[:4].values.ravel())):
            hdr=d.iloc[3:11]
            def col(pat):
                for j in range(d.shape[1]):
                    if any(re.fullmatch(pat,norm(v)) for v in hdr[j] if str(v)!='nan'): return j
            cS=col(r'selic'); cP=col(r'pre-?fixado'); cI=col(r'ipca'); cT=col(r'tr')
            yrs=pd.to_numeric(d[0],errors='coerce').ffill()
            for i in range(10,d.shape[0]):
                mm=norm(d.iat[i,1])[:3]
                if mm in MES and pd.notna(yrs[i]) and pd.notna(pd.to_numeric(d.iat[i,cS],errors='coerce')):
                    T21.append(dict(arquivo=fid,data=pd.Timestamp(int(yrs[i]),MES[mm],1),dbgg_saldo_rs_mi=pd.to_numeric(d.iat[i,2],errors='coerce'),
                        share_selic=pd.to_numeric(d.iat[i,cS],errors='coerce'),share_pre=pd.to_numeric(d.iat[i,cP],errors='coerce') if cP else None,
                        share_ipca=pd.to_numeric(d.iat[i,cI],errors='coerce') if cI else None))
            log.append((fid,s,'T21',cS,cP))
for l in log: print(l)
A=pd.DataFrame(T17); B=pd.DataFrame(T21)
A=A.sort_values(['data','arquivo']).drop_duplicates('data',keep='last'); B=B.sort_values(['data','arquivo']).drop_duplicates('data',keep='last')
A.to_csv('dbgg_componentes_bcb.csv',index=False); B.to_csv('dbgg_indexadores_bcb.csv',index=False)
print(A[['data','compromissadas_rs_mi','compromissadas_pct_pib','dbgg_bacen_pct_pib']].to_string())
print(B.data.min(),B.data.max(),len(B)); print(B.set_index('data').share_selic.resample('YE').last().round(1).to_string())

import pandas as pd, numpy as np
U='../dados_brutos/'
def rd(f):
    d=pd.read_csv(U+f,encoding='utf-8-sig'); d['data']=pd.to_datetime(d.Date,format='%m/%d/%Y')
    d=d.sort_values('data').drop_duplicates('data').set_index('data')
    return pd.to_numeric(d.Price.astype(str).str.replace(',',''),errors='coerce')
mx=rd('MXGV5YUSAC_Overview_1.csv'); za=rd('ZAGV5YUSAC_Overview_1.csv')
id_=rd('IDGV5YUSAC_Overview.csv'); tr=rd('TRGV5YUSAC_Overview.csv')
br=pd.read_csv('cds_br_diario.csv',parse_dates=['data']).set_index('data').cds
D=pd.concat({'br':br,'mx':mx,'za':za,'id':id_,'tr':tr},axis=1)
print(D.describe().round(1)); print('datas:',D.index.min(),D.index.max())
# data quality: share of unchanged days per year
q=(D.diff()==0).groupby(D.index.year).mean().mul(100).round(0); q['n']=D.groupby(D.index.year).br.count()
print(q.to_string())
# large jumps
for c in ['mx','za','id','tr']:
    r=D[c].pct_change().abs(); print(c,'saltos >25%:',r[r>.25].round(2).to_dict())
D.to_csv('cds_br_mx_za_diario.csv')

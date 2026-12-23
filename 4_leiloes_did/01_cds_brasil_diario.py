import pandas as pd, re
rows=[]
for line in open('../dados_brutos/CDS_Brasil_5a_diario_2007_2026.txt',encoding='utf-8'):
    p=line.strip().split('\t')
    if len(p)>=5 and re.match(r'[A-Z][a-z]{2} \d{2}, \d{4}',p[0]):
        rows.append((pd.to_datetime(p[0],format='%b %d, %Y'),float(p[1].replace(',','')),float(p[3].replace(',','')),float(p[4].replace(',',''))))
d=pd.DataFrame(rows,columns=['data','cds','high','low']).drop_duplicates('data').sort_values('data').set_index('data')
d=d[d.index.dayofweek<5]
d['parado']=(d.cds.diff()==0).astype(int)
d.to_csv('cds_br_diario.csv')
q=d.groupby(d.index.year).agg(dias=('cds','size'),pct_parado=('parado','mean'),media=('cds','mean'))
q['pct_parado']=(100*q.pct_parado).round(0); print(q.round(1).to_string())
m=d.cds.resample('MS').last(); print('checagem fim de mês 2024-12, 2020-03:',m.loc['2024-12-01'],m.loc['2020-03-01'])

import pandas as pd, sys
f=sys.argv[1]; x=pd.ExcelFile(f); out=[]; hdrs={}
for s in x.sheet_names:
    d=x.parse(s,header=None)
    hr=d.index[d.apply(lambda r: r.astype(str).str.contains('Data do leilão').any(),axis=1)][0]
    h=tuple(d.iloc[hr].dropna().astype(str)); hdrs.setdefault(h,[]).append(s)
    body=d.iloc[hr+2:].copy(); cols=list(d.iloc[hr]); body.columns=[str(c) for c in cols]
    body=body.loc[:,[c for c in body.columns if c!='nan']]; body['aba']=s
    out.append(body)
for h,ss in hdrs.items(): print(len(h),h,ss[:3],len(ss))
L=pd.concat(out,ignore_index=True)
L=L[pd.to_datetime(L['Data do leilão'],errors='coerce').notna()]
L.to_pickle('../2_brasil_base/leiloes_raw.pkl'); print(L.shape); print(L['Tipo de leilão'].value_counts()); print(L['Título'].value_counts())

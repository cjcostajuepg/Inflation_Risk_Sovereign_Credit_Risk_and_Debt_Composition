"""DiD dos leilões com choque diário depurado: CDS BR limpo de falhas e decomposto em componente comum (México, África do Sul, Indonésia e Turquia) e idiossincrático."""
import pandas as pd, numpy as np, warnings, statsmodels.api as sm
from linearmodels.iv.absorbing import AbsorbingLS
warnings.filterwarnings('ignore')
D=pd.read_csv('cds_br_mx_za_diario.csv',parse_dates=['data']).set_index('data')
D=D[D.index>='2008-11-01'].ffill()
# 1) glitch filter: one/two-day spikes that fully reverse (seen simultaneously across series, e.g. 15/05/2024, 30-31/05/2024, 13/06/2024)
flag=pd.Series(False,index=D.index)
for c in D:
    x=np.log(D[c])
    for k in (1,2):
        up=x-x.shift(1); back=x.shift(-k)-x.shift(k-1) if k==2 else x.shift(-1)-x
        if k==2: up=x.shift(-1)-x.shift(1)  # placeholder not used
    jump=x.diff(); rev1=x.shift(-1)-x; rev2=x.shift(-2)-x
    f1=(jump.abs()>.2)&(np.sign(rev1)==-np.sign(jump))&(rev1.abs()>.9*jump.abs())
    f2=(jump.abs()>.2)&(np.sign(rev2)==-np.sign(jump))&(rev2.abs()>.9*jump.abs())&(x.shift(-1).sub(x).abs()<.05)
    flag|=f1|f2|f2.shift(1,fill_value=False)
bad=flag[flag].index
print('dias com falha removidos:',[d.date().isoformat() for d in bad])
D.loc[bad]=np.nan; D=D.ffill()
D.to_csv('cds_br_mx_za_diario_limpo.csv')
# 2) daily decomposition (2009+): dBR on dMX, dZA, dID, dTR (contemporaneous and lagged, to absorb asynchronous closes)
d=D.diff(); d=d[d.index>='2009-01-01']
PARES=['mx','za','id','tr']
X=pd.concat([d[c] for c in PARES]+[d[c].shift(1).rename(c+'_l') for c in PARES],axis=1)
m=sm.OLS(d.br,sm.add_constant(X),missing='drop').fit(cov_type='HAC',cov_kwds={'maxlags':5})
print(m.summary().tables[1]); print('R2 diário:',round(m.rsquared,3))
fit=(m.fittedvalues-m.params['const']).reindex(d.index); res=d.br-fit
comp=pd.DataFrame({'br':d.br,'global':fit,'idio':res}).dropna()
# 5-day sums, check R2 at weekly horizon
s5=comp.rolling(5).sum(); print('R2 em 5 dias (corr^2 br x global):',round(s5.br.corr(s5['global'])**2,3))
comp.to_csv('cds_br_decomposicao_diaria.csv')

# 3) auction panel
L=pd.read_csv('leiloes_painel_did.csv',parse_dates=['data'])
bd=comp.index; cs=comp.cumsum()
def win(dt,a,b,col):   # sum of daily changes from t-a+1..t-b  == level(t-b)-level(t-a)
    i=bd.searchsorted(dt)
    if i-a<0 or i-b<0 or i>=len(bd): return np.nan
    return cs[col].iloc[i-b]-cs[col].iloc[i-a]
for col in ['br','global','idio']:
    L[f'pre_{col}']=[win(t,6,1,col) for t in L.data]
    L[f'fut_{col}']=[win(t,0,-5,col) if bd.searchsorted(t)+5<len(bd) else np.nan for t in L.data]
L=L.dropna(subset=['pre_br','pre_idio'])
print('N leilões:',len(L),'| DP choque bruto, global, idio (p.b. em 5 dias):',L[['pre_br','pre_global','pre_idio']].std().round(1).to_dict())
def inter(df,var,tag):
    for c in ['PRE','INF']: df[f'{tag}_x_{c}']=df[var]/10*(df.classe==c)
    return [f'{tag}_x_PRE',f'{tag}_x_INF']
def est(y,df,xs,label):
    a=pd.DataFrame({k:pd.Categorical(df[k]) for k in ['semana','classe_ano','prazo_b']},index=df.index)
    mm=AbsorbingLS(df[y],df[xs],absorb=a).fit(cov_type='clustered',clusters=pd.Categorical(df.semana).codes)
    return [dict(modelo=label,desfecho=y,variavel=x,coef=mm.params[x],ep=mm.std_errors[x],p=mm.pvalues[x],N=int(mm.nobs)) for x in xs]
R=[]
xb=inter(L,'pre_br','bruto'); xg=inter(L,'pre_global','glob'); xi=inter(L,'pre_idio','idio')
R+=est('aceite',L,xb+['log_oferta'],'1. Choque bruto (CDS limpo)')
R+=est('aceite',L,xi+xg+['log_oferta'],'2. Idiossincrático + global')
R+=est('aceite',L,xi+xg,'3. Idem, sem controle de oferta')
R+=est('log_oferta',L,xi+xg,'4. Oferta do Tesouro')
R+=est('aceite',L[L.ano!=2020],xi+xg+['log_oferta'],'5. Sem 2020')
R+=est('aceite',L[L.ano>=2013],xi+xg+['log_oferta'],'6. Desde 2013')
Lp=L.dropna(subset=['fut_idio']).copy(); xpi=inter(Lp,'fut_idio','idio'); xpg=inter(Lp,'fut_global','glob')
R+=est('aceite',Lp,xpi+xpg+['log_oferta'],'7. Placebo: 5 dias seguintes')
R=pd.DataFrame(R); R.to_csv('did_depurado_resultados.csv',index=False)
pd.set_option('display.width',200); print(R[R.variavel!='log_oferta'].round(3).to_string())
L.to_csv('leiloes_painel_did_depurado.csv',index=False)

# 4) testes citados no texto: igualdade idio = comum (prefixado); janela futura e anterior juntas
def fit(df,xs):
    a=pd.DataFrame({k:pd.Categorical(df[k]) for k in ['semana','classe_ano','prazo_b']},index=df.index)
    return AbsorbingLS(df['aceite'],df[xs],absorb=a).fit(cov_type='clustered',clusters=pd.Categorical(df.semana).codes)
T=[]
for nm,df in [('2009–2026',L),('desde 2013',L[L.ano>=2013])]:
    m=fit(df,xi+xg+['log_oferta']); w=m.wald_test(formula='idio_x_PRE = glob_x_PRE')
    T.append(dict(teste=f'igualdade idio = comum (prefixado), {nm}',estatistica=float(w.stat),p=float(w.pval)))
Lp2=Lp.copy()
for c in ['PRE','INF']: Lp2[f'idio_x_{c}']=Lp2.pre_idio/10*(Lp2.classe==c); Lp2[f'glob_x_{c}']=Lp2.pre_global/10*(Lp2.classe==c)
for c in ['PRE','INF']: Lp2[f'fidio_x_{c}']=Lp2.fut_idio/10*(Lp2.classe==c); Lp2[f'fglob_x_{c}']=Lp2.fut_global/10*(Lp2.classe==c)
m=fit(Lp2,xi+xg+['fidio_x_PRE','fidio_x_INF','fglob_x_PRE','fglob_x_INF','log_oferta'])
T.append(dict(teste='janelas juntas: idio anterior (prefixado)',estatistica=m.params['idio_x_PRE'],ep=m.std_errors['idio_x_PRE'],p=m.pvalues['idio_x_PRE']))
T.append(dict(teste='janelas juntas: idio seguinte (prefixado)',estatistica=m.params['fidio_x_PRE'],ep=m.std_errors['fidio_x_PRE'],p=m.pvalues['fidio_x_PRE']))
T.append(dict(teste='correlação idio anterior x seguinte (por leilão)',estatistica=Lp.pre_idio.corr(Lp.fut_idio)))
T=pd.DataFrame(T); T.to_csv('did_depurado_testes.csv',index=False); print(T.round(3).to_string())

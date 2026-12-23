"""Respostas ao parecer: o choque de risco aparece no preço de colocação e na demanda dos dealers?
Desfechos novos, no mesmo desenho do DiD principal (EF semana + classe×ano + faixa de prazo; cluster semana):
  (a) prêmio de colocação = taxa de corte − taxa do secundário no dia útil anterior (BCB/Selic), p.b.
  (b) idem com a taxa do Tesouro Direto da manhã do leilão (fixada antes do resultado), p.b.
  (c) exercício da 2ª volta pelos dealers = aceita / ofertada na 2ª volta, % (API Selic, 2016+)
  (d) cauda do leilão = taxa de corte − taxa média, p.b. (só prefixados; NTN-B tem preço único)."""
import pandas as pd, numpy as np, warnings
from bizdays import Calendar
from linearmodels.iv.absorbing import AbsorbingLS
warnings.filterwarnings('ignore')
RAW = '../dados_brutos/leiloes_bcb'; cal = Calendar.load(name='ANBIMA')
L = pd.read_csv('leiloes_painel_did_depurado.csv', parse_dates=['data', 'venc'])
L['d_1'] = [pd.Timestamp(cal.offset(d.date(), -1)) for d in L.data]
L['taxa_media'] = pd.to_numeric(L['Taxa média'], errors='coerce')
vend = L.aceito_q > 0
# (a) secundário BCB em D-1
S = pd.read_csv('secundario_bcb.csv', parse_dates=['data', 'venc'])
S = S.rename(columns={'data': 'd_1', 'tir': 'sec', 'n_oper': 'sec_n_oper'})
L = L.merge(S[['d_1', 'titulo', 'venc', 'sec', 'sec_n_oper']], on=['d_1', 'titulo', 'venc'], how='left')
L['premio'] = np.where(vend, 1e4 * (L.taxa_corte - L.sec), np.nan)
# (b) Tesouro Direto, manhã do dia do leilão
T = pd.read_csv(f'{RAW}/tesouro_direto_taxas.csv', sep=';', decimal=',')
T['titulo'] = T['Tipo Titulo'].map({'Tesouro Prefixado': 'LTN', 'Tesouro Prefixado com Juros Semestrais': 'NTN-F',
                                    'Tesouro IPCA+ com Juros Semestrais': 'NTN-B', 'Tesouro Selic': 'LFT'})
T = T.dropna(subset=['titulo'])
T['data'] = pd.to_datetime(T['Data Base'], dayfirst=True); T['venc'] = pd.to_datetime(T['Data Vencimento'], dayfirst=True)
T['td'] = T['Taxa Venda Manha'] / 100
L = L.merge(T[['data', 'titulo', 'venc', 'td']].drop_duplicates(['data', 'titulo', 'venc']), on=['data', 'titulo', 'venc'], how='left')
L['premio_td'] = np.where(vend, 1e4 * (L.taxa_corte - L.td), np.nan)
# (c) 2ª volta (API Selic)
A = pd.read_csv(f'{RAW}/bcb_leiloes_titulos.csv', parse_dates=['dataMovimento', 'dataVencimento'])
A = A[(A.tipoOferta == 'Venda') & (A.tipoPublico == 'TodoMercado')]
A['titulo'] = A.codigoTitulo.map({100000: 'LTN', 950199: 'NTN-F', 760199: 'NTN-B', 210100: 'LFT'})
A = A.rename(columns={'dataMovimento': 'data', 'dataVencimento': 'venc', 'quantidadeOfertadaSegundaRodada': 'q2_of',
                      'quantidadeAceitaSegundaRodada': 'q2_ac', 'quantidadeOfertada': 'api_of', 'quantidadeAceita': 'api_ac'})
A = A.groupby(['data', 'titulo', 'venc'], as_index=False)[['q2_of', 'q2_ac', 'api_of', 'api_ac']].sum(min_count=1)
L = L.merge(A, on=['data', 'titulo', 'venc'], how='left')
L['segunda'] = np.where(L.q2_of > 0, 100 * np.minimum(L.q2_ac / L.q2_of, 1), np.nan)
# (d) cauda (prefixados)
L['cauda'] = np.where(vend & (L.classe == 'PRE'), 1e4 * (L.taxa_corte - L.taxa_media), np.nan)

# ---- cobertura e checagens
print('Leilões no painel:', len(L), '| casados com a API Selic:', int(L.api_of.notna().sum()),
      '| oferta idêntica nas duas fontes:', f"{(L.api_of == L.oferta_q).mean():.3f}")
for c in ['premio', 'premio_td', 'segunda', 'cauda']:
    print(f'{c}: N {L[c].notna().sum()} | por classe', L.groupby('classe')[c].apply(lambda x: x.notna().sum()).to_dict())
# outliers do secundário: negócios fora de mercado (PU mín–máx muito largo). Regra: |prêmio| > 100 p.b. vira faltante
for c in ['premio', 'premio_td']:
    out = L[c].abs() > 100
    print(f'{c}: removidos |x|>100 p.b.:', int(out.sum())); L.loc[out, c] = np.nan
L['premio_liq'] = np.where(L.sec_n_oper >= 20, L.premio, np.nan)
D = L.groupby('classe')[['premio', 'premio_td', 'segunda', 'cauda']].describe().T
print(D.round(1).to_string())
L.to_csv('leiloes_painel_premio.csv', index=False)

# ---- estimação
FE = ['semana', 'classe_ano', 'prazo_b']
def est(y, df, xs, label, absorb=FE):
    df = df.dropna(subset=[y] + xs)
    a = pd.DataFrame({k: pd.Categorical(df[k]) for k in absorb}, index=df.index)
    m = AbsorbingLS(df[y], df[xs], absorb=a).fit(cov_type='clustered', clusters=pd.Categorical(df.semana).codes)
    return [dict(modelo=label, desfecho=y, variavel=x, coef=m.params[x], ep=m.std_errors[x], p=m.pvalues[x],
                 N=int(m.nobs), media_y=df[y].mean(), dp_y=df[y].std()) for x in xs]
xb = ['bruto_x_PRE', 'bruto_x_INF']; xi = ['idio_x_PRE', 'idio_x_INF']; xg = ['glob_x_PRE', 'glob_x_INF']
R = []
for y, nm in [('premio', 'Prêmio de colocação (secundário BCB, D−1)'), ('premio_liq', 'Idem, vencimentos líquidos (≥20 negócios)'),
              ('premio_td', 'Prêmio de colocação (Tesouro Direto, manhã de D)'), ('segunda', 'Exercício da 2ª volta (%)')]:
    R += est(y, L, xb + ['log_oferta'], f'{nm} | choque bruto')
    R += est(y, L, xi + xg + ['log_oferta'], f'{nm} | idio + comum')
# 2ª volta só existe quando a 1ª volta vendeu (seleção no desfecho); referência: aceite da 1ª volta em 2016+, amostra completa
R += est('aceite', L[L.ano >= 2016], xi + xg + ['log_oferta'], 'Aceite 1ª volta, 2016+ (todas) | idio + comum')
R += est('aceite', L[L.segunda.notna()], xi + xg + ['log_oferta'], 'Aceite 1ª volta, só leilões com 2ª volta | idio + comum')
# o prêmio só existe se houve venda: o aceite nessa amostra mostra quanto a seleção pesa
R += est('aceite', L[L.premio.notna()], xi + xg + ['log_oferta'], 'Aceite 1ª volta, só leilões com prêmio observado | idio + comum')
# cauda: só prefixados -> sem EF de semana (o choque é comum na semana); EF ano + faixa de prazo + título
P = L[L.classe == 'PRE'].copy(); P['ano_s'] = P.ano.astype(str); P['tit'] = P.titulo
for c in ['br', 'idio', 'global']: P[f'{c}_s'] = P[f'pre_{c}'] / 10
R += est('cauda', P, ['br_s', 'log_oferta'], 'Cauda (prefixados) | choque bruto', absorb=['ano_s', 'prazo_b', 'tit'])
R += est('cauda', P, ['idio_s', 'global_s', 'log_oferta'], 'Cauda (prefixados) | idio + comum', absorb=['ano_s', 'prazo_b', 'tit'])
R = pd.DataFrame(R); R.to_csv('premio_colocacao_resultados.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80)
print(R[R.variavel != 'log_oferta'].round(3).to_string())

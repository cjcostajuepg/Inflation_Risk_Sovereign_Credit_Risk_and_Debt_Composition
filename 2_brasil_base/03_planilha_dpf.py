import pandas as pd, numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
M=pd.read_csv('base_mensal_brasil_dpf.csv',parse_dates=['mes'])
M['mes_incompleto']=(M.mes>='2026-12-01').astype(int)
M.to_csv('base_mensal_brasil_dpf.csv',index=False)
L=pd.read_pickle('leiloes_raw.pkl').drop(columns=['aba']); L.to_csv('leiloes_tesouro_2000_2026_detalhado.csv',index=False)
Y=M.groupby('ano').agg(emis_LFT=('emis_fin_LFT','sum'),emis_PRE=('emis_fin_PRE','sum'),emis_INF=('emis_fin_INF','sum'),emis_total=('emis_fin_total','sum'),
  oferta_LFT=('oferta_fin_LFT','sum'),oferta_PRE=('oferta_fin_PRE','sum'),oferta_INF=('oferta_fin_INF','sum'),recompras=('recompras_fin','sum'),n_extra=('n_leiloes_extra','sum'),
  prazo_PRE=('prazo_medio_emis_anos_PRE','mean'),estoque_LFT_dez=('share_estoque_LFT_pct','last'))
for c in ['LFT','PRE','INF']:
    Y[f'share_emis_{c}_pct']=100*Y[f'emis_{c}']/Y.emis_total; Y[f'taxa_aceite_{c}_pct']=100*Y[f'emis_{c}']/Y[f'oferta_{c}']
Y=Y.reset_index()
dic=[('mes, ano, mes_num','Mês de referência','—'),
('emis_fin_{LFT,PRE,INF,CAM}','Valor financeiro vendido em leilões de venda (incl. extraordinários), por classe: LFT; prefixados (LTN + NTN-F); inflação (NTN-B + NTN-C); câmbio (NTN-D). Exclui vendas ao Banco Central. R$ milhões','Tesouro, histórico de leilões'),
('oferta_fin_{classe}','Valor ofertado pelo Tesouro, estimado como quantidade ofertada × PU do mesmo título e vencimento (PU do leilão ou do leilão mais próximo). R$ milhões','Construída'),
('taxa_aceite_{classe}_pct','Vendido / ofertado, em %. Medida de demanda (aproximada, pois o PU da oferta não vendida é estimado)','Construída'),
('share_emis_{classe}_pct','Participação da classe no total vendido em leilões no mês — VARIÁVEL DEPENDENTE PRINCIPAL (LFT)','Construída'),
('share_oferta_{classe}_pct','Participação da classe no total ofertado — mede a decisão do Tesouro (oferta)','Construída'),
('n_leiloes_1volta_{classe}','Número de leilões de primeira volta no mês','Construída'),
('pct_colocacao_parcial_{classe}','% dos leilões de 1ª volta com venda abaixo da oferta','Construída'),
('pct_sem_venda_{classe}','% dos leilões de 1ª volta sem nenhuma venda','Construída'),
('prazo_medio_emis_anos_{classe}','Prazo até o vencimento ponderado pelo valor vendido, em anos','Construída'),
('taxa_media_pond_{classe}','Taxa média ponderada pelo valor vendido, % a.a. LFT: ágio/deságio sobre a Selic; INF: juro real; PRE: taxa nominal (mistura prazos)','Construída'),
('recompras_fin','Leilões de compra (incl. extraordinários), R$ milhões','Tesouro, histórico de leilões'),
('n_leiloes_extra','Dias com leilão extraordinário (venda ou compra) — indicador de estresse','Construída'),
('vendas_bacen_fin','Vendas ao Banco Central nos leilões, R$ milhões','Tesouro, histórico de leilões'),
('estoque_dpmfi_mercado_bi','Estoque da DPMFi em mercado (exclui carteira do BC), R$ bilhões. Desde set/2017','Tesouro, estoque da DPF'),
('share_estoque_{classe}_pct','Participação no estoque da DPMFi em mercado','Construída'),
('estoque_dpfe_bi','Estoque da dívida externa, R$ bilhões','Tesouro, estoque da DPF'),
('carteira_bc_bi, share_carteira_bc_*','Títulos na carteira do Banco Central (lastro das compromissadas) e sua composição','Tesouro, estoque da DPF'),
('emis_* e resg_*','Emissões e resgates da DPMFi por canal (oferta pública, emissão direta, trocas, Tesouro Direto; vencimentos, compras), R$ milhões. Nov/2006–set/2026','Tesouro, Anexo 1.1 do RMD'),
('emissao_liquida_dpmfi','Emissões menos resgates da DPMFi, R$ milhões','Tesouro, Anexo 1.1 do RMD'),
('mes_incompleto','1 = dez/2026, mês em curso na data de extração','Construída')]
notes=['BASE MENSAL — DÍVIDA PÚBLICA FEDERAL DO BRASIL (leilões, estoque e emissões)','',
'Cobertura: leilões jan/2000–dez/2026 (dez/2026 incompleto); estoque set/2017–set/2026; emissões e resgates por canal nov/2006–set/2026.',
'Fontes: Tesouro Nacional — Resultado dos leilões da DPMFi (histórico completo), Estoque da Dívida Pública Federal (CSV) e Emissões e Resgates da DPF (Anexo 1.1 do RMD), arquivos enviados pelo usuário em 02/12/2026.','',
'VERIFICAÇÕES',
'• A soma dos leilões de venda em 2025 (R$ 1,727 tri) coincide com a linha "Oferta Pública" do Anexo 1.1 do RMD.',
'• A participação da LFT no estoque da DPMFi em mercado em set/2026 (53,5%) é compatível com os 53,9% de out/2026 do RMD.','',
'CUIDADOS',
'• A oferta em R$ é estimada: o arquivo de leilões traz a oferta em quantidade; o PU vem do próprio leilão ou do leilão mais próximo do mesmo título e vencimento. A taxa de aceite é, portanto, aproximada (em 2000 passa de 100%).',
'• A taxa média dos prefixados mistura vencimentos diferentes; para análise, preferir a curva de juros (ANBIMA/B3).',
'• O estoque só começa em set/2017 no arquivo do Tesouro. Para antes, usar a série de composição da DPMFi do Banco Central (SGS).',
'• As compromissadas do Banco Central não estão aqui: a carteira do BC é o lastro, mas o volume das operações vem do SGS.','',
'FATOS ESTILIZADOS (aba Resumo_anual)',
'• A participação da LFT nas vendas caiu de 62% (2003) para 4% (2012) e voltou a 65% em 2024, o maior nível da série.',
'• Em 2020 o mercado comprou só 32% das LFTs ofertadas (pandemia): restrição de demanda inclusive para o pós-fixado.',
'• Em 2024 a taxa de aceite dos prefixados (80%) ficou entre as mais baixas desde 2008, junto com 2013.']
out='Base_Mensal_Brasil_DPF_Leiloes.xlsx'
with pd.ExcelWriter(out,engine='openpyxl') as w:
    pd.DataFrame({'Leia-me':notes}).to_excel(w,'Leia-me',index=False)
    M.assign(mes=M.mes.dt.strftime('%Y-%m')).to_excel(w,'Base_mensal',index=False)
    Y.to_excel(w,'Resumo_anual',index=False)
    pd.DataFrame(dic,columns=['Variável','Descrição','Fonte']).to_excel(w,'Dicionario',index=False)
wb=load_workbook(out)
for ws in wb:
    for row in ws.iter_rows():
        for c in row:
            c.font=Font(name='Arial',size=10,bold=(c.row==1 and ws.title!='Leia-me') or (ws.title=='Leia-me' and isinstance(c.value,str) and c.value.isupper()))
            if isinstance(c.value,float): c.number_format='#,##0.0'
    if ws.title=='Leia-me': ws.column_dimensions['A'].width=150
    else:
        for c in ws[1]: c.fill=PatternFill('solid',fgColor='D9E1F2'); c.alignment=Alignment(wrap_text=True,vertical='top')
        ws.freeze_panes='B2'
        for col in ws.columns: ws.column_dimensions[col[0].column_letter].width=15
ws=wb['Dicionario']; ws.column_dimensions['A'].width=34; ws.column_dimensions['B'].width=110; ws.column_dimensions['C'].width=32
wb.save(out)
print(Y[['ano','share_emis_LFT_pct','taxa_aceite_LFT_pct','taxa_aceite_PRE_pct','taxa_aceite_INF_pct','n_extra','recompras']].round(1).to_string())

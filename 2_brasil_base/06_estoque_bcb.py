"""Composição do estoque da dívida mobiliária (BCB, Notas Econômico-financeiras,
séries BM12_LTNFBC12, BM12_LFTFBC12, BM12_NTNFBC12), jan/2000 em diante.

Acrescenta à base mensal completa:
  estoque_bcb_total_bi, share_estoque_bcb_LFT_pct, share_estoque_bcb_LTN_pct,
  share_estoque_bcb_NTN_pct
e verifica a compatibilidade com a participação da LFT do Tesouro (RMD), que só
existe na base a partir de set/2017.
Observação: 'NTN' junta NTN-F (prefixada) e NTN-B/C/D (índices de preços e câmbio).
"""
import pandas as pd, numpy as np

x = pd.read_excel('../dados_brutos/ComposicaoDivida_BCB.xls', sheet_name='Séries', header=0).iloc[:, :4]
x.columns = ['data', 'LTN', 'LFT', 'NTN']
x = x.dropna(subset=['data'])
x['mes'] = x.data.map(lambda v: pd.Timestamp(int(v), int(round((v - int(v)) * 100)), 1))
x = x.set_index('mes')[['LTN', 'LFT', 'NTN']].astype(float)
tot = x.sum(axis=1)
E = pd.DataFrame({'estoque_bcb_total_bi': tot / 1000,
                  'share_estoque_bcb_LFT_pct': 100 * x.LFT / tot,
                  'share_estoque_bcb_LTN_pct': 100 * x.LTN / tot,
                  'share_estoque_bcb_NTN_pct': 100 * x.NTN / tot})
E.to_csv('estoque_bcb_mensal.csv')

F = pd.read_csv('base_mensal_brasil_completa.csv', parse_dates=['mes']).set_index('mes')
F = F.drop(columns=[c for c in E.columns if c in F.columns]).join(E)
F.reset_index().to_csv('base_mensal_brasil_completa.csv', index=False)

k = F[['share_estoque_bcb_LFT_pct', 'share_estoque_LFT_pct', 'estoque_bcb_total_bi', 'estoque_dpmfi_mercado_bi']].dropna()
chk = pd.DataFrame([dict(
    inicio=k.index.min().date(), fim=k.index.max().date(), meses=len(k),
    dif_media_pp=(k.share_estoque_bcb_LFT_pct - k.share_estoque_LFT_pct).mean(),
    dif_max_abs_pp=(k.share_estoque_bcb_LFT_pct - k.share_estoque_LFT_pct).abs().max(),
    corr_nivel=k.share_estoque_bcb_LFT_pct.corr(k.share_estoque_LFT_pct),
    corr_variacao=k.share_estoque_bcb_LFT_pct.diff().corr(k.share_estoque_LFT_pct.diff()),
    razao_total_bcb_rmd=(k.estoque_bcb_total_bi / k.estoque_dpmfi_mercado_bi).mean())])
chk.to_csv('estoque_bcb_compatibilidade.csv', index=False)
print(f'BCB: {E.index.min().date()} a {E.index.max().date()} ({len(E)} meses)')
print(chk.round(3).T.to_string())
print(E.share_estoque_bcb_LFT_pct.resample('YE').mean().round(1).to_string())

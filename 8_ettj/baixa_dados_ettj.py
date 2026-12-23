"""Baixa, no seu computador, os insumos do prêmio de risco de inflação:
1) arquivos mensais CurvaZero_AAAAMM.txt da SUSEP (curvas ANBIMA), dez/2015 em diante;
2) expectativas anuais de IPCA do Focus (API Olinda do Banco Central).

Uso:  python baixa_dados_ettj.py
Requer: pip install requests pandas
Saídas: pasta dados_susep/ (um .txt por mês), faltando.txt (meses não encontrados)
        e focus_ipca_anual.csv (mediana de fim de mês para os anos t a t+5).
Depois, rode: python le_curvazero.py   (gera ettj_mensal.csv)
"""
import os, time
import requests, pandas as pd

PASTA = 'dados_susep'
os.makedirs(PASTA, exist_ok=True)
BASE = 'https://www.gov.br/susep/pt-br/arquivos/arquivos-ettj'
H = {'User-Agent': 'Mozilla/5.0'}

def candidatos(a, m):
    n = f'{a}{m:02d}'
    return [f'{BASE}/{a}/curvazero_{n}.txt/@@download/file',
            f'{BASE}/{a}/CurvaZero_{n}.txt/@@download/file',
            f'{BASE}/{a}/curvazero_{n}.txt/@@download/file/CurvaZero_{n}.txt',
            f'{BASE}/{a}/CurvaZero_{n}.txt/@@download/file/CurvaZero_{n}.txt',
            f'{BASE}/{a}/curvazero_{n}.txt',
            f'{BASE}/{a}/CurvaZero_{n}.txt']

faltando = []
hoje = pd.Timestamp.today()
for a in range(2015, hoje.year + 1):
    for m in range(1, 13):
        if (a, m) < (2015, 12) or pd.Timestamp(a, m, 1) >= hoje.replace(day=1):
            continue
        destino = os.path.join(PASTA, f'CurvaZero_{a}{m:02d}.txt')
        if os.path.exists(destino):
            continue
        ok = False
        for url in candidatos(a, m):
            try:
                r = requests.get(url, headers=H, timeout=30)
            except requests.RequestException:
                continue
            txt = r.content.decode('latin-1', errors='replace')
            if r.status_code == 200 and txt.startswith('0@') and 'PREFIXADOS' in txt.upper():
                open(destino, 'w', encoding='latin-1').write(txt)
                ok = True
                break
        print(f'{a}-{m:02d}', 'ok' if ok else 'NÃO ENCONTRADO')
        if not ok:
            faltando.append(f'{a}-{m:02d}')
        time.sleep(0.5)
open('faltando.txt', 'w').write('\n'.join(faltando))
print(f'{len(faltando)} meses não encontrados (ver faltando.txt)')

# Focus: expectativas anuais de IPCA
url = ("https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/"
       "ExpectativasMercadoAnuais?$filter=Indicador%20eq%20'IPCA'%20and%20baseCalculo%20eq%200"
       "&$select=Data,DataReferencia,Mediana&$format=json&$top=1000000")
r = requests.get(url, headers=H, timeout=300)
F = pd.DataFrame(r.json()['value'])
F['Data'] = pd.to_datetime(F['Data'])
F['ano_ref'] = F['DataReferencia'].astype(int)
F['mes'] = F['Data'].dt.to_period('M')
F = F.sort_values('Data').groupby(['mes', 'ano_ref']).last().reset_index()   # último dado de cada mês
F['h'] = F['ano_ref'] - F['mes'].dt.year
F = F[F['h'].between(0, 5)].pivot(index='mes', columns='h', values='Mediana')
F.columns = [f'ipca_t{h}' for h in F.columns]
F.to_csv('focus_ipca_anual.csv')
print('Focus:', F.index.min(), 'a', F.index.max())

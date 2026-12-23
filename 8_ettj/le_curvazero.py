"""Lê os arquivos CurvaZero_AAAAMM.txt (SUSEP, curvas ANBIMA) e monta uma série mensal.
Para cada mês: parâmetros de Svensson das curvas PREFIXADOS e IPCA, taxas nominal e real e
inflação implícita (BEI) em 1, 3 e 5 anos (252, 756 e 1.260 dias úteis), recalculadas pelos
parâmetros e conferidas com a tabela de vértices do próprio arquivo.
Uso: python le_curvazero.py [pasta]  ->  ettj_mensal.csv"""
import sys, re, glob, os
import numpy as np, pandas as pd

def svensson(p, du):
    b1, b2, b3, b4, l1, l2 = p
    t = du / 252.0
    f1 = (1 - np.exp(-l1 * t)) / (l1 * t)
    f2 = f1 - np.exp(-l1 * t)
    f3 = (1 - np.exp(-l2 * t)) / (l2 * t) - np.exp(-l2 * t)
    return 100 * (b1 + b2 * f1 + b3 * f2 + b4 * f3)   # % a.a.

def num(s):
    s = s.strip().replace(',', '')
    return float(s) if s else np.nan

def le(arq):
    txt = open(arq, encoding='latin-1').read().splitlines()
    out = {}
    par, vert = {}, {}
    for ln in txt:
        c = ln.split('@')
        if c[0] == '0' and 'Referencia' in ln:
            out['data'] = pd.to_datetime(c[2].strip(), dayfirst=True)
        elif c[0] == '1' and c[1] in ('PREFIXADOS', 'IPCA'):
            par[c[1]] = [num(x) for x in c[2:8]]
        elif c[0] == '2' and len(c) >= 5 and re.match(r'^[\d,]+$', c[1].strip()):
            vert[int(num(c[1]))] = (num(c[2]), num(c[3]), num(c[4]))
    for du, rot in [(252, '1a'), (756, '3a'), (1260, '5a')]:
        nom = svensson(par['PREFIXADOS'], du) if 'PREFIXADOS' in par else np.nan
        real = svensson(par['IPCA'], du) if 'IPCA' in par else np.nan
        out[f'nominal_{rot}'] = nom
        out[f'real_{rot}'] = real
        out[f'bei_{rot}'] = 100 * ((1 + nom / 100) / (1 + real / 100) - 1)
        if du in vert:
            out[f'bei_{rot}_tabela'] = vert[du][2]
    return out

if __name__ == '__main__':
    pasta = sys.argv[1] if len(sys.argv) > 1 else '../dados_brutos/ettj'
    linhas = []
    for a in sorted(glob.glob(os.path.join(pasta, '*urva*ero_*.txt'))):
        try:
            linhas.append(le(a))
        except Exception as e:
            print('falhou', a, e)
    D = pd.DataFrame(linhas).sort_values('data').set_index('data')
    D.to_csv('ettj_mensal.csv')
    print(D.round(3).T.to_string())

"""Auction tables of the paper: Tables 4, 5 and 7 (table1.tex, table2.tex, table3.tex), in English and Portuguese.
Lê did_semanal_resultados.csv, did_semanal_descritivas.csv, resultados_apendice.csv e decomposicao_alternativa_sem_oferta.csv.
Usage (in 4_leiloes_did): python 15_tabelas_leiloes.py . ../paper/tables"""
import pandas as pd, sys, os
PKG = sys.argv[1] if len(sys.argv) > 1 else '.'
OUT = sys.argv[2] if len(sys.argv) > 2 else '../output/tables'
os.makedirs(OUT, exist_ok=True)
R = pd.read_csv(f'{PKG}/did_semanal_resultados.csv')
D = pd.read_csv(f'{PKG}/did_semanal_descritivas.csv', index_col=0)
A = pd.read_csv(f'{PKG}/resultados_apendice.csv')
B = pd.read_csv(f'{PKG}/decomposicao_alternativa_sem_oferta.csv')
def st(p): return '***' if p < .01 else '**' if p < .05 else '*' if p < .1 else ''
def g(mod, var):
    r = R[(R.modelo == mod) & (R.variavel == var)].iloc[0]; return r
def c(mod, var, d=2):
    r = g(mod, var); return f'${r.coef:.{d}f}${st(r.p)}', f'({r.ep:.{d}f})'
def n(mod, var): return f'{int(g(mod, var).N):,}'
def fmt(s, pt):
    if not pt: return s
    return s.replace('.', '{,}').replace(',}', ',}')  # decimal comma
def dec(s, pt):  # decimal comma inside numbers only
    if not pt: return s
    import re
    s = re.sub(r'(\d),(\d{3})', r'\1@\2', s)
    return re.sub(r'(\d)\.(\d)', r'\1{,}\2', s).replace('@', '.')
def line(lbl, cells): return lbl + ' & ' + ' & '.join(cells) + r' \\'

for pt in [False, True]:
    T = (lambda en, p: p) if pt else (lambda en, p: en)
    suf = '_pt' if pt else ''
    # ---------------- Table 1: descriptives
    L = [r'\begin{table}[!htbp]', r'\centering', r'\begin{threeparttable}',
         r'\caption{' + T('Auctions by bond class, January 2009 -- December 2026', 'Leilões por classe de título, janeiro de 2009 a dezembro de 2026') + '}',
         r'\label{tab:desc}', r'\footnotesize', r'\begin{tabular}{lccc}', r'\toprule',
         line('', [T('Fixed-rate', 'Prefixados'), 'NTN-B', 'LFT']), r'\midrule']
    rows = [('leiloes', T('Auctions', 'Leilões'), '{:,.0f}'), ('aceite', T('Acceptance rate (\\%)', 'Taxa de aceite (\\%)'), '{:.1f}'),
            ('parcial', T('Offer not fully sold (\\% of auctions)', 'Oferta não vendida integralmente (\\% dos leilões)'), '{:.1f}'),
            ('sem_venda', T('No sale (\\% of auctions)', 'Sem venda (\\% dos leilões)'), '{:.1f}'),
            ('oferta_mil', T('Amount offered, median (thousand bonds)', 'Quantidade ofertada, mediana (mil títulos)'), '{:,.0f}'),
            ('prazo', T('Maturity, median (years)', 'Prazo, mediana (anos)'), '{:.1f}'),
            ('premio', T('Cutoff minus secondary rate, mean (bp)', 'Corte menos secundário, média (p.b.)'), '{:.1f}'),
            ('premio_dp', T('\\quad standard deviation (bp)', '\\quad desvio-padrão (p.b.)'), '{:.1f}'),
            ('segunda', T('Second-round take-up, 2016--26 (\\%)', 'Exercício da 2ª volta, 2016--26 (\\%)'), '{:.1f}')]
    for k, lab, f in rows:
        L.append(line(lab, [dec(f.format(D.loc[cl, k]), pt) for cl in ['PRE', 'INF', 'LFT']]))
    L += [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}\footnotesize',
          r'\item ' + T('Notes: first-round sale auctions, 13 January 2009 to 1 December 2026 (899 weeks). Fixed-rate: LTN and NTN-F. Acceptance: amount sold as a percentage of the amount offered. Not fully sold: amount sold below the amount offered, including no sale. The cutoff-minus-secondary spread covers auctions with a sale and uses the yield implied by the previous business day\'s average traded price for the same LTN, NTN-F or NTN-B (Selic/BCB). For LFTs both rates are discounts relative to Selic.',
                        'Notas: leilões de venda, 1ª volta, de 13 de janeiro de 2009 a 1º de dezembro de 2026 (899 semanas). Prefixados: LTN e NTN-F. Aceite: quantidade vendida em percentual da ofertada. Não vendida integralmente: venda abaixo da oferta, inclusive sem venda. O spread entre o corte e o secundário cobre os leilões com venda e usa a taxa média dos negócios do mesmo título no dia útil anterior (Selic/BCB); para as LFTs, as duas taxas são deságios em relação à Selic.'),
          r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}']
    open(f'{OUT}/table1{suf}.tex', 'w').write('\n'.join(L))
    # ---------------- Table 2: main (revised: total effect without offer control is the baseline)
    cols = [('T1 aceite sem controle de oferta', 'b_x_PRE', 'b_x_INF', 2), ('R0 com controle de oferta', 'b_x_PRE', None, 2),
            ('T1s parcial', 'b_x_PRE', 'b_x_INF', 2), ('T1s sem_venda', 'b_x_PRE', 'b_x_INF', 2),
            ('T1 log_oferta sem controle de oferta', 'b_x_PRE', 'b_x_INF', 3)]
    def cc(mod, var, d):
        r = R[(R.modelo == mod) & (R.variavel == var)]
        if len(r) == 0: return ('', '')
        r = r.iloc[0]; return f'${r.coef:.{d}f}${st(r.p)}', f'({r.ep:.{d}f})'
    def inf_of(mod):  # INF coefficient for the with-control column comes from the T1 run
        return 'T1 aceite' if mod == 'R0 com controle de oferta' else mod
    L = [r'\begin{table}[!htbp]', r'\centering', r'\begin{threeparttable}',
         r'\caption{' + T('Sovereign risk and the placement of fixed-rate bonds', 'Risco soberano e colocação de prefixados') + '}',
         r'\label{tab:main}', r'\footnotesize\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{lccccc}', r'\toprule',
         line('', [T('Acceptance', 'Aceite'), T('Acceptance', 'Aceite'), T('Not fully sold', 'Não integral'), T('No sale', 'Sem venda'), T('Offer (log)', 'Oferta (log)')]),
         line('', ['(1)', '(2)', '(3)', '(4)', '(5)']), r'\midrule']
    a1 = [cc(m, v, d) for m, v, _, d in cols]
    a2 = [cc(inf_of(m), 'b_x_INF', d) for m, _, _, d in cols]
    for lab, cells in [(T(r'$\Delta$CDS $\times$ Fixed-rate', r'$\Delta$CDS $\times$ Prefixado'), a1), (r'$\Delta$CDS $\times$ NTN-B', a2)]:
        L.append(dec(line(lab, [x[0] for x in cells]), pt)); L.append(dec(line('', [x[1] for x in cells]), pt) + '[2pt]')
    L.append(r'\midrule')
    pv = [A[(A.modelo == f'igualdade PRE=INF {k}')].coef.iloc[0] for k in ['aceite', 'aceite com controle', 'parcial', 'sem_venda', 'log_oferta']]
    L.append(dec(line(T('$p$: Fixed-rate $=$ NTN-B', '$p$: Prefixado $=$ NTN-B'), [('$<0.001$' if x < 0.001 else f'{x:.3f}') for x in pv]), pt))
    L.append(line(T('Log offer control', 'Controle: log da oferta'), [T('No', 'Não'), T('Yes', 'Sim'), T('No', 'Não'), T('No', 'Não'), '--']))
    means = [g(m, v).media_y for m, v, _, _ in cols]
    L.append(dec(line(T('Mean of outcome', 'Média do desfecho'), [f'{x:.1f}' for x in means]), pt))
    L.append(dec(line(T('Auctions', 'Leilões'), [f'{int(g(m, v).N):,}' for m, v, _, _ in cols]), pt))
    L += [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}\footnotesize',
          r'\item ' + T(r'Notes: Eq.~\eqref{eq:did}. LFTs are the reference group. $\Delta$CDS is the change in the Brazilian five-year CDS spread over the five business days before the first auction of the week, common to all auctions of the week, in tens of bp (s.d.\ 15.7 bp). Outcomes in pp; column (5) in log points. Column (1) omits the offer control. Column (2) adds the log quantity offered, the outcome in column (5). Not fully sold: amount sold below the amount offered, including no sale. All columns include week, bond-class-by-year and maturity-bracket fixed effects. Standard errors clustered by week in parentheses. *** $p<0.01$, ** $p<0.05$, * $p<0.1$.',
                        r'Notas: equação~\eqref{eq:did}. As LFTs são o grupo de referência. $\Delta$CDS é a variação do CDS de 5 anos do Brasil nos cinco dias úteis anteriores ao primeiro leilão da semana, comum a todos os leilões da semana, em dezenas de p.b. (d.p.\ 15{,}7 p.b.). Desfechos em p.p.; coluna (5) em pontos de log. A coluna (1) omite o controle de oferta; a coluna (2) acrescenta o log da quantidade ofertada, desfecho da coluna (5). Não integral: venda abaixo da oferta, inclusive sem venda. Todas as colunas incluem efeitos fixos de semana, classe$\times$ano e faixa de prazo. Erros-padrão agrupados por semana entre parênteses. *** $p<0{,}01$, ** $p<0{,}05$, * $p<0{,}1$.'),
          r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}']
    open(f'{OUT}/table2{suf}.tex', 'w').write('\n'.join(L))
    # ---------------- Table 3: price, dealers, specifications
    L = [r'\begin{table}[!htbp]', r'\centering', r'\begin{threeparttable}',
         r'\caption{' + T('Placement margins and alternative specifications', 'Margens de colocação e especificações alternativas') + '}',
         r'\label{tab:place}', r'\footnotesize\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{>{\raggedright\arraybackslash}p{7.3cm}cccr}', r'\toprule',
         line('', [T('Fixed-rate', 'Prefixado'), 'NTN-B', T('Mean', 'Média'), T('Auctions', 'Leilões')]), r'\midrule',
         r'\multicolumn{5}{l}{\textit{' + T('A. Price and dealer outcomes', 'A. Preço e dealers') + '}}' + r' \\']
    def two(mod, lab, single=False, var='b_x_PRE'):
        a = c(mod, var); r = g(mod, var)
        if single: b = ('', '')
        else: b = c(mod, 'b_x_INF')
        mean = f'{r.media_y:.1f}'
        L.append(dec(line(lab, [a[0], b[0], mean, f'{int(r.N):,}']), pt)); L.append(dec(line('', [a[1], b[1], '', '']), pt) + '[1pt]')
    two('T2s premio', T('Cutoff minus previous-day secondary rate (bp)', 'Corte menos secundário na véspera (p.b.)'))
    two('T2s premio_liq', T('\\quad same, maturities with $\\geq$20 trades', '\\quad idem, vencimentos com $\\geq$20 negócios'))
    two('T2s cauda (só prefixados)', T('Cutoff minus average accepted rate (bp)$^a$', 'Corte menos taxa média aceita (p.b.)$^a$'), single=True, var='wbr')
    two('T2s segunda', T('Dealers\' second-round take-up, 2016--26 (\\%)', 'Exercício da 2ª volta, 2016--26 (\\%)'))
    two('T2s aceite | leilões com prêmio observado', T('Acceptance, auctions with a sale (pp)', 'Aceite, leilões com venda (p.p.)'))
    L.append(r'\midrule')
    L.append(r'\multicolumn{5}{l}{\textit{' + T('B. Acceptance (pp): timing of the CDS change', 'B. Aceite (p.p.): momento da variação do CDS') + '}}' + r' \\')
    for mod, var, lab in [('R0 principal', 'b_x_PRE', T('Weekly window, before first auction (baseline)', 'Janela semanal, antes do 1º leilão (principal)')),
                          ('T3s controle: CDS do 1º leilão da semana até a véspera', 'b_x_PRE', T(r'\quad + CDS change within the week$^b$', r'\quad + CDS dentro da semana$^b$')),
                          ('T3s controle: CDS do 1º leilão da semana até a véspera', 'n_x_PRE', T(r'\quad\quad coefficient on within-week change', r'\quad\quad coef.\ do CDS dentro da semana')),
                          ('T3s janela por leilão', 'a_x_PRE', T('Per-auction window, no main CDS term', 'Janela por leilão, sem termo principal')),
                          ('T3s janela por leilão + termo principal', 'a_x_PRE', T('Per-auction window, with main CDS term', 'Janela por leilão, com termo principal')),
                          ('T3s mesmo dia, janela semanal, EF data', 'sw_x_PRE', T('Same-day dates$^c$, date FE: weekly window', 'Mesmo dia$^c$, EF de data: janela semanal')),
                          ('T3s mesmo dia, janela por leilão, EF data', 'a_x_PRE', T(r'\quad same dates, date FE: per-auction window', r'\quad mesmas datas e EF: janela por leilão'))]:
        a = c(mod, var); r = g(mod, var)
        L.append(dec(line(lab, [a[0], '', f'{r.media_y:.1f}', f'{int(r.N):,}']), pt)); L.append(dec(line('', [a[1], '', '', '']), pt) + '[1pt]')
    nd = int(g('T3s', 'datas mesmo dia; fração que não é o 1º leilão da semana').coef); fr = g('T3s', 'datas mesmo dia; fração que não é o 1º leilão da semana').ep; cr = g('T3s', 'corr janela semanal x por leilão nas datas mesmo dia').coef
    L += [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}\footnotesize',
          r'\item ' + T(r'Notes: coefficients on $\Delta$CDS (tens of bp) interacted with the bond class, as in Table~\ref{tab:main}, column (1), without the offer control; LFTs are the reference group. Mean: all bond classes in the estimation sample. $^a$Fixed-rate auctions only (NTN-B auctions are uniform-price); year, maturity-bracket and bond fixed effects. $^b$Adds the CDS change from the day before the first auction of the week to the day before each auction, interacted with the bond class. $^c$' + f'{nd}' + r' dates on which LFTs and fixed-rate bonds were auctioned on the same day; on ' + f'{fr*100:.0f}' + r'\% of them the auction was not the first of the week, and the two windows have a correlation of ' + f'{cr:.2f}' + r'. FE: fixed effects. Standard errors clustered by week; by date in the same-day rows. *** $p<0.01$, ** $p<0.05$, * $p<0.1$.',
                        r'Notas: coeficientes de $\Delta$CDS (dezenas de p.b.) interagido com a classe do título, como na Tabela~\ref{tab:main}, coluna (1), sem controle de oferta; as LFTs são o grupo de referência. Média: todas as classes na amostra de estimação. $^a$Só prefixados (os leilões de NTN-B são de preço único); efeitos fixos de ano, faixa de prazo e título. $^b$Acrescenta a variação do CDS entre a véspera do primeiro leilão da semana e a véspera de cada leilão, interagida com a classe. $^c$' + f'{nd}' + r' datas em que LFTs e prefixados foram leiloados no mesmo dia; em ' + f'{fr*100:.0f}' + r'\% delas o leilão não foi o primeiro da semana, e as duas janelas têm correlação de ' + dec(f'{cr:.2f}', True) + r'. EF: efeitos fixos. Erros agrupados por semana; por data nas linhas do mesmo dia. *** $p<0{,}01$, ** $p<0{,}05$, * $p<0{,}1$.'),
          r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}']
    open(f'{OUT}/table3{suf}.tex', 'w').write('\n'.join(L))

# ---------------- Appendix tables (English only)
def ga(mod, var):
    return A[(A.modelo == mod) & (A.variavel == var)].iloc[0]
def cA(mod, var):
    r = ga(mod, var); return f'${r.coef:.2f}${st(r.p)} ({r.ep:.2f})'
L = [r'\begin{table}[!htbp]', r'\centering', r'\begin{threeparttable}',
     r'\caption{CDS change split into common and unexplained components (fixed-rate acceptance, pp per 10 bp)}',
     r'\label{tab:B1}', r'\small', r'\begin{tabular}{lcc}', r'\toprule', r' & 2009--2026 & 2013--2026 \\', r'\midrule']
for var, lab in [('i_x_PRE', r'Unexplained $\times$ Fixed-rate'), ('g_x_PRE', r'Common $\times$ Fixed-rate'),
                 ('i_x_INF', r'Unexplained $\times$ NTN-B'), ('g_x_INF', r'Common $\times$ NTN-B')]:
    L.append(line(lab, [cA('decomposto 2009-26', var), cA('decomposto 2013-26', var)]))
pa, pb = ga('decomposto 2009-26', 'p igualdade').coef, ga('decomposto 2013-26', 'p igualdade').coef
L.append(line(r'$p$-value: unexplained $=$ common (fixed-rate)', [f'{pa:.2f}', f'{pb:.2f}']))
ea, eb = ga('decomposto 2009-26', 'efeito por DP: não explicado; comum'), ga('decomposto 2013-26', 'efeito por DP: não explicado; comum')
L.append(line(r'Effect of one s.d.\ on fixed-rate: unexplained; common (pp)', [f'${ea.coef:.1f}$; ${ea.ep:.1f}$', f'${eb.coef:.1f}$; ${eb.ep:.1f}$']))
sa, sb = ga('decomposto 2009-26', 'DP semanal: não explicado; comum'), ga('decomposto 2013-26', 'DP semanal: não explicado; comum')
L.append(line(r'Weekly s.d.: unexplained; common (bp)', [f'{sa.coef:.1f}; {sa.ep:.1f}', f'{sb.coef:.1f}; {sb.ep:.1f}']))
L.append(line('Auctions', [f"{int(ga('decomposto 2009-26', 'i_x_PRE').N):,}", f"{int(ga('decomposto 2013-26', 'i_x_PRE').N):,}"]))
L += [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}\footnotesize',
      r'\item Notes: Eq.~(5) without the offer control, with $\Delta\mathit{CDS}_w$ replaced by its common and unexplained components, each interacted with the bond class; LFTs are the reference group. All regressions include week, bond-class-by-year and maturity-bracket fixed effects. Standard errors clustered by week in parentheses. *** $p<0.01$, ** $p<0.05$, * $p<0.1$.',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}']
pass  # earlier appendix table, not used in the paper
names = ['Baseline: MX, ZA, ID, TR', 'MX and ZA only', 'Baseline + Egypt (from 2011)',
         'First principal component of the four', 'Baseline + VIX (to Aug 2026)', 'VIX only (to Aug 2026)']
def cb(r, k, t):
    return f"${r[f'did_{k}{t}']:.2f}${st(r[f'did_{k}_p{t}'])} ({r[f'did_{k}_ep{t}']:.2f})"
L = [r'\begin{table}[!htbp]', r'\centering', r'\begin{threeparttable}',
     r'\caption{Choice of peers (fixed-rate acceptance, pp per 10 bp)}', r'\label{tab:B2}', r'\footnotesize\setlength{\tabcolsep}{3pt}',
     r'\begin{tabular}{lccccc}', r'\toprule',
     r' & & \multicolumn{2}{c}{2009--2026} & \multicolumn{2}{c}{2013--2026} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}',
     r' & Daily $R^2$ & Unexplained & Common & Unexplained & Common \\', r'\midrule']
for nm, (_, r) in zip(names, B.iterrows()):
    L.append(line(nm, [f'{r.r2_diario:.2f}', cb(r, 'idio', '_todos'), cb(r, 'comum', '_todos'), cb(r, 'idio', '_2013'), cb(r, 'comum', '_2013')]))
L += [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}\footnotesize',
      r'\item Notes: as Table~\ref{tab:B1}, with the common component estimated from the indicated peers (contemporaneous and one-day-lagged daily changes). MX: Mexico; ZA: South Africa; ID: Indonesia; TR: Turkey. When the VIX is the only measure of common risk, the risk shared by emerging markets ends up in the unexplained component. Egypt from 2011 onward (few quotes before). VIX rows end in August 2026, the end of the series used. Standard errors clustered by week in parentheses. *** $p<0.01$, ** $p<0.05$, * $p<0.1$.',
      r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}']
pass  # earlier appendix table, not used in the paper
print('ok')

# ---------------- Artigo longo: tabela do choque decomposto (português), especificação principal sem controle de oferta
import os as _os
if _os.path.exists(f'{PKG}/did_semanal_artigo.csv'):
    G = pd.read_csv(f'{PKG}/did_semanal_artigo.csv')
    cols = [('dep0 aceite', 2), ('dep0 com controle', 2), ('dep0 sem 2020', 2), ('dep0 desde 2013', 2), ('dep0 oferta', 3), ('dep0 placebo 5 dias seguintes', 2)]
    def gg(mod, var):
        r = G[(G.modelo == mod) & (G.variavel == var)].iloc[0]; return r
    L = [r'\begin{table}[!htbp]', r'\centering', r'\begin{threeparttable}',
         r'\caption{Leilões do Tesouro: choque de CDS decomposto em componentes comum e não explicado pelos pares}',
         r'\label{tab:did_dep}', r'\footnotesize\setlength{\tabcolsep}{3.5pt}', r'\begin{tabular}{lcccccc}', r'\toprule',
         r' & Aceite & Aceite & Aceite & Aceite & Oferta & Placebo \\',
         r' & & com controle & sem 2020 & desde 2013 & (log) & (aceite) \\',
         r' & (1) & (2) & (3) & (4) & (5) & (6) \\', r'\midrule']
    for var, lab in [('i_x_PRE', r'Não explicado $\times$ prefixado'), ('i_x_INF', r'Não explicado $\times$ NTN-B'),
                     ('g_x_PRE', r'Comum $\times$ prefixado'), ('g_x_INF', r'Comum $\times$ NTN-B')]:
        a = [gg(m, var) for m, _ in cols]
        L.append(dec(line(lab, [f'${r.coef:.{d}f}${st(r.p)}' for r, (_, d) in zip(a, cols)]), True))
        L.append(dec(line('', [f'({r.ep:.{d}f})' for r, (_, d) in zip(a, cols)]), True) + '[2pt]')
    L.append(r'\midrule')
    L.append(dec(line('Leilões', [f"{int(gg(m, 'i_x_PRE').N):,}" for m, _ in cols]), True))
    L += [r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}\footnotesize',
          r'\item Nota: equação~(\ref{eq:did}) com o choque de CDS dividido em componente comum (valor ajustado da regressão da variação diária do CDS brasileiro sobre as variações contemporâneas e defasadas dos CDS do México, da África do Sul, da Indonésia e da Turquia) e componente não explicado pelos pares (resíduo), ambos somados na janela semanal do choque e medidos em dezenas de pontos-base (desvios-padrão de 13{,}4 p.b. para o comum e de 9{,}1 p.b. para o não explicado). Todas as colunas incluem efeitos fixos de semana, de classe $\times$ ano e de faixa de prazo; só a coluna (2) controla pelo logaritmo da quantidade ofertada. Na coluna (6), os componentes são medidos nos cinco dias úteis seguintes ao último leilão da semana. Erros-padrão agrupados por semana entre parênteses. *** $p<0{,}01$; ** $p<0{,}05$; * $p<0{,}1$.',
          r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}']
    open(f'{OUT}/tabela_did_decomposto_pt.tex', 'w').write('\n'.join(L))
    print('tabela decomposta ok')

# ---------- Artigo longo: respostas por classe sem efeitos fixos de semana (português)
if _os.path.exists(f'{PKG}/niveis_por_classe.csv'):
    NV = pd.read_csv(f'{PKG}/niveis_por_classe.csv')
    def nvc(y, cl, d):
        r = NV[(NV.desfecho == y) & (NV.classe == cl)].iloc[0]
        return dec(f'${r.coef:.{d}f}$', True) + st(r.p), dec(f'({r.ep:.{d}f})', True)
    T = [r'\begin{table}[!htbp]', r'\centering', r'\begin{threeparttable}', r'\caption{Respostas por classe de título sem efeitos fixos de semana (por 10 p.b.)}', r'\label{tab:niveis}',
         r'\footnotesize', r'\begin{tabular}{lcc}', r'\toprule', r' & Aceite (p.p.) & Oferta (log) \\', r'\midrule']
    for cl, lab in [('PRE', r'$\Delta$CDS $\times$ prefixado'), ('INF', r'$\Delta$CDS $\times$ NTN-B'), ('LFT', r'$\Delta$CDS $\times$ LFT')]:
        a, b = nvc('aceite', cl, 2), nvc('log_oferta', cl, 3)
        T.append(f'{lab} & {a[0]} & {b[0]} ' + r'\\'); T.append(f' & {a[1]} & {b[1]} ' + r'\\[1pt]')
    T += [r'\midrule', r'Leilões & ' + f'{int(NV.N.iloc[0]):,}'.replace(',', '.') + ' & ' + f'{int(NV.N.iloc[0]):,}'.replace(',', '.') + r' \\', r'\bottomrule', r'\end{tabular}', r'\begin{tablenotes}\footnotesize',
          r'\item Nota: cada classe tem sua própria inclinação em relação à variação semanal do CDS; efeitos fixos de classe $\times$ ano e de faixa de prazo, sem efeitos fixos de semana. Os coeficientes incluem, portanto, as condições comuns a todas as classes na semana. Erros-padrão agrupados por semana entre parênteses. *** $p<0{,}01$; ** $p<0{,}05$; * $p<0{,}1$.',
          r'\end{tablenotes}', r'\end{threeparttable}', r'\end{table}']
    open(f'{OUT}/tabela_niveis_pt.tex', 'w').write('\n'.join(T)); print('tabela de níveis ok')

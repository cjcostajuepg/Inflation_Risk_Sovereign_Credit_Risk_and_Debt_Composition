"""Jogo do leilão com oferta ajustável (Seção 2.5 do artigo longo).
N dealers CARA (aversão individual rho = a*N) enviam curvas lineares y_i = b_i*tp; após os lances o Tesouro
escolhe q <= Qbar minimizando  tp(q)*q + psi/2*[(1-mu*q)^2*x + (D-q)^2*c],  tp(q) = q/B,  B = sum b_i.
Equilíbrio simétrico: z = b/b_c = (N-2e)/(N-e), e = B*K/(2+B*K), K = psi*(mu^2*x+c), B = z/(a*mu^2*x).
Verificações: (1) FOC do dealer em forma fechada (sympy); (2) estática comparativa numérica."""
import sympy as sp, numpy as np
from scipy.optimize import brentq
# ---------- (1) álgebra: FOC do dealer e regra do Tesouro
q, B, Bm, b, a, mu, x, c, D, psi, N, rho = sp.symbols('q B Bm b a mu x c D psi N rho', positive=True)
K = psi * (mu**2 * x + c)
qstar = sp.solve(sp.diff((q / B) * q + psi / 2 * ((1 - mu * q)**2 * x + (D - q)**2 * c), q), q)[0]
chk = lambda n, e, t: print(f'{n:55s}', 'OK' if sp.simplify(e - t) == 0 else 'FALHOU')
chk('q*(B) do Tesouro', qstar, psi * (mu * x + c * D) / (2 / B + K))
tp = (qstar / B).subs(B, b + Bm)
U = b * tp**2 - rho / 2 * mu**2 * x * (b * tp)**2              # y_i*tp - rho/2*mu^2*x*y_i^2, y_i = b*tp
foc = sp.diff(U, b)
# no simétrico b = B/N, Bm = B(N-1)/N; candidato z = (N-2e)/(N-e)
Bs = sp.symbols('Bs', positive=True)
e = Bs * K / (2 + Bs * K); z = (N - 2 * e) / (N - e)
cand = {b: Bs / N, Bm: Bs * (N - 1) / N, rho: z * N / (Bs * mu**2 * x)}   # rho implied by b = z*b_c, b_c = 1/(rho mu^2 x)
chk('FOC do dealer = 0 no equilíbrio simétrico', sp.simplify(foc.subs(cand)), 0)

# ---------- (2) equilíbrio numérico
def eq(xv, psiv, Dv=2.0, av=1.0, muv=1.0, cv=0.5, Nv=5):
    Kv = psiv * (muv**2 * xv + cv)
    def g(zz):
        Bv = zz / (av * muv**2 * xv); ee = Bv * Kv / (2 + Bv * Kv); return zz - (Nv - 2 * ee) / (Nv - ee)
    zz = brentq(g, 1e-6, 1.0); Bv = zz / (av * muv**2 * xv)
    qv = psiv * (muv * xv + cv * Dv) / (2 / Bv + Kv); tpv = qv / Bv
    walras = av * muv**2 * xv * qv                                 # prêmio competitivo para a mesma quantidade (secundário)
    cauda = tpv - walras                                           # = a mu^2 x q (1/z - 1): margem de shading
    return dict(z=zz, q=qv, tp=tpv, spread=cauda)
x0 = 1.0
print('\npsi   z      q*     dlog(aceite)/dx   d(spread)/dx   d(tp)/dx')
for psiv in [0.25, 1.0, 4.0, 16.0]:
    h = 1e-5; Q0 = eq(x0, psiv)['q']                                # oferta fixada com x0
    e0, e1 = eq(x0, psiv), eq(x0 + h, psiv)
    print(f'{psiv:5.2f} {e0["z"]:.3f} {e0["q"]:.3f}   {(np.log(e1["q"]) - np.log(e0["q"])) / h:12.4f}   '
          f'{(e1["spread"] - e0["spread"]) / h:12.5f}  {(e1["tp"] - e0["tp"]) / h:10.4f}')
print('\nPressão de financiamento D (psi=1):')
for Dv in [1.0, 2.0, 4.0, 8.0]:
    h = 1e-5; e0, e1 = eq(x0, 1.0, Dv), eq(x0 + h, 1.0, Dv)
    print(f'D={Dv:4.1f}  dlog(q)/dx {(np.log(e1["q"]) - np.log(e0["q"])) / h:8.4f}   dspread/dx {(e1["spread"] - e0["spread"]) / h:8.5f}  q {e0["q"]:.3f}')

# ---------- (3) robustez: monotonicidade em psi numa grade de parâmetros
import itertools
viol = {'z': 0, 'aceite': 0, 'spread': 0, 'spread>=0': 0}; tot = 0
for av, muv, cv, Dv, Nv, xv in itertools.product([0.5, 1, 2], [0.5, 1, 2], [0.1, 0.5, 2], [0.5, 2, 8], [2, 5, 20], [0.5, 1, 2]):
    prev = None
    for psiv in [0.1, 0.5, 2, 8, 32]:
        h = 1e-6 * xv
        e0, e1 = eq(xv, psiv, Dv, av, muv, cv, Nv), eq(xv + h, psiv, Dv, av, muv, cv, Nv)
        cur = (e0['z'], (np.log(e1['q']) - np.log(e0['q'])) / h, (e1['spread'] - e0['spread']) / h)
        viol['spread>=0'] += cur[2] < -1e-9; tot += 1
        if prev:
            viol['z'] += cur[0] > prev[0] + 1e-12; viol['aceite'] += cur[1] < prev[1] - 1e-9; viol['spread'] += cur[2] < prev[2] - 1e-9
        prev = cur
print(f'\nGrade: {tot} combinações (729 parametrizações x 5 valores de psi). Violações:', viol)

# ---------- (4) sinais na grade: parcela vendida em relação a x1 e a a; prêmio sobre o secundário (só D > D*)
n_int = n_ac_x = n_ac_a = n_sp_pos = 0; n_tr = n_tr_mono = 0; exc = []
for av, muv, cv, Dv, Nv, xv in itertools.product([0.5, 1, 2], [0.5, 1, 2], [0.1, 0.5, 2], [0.5, 2, 8], [2, 5, 20], [0.5, 1, 2]):
    prev_sp = None
    for psiv in [0.1, 0.5, 2, 8, 32]:
        Dstar = psiv / ((2 * av + psiv) * muv)
        h = 1e-6
        e0 = eq(xv, psiv, Dv, av, muv, cv, Nv)
        ex = eq(xv * (1 + h), psiv, Dv, av, muv, cv, Nv); ea = eq(xv, psiv, Dv, av * (1 + h), muv, cv, Nv)
        dac_x = (np.log(ex['q']) - np.log(e0['q'])) / (xv * h); dac_a = (np.log(ea['q']) - np.log(e0['q'])) / (av * h)
        dsp = (ex['spread'] - e0['spread']) / (xv * h)
        if Dv > Dstar:
            n_int += 1; n_ac_x += dac_x < 0; n_ac_a += dac_a < 0; n_sp_pos += dsp > 0
            if dac_x >= 0: exc.append((av, muv, cv, Dv, Nv, xv, psiv, round(Dstar, 3), round(dac_x, 5)))
            if prev_sp is not None:
                n_tr += 1; n_tr_mono += dsp >= prev_sp - 1e-9
            prev_sp = dsp
        else:
            prev_sp = None
print(f'\nCombinações com D > D*: {n_int}')
print(f'  parcela vendida cai com x1: {n_ac_x} ({100 * n_ac_x / n_int:.1f}%); exceções (a, mu, c, D, N, x, psi, D*, dlog/dx): {exc}')
print(f'  parcela vendida cai com a:  {n_ac_a} ({100 * n_ac_a / n_int:.1f}%)')
print(f'  prêmio sobre o secundário sobe com x1: {n_sp_pos} ({100 * n_sp_pos / n_int:.1f}%)')
print(f'  resposta do prêmio não decresce com psi: {n_tr_mono} de {n_tr} pares consecutivos ({100 * n_tr_mono / n_tr:.1f}%)')

r"""
Independent cross-checks of the paper results (audit, step 1).

Run from the repo root after the four paper_results scripts:
    .venv/bin/python audit/cross_checks.py

1. (1,1): exact vs seesaw expansions (relative errors eps^2, 2 eps^4, 4 eps^2/3).
2. Galois groups: Frobenius cycle types of the characteristic polynomial at an
   integer specialization (Dedekind), independent of src/galois_analysis.py.
   irreducible + transposition + (k-1)- or k-cycle  =>  S_k.
3. Exact Casas-Ibarra (3,2): masses of the full 5x5 matrix recomputed from the
   eigenvalues of M^dagger M (not with takagi_factorization_mp).
4. Heavy-mass splitting of the leading-order matrix: shift vs (m3-m2) and
   (m3-m2) cos 2 Re z.
5. Prototype mu -> e gamma: exact heavy-light mixing vs Theta = m_D M_R^{-1}
   (not in the library yet).
6. LO-accuracy / eta ratios read from the CSV outputs.
"""
import os
import random
import sys

import mpmath as mp
import numpy as np
import pandas as pd
import sympy as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "paper_results"))
import minimal_seesaw_32 as ms  # noqa: E402
from src.exact_seesaw_numeric import (  # noqa: E402
    casas_ibarra_exact_numeric,
    casas_ibarra_leading_order,
    required_precision,
    takagi_factorization_mp,
)

x = sp.symbols("x")


def section(title):
    print("\n== " + title)


def check_11():
    section("1. (1,1) expansions")
    with mp.workdps(50):
        for eps in [mp.mpf("1e-3"), mp.mpf("1e-2"), mp.mpf("0.1")]:
            m1 = (mp.sqrt(1 + 4 * eps**2) - 1) / 2
            th = mp.atan(2 * eps) / 2
            print("eps %-6g LO/eps^2 %.4f  NLO/eps^4 %.4f  theta/eps^2 %.4f" % (
                eps, abs(eps**2 / m1 - 1) / eps**2,
                abs((eps**2 - eps**4) / m1 - 1) / eps**4, abs(eps / th - 1) / eps**2))


def charpoly(n, m, seed, cp, degenerate=False):
    rng = random.Random(seed)
    mD = sp.Matrix(n, m, lambda i, j: rng.randint(-9, 9) + (sp.I * rng.randint(-9, 9) if cp else 0))
    MR = sp.eye(m) * 7 if degenerate else sp.diag(*[rng.randint(1, 30) for _ in range(m)])
    M = sp.zeros(n + m)
    M[:n, n:] = mD
    M[n:, :n] = mD.T
    M[n:, n:] = MR
    H = (M.H * M).expand() if cp else M
    return sp.Poly(H.charpoly(x).as_expr(), x)


def cycle_types(p, nprimes=300):
    disc = sp.discriminant(p)
    types = set()
    for q in list(sp.primerange(3, 10000))[:nprimes]:
        if disc % q == 0 or p.LC() % q == 0:
            continue
        f = sp.factor_list(p.as_expr(), modulus=q)[1]
        types.add(tuple(sorted(sp.degree(g, x) for g, e in f for _ in range(e))))
    return types


def is_symmetric_group(p):
    k = p.degree()
    fl = sp.factor_list(p.as_expr())[1]
    irr = len(fl) == 1 and fl[0][1] == 1
    t = cycle_types(p)
    trans = tuple([1] * (k - 2) + [2]) in t
    big = (tuple([1, k - 1]) in t) if k in (4, 6) else ((k,) in t)
    return k, irr and trans and big, t


def check_galois():
    section("2. Galois groups (Frobenius cycle types)")
    for n, m, cp in [(2, 2, False), (1, 3, False), (2, 3, False), (3, 3, False), (2, 3, True), (3, 3, True)]:
        k, sym, _ = is_symmetric_group(charpoly(n, m, 7, cp))
        print((n, m), "complex" if cp else "real", "degree", k, "S_k proven" if sym else "not shown")
    for n, m, cp in [(2, 2, False), (3, 3, False), (2, 2, True), (3, 3, True)]:
        k, sym, t = is_symmetric_group(charpoly(n, m, 11, cp, degenerate=True))
        print((n, m), "M_R = M 1,", "complex" if cp else "real", "S_k proven" if sym else
              "not S_k; cycle types " + str(sorted(t)))


def O_no(z):
    c, s = mp.cos(z), mp.sin(z)
    return mp.matrix([[0, c, -s], [0, s, c]])


def masses_independent(M):
    E = mp.eigh(M.H * M, eigvals_only=True)
    return sorted(mp.sqrt(abs(e)) for e in E)


def check_exact_ci():
    section("3. Exact Casas-Ibarra (3,2), NO, independent masses")
    d, U, _ = ms.inputs("normal")
    for logM in [0, 3, 8]:
        for y in [0, 4, 8]:
            M1 = mp.mpf(10) ** logM
            with mp.workdps(required_precision(d[1], 1.5 * float(M1), y) + 20):
                ex = casas_ibarra_exact_numeric(d, [M1, mp.mpf("1.5") * M1], O_no(mp.mpc(0.3, y)), U)
                s = masses_independent(ex["M"])
                errL = max(abs(s[1 + i] / mp.mpf(d[1 + i]) - 1) for i in range(2))
                errH = max(abs(s[3] / M1 - 1), abs(s[4] / (mp.mpf("1.5") * M1) - 1))
                N = ex["U"][0:3, 0:3]
                nn = mp.norm((mp.eye(3) - ex["eta"]) ** 2 - N * N.H)
                print("log10 M %d y %d: light %.1e heavy %.1e (1-eta)^2-NN^dag %.1e |eta| %.2e" % (
                    logM, y, errL, errH, nn, mp.norm(ex["eta"])))


def check_splitting():
    section("4. Heavy splitting of the LO matrix (NO, Re z = 0.3)")
    d, U, _ = ms.inputs("normal")
    print("m3-m2 = %.4e eV, (m3-m2) cos 0.6 = %.4e eV" % ((d[2] - d[1]) * 1e9, (d[2] - d[1]) * np.cos(0.6) * 1e9))
    for M1, y, delta in [(1, 0, 1e-15), (1, 6, 1e-15), (1, 0, 1e-4), (1, 6, 1e-4), (1e3, 3, 1e-16), (1e3, 3, 1e-5)]:
        with mp.workdps(60 + 4 * y):
            M1m = mp.mpf(M1)
            D = [M1m, M1m * (1 + mp.mpf(delta))]
            h = masses_independent(casas_ibarra_leading_order(d, D, O_no(mp.mpc(0.3, y)), U)["M"])[3:]
            print("M %-5g y %d delta %-6g: splitting shift %.4e eV, common shift %.3e eV" % (
                M1, y, delta, ((h[1] - h[0]) - (D[1] - D[0])) * 1e9, (h[0] - D[0]) * 1e9))


def G(xx):
    xx = mp.mpf(xx)
    return -(2 * xx**3 + 5 * xx**2 - xx) / (4 * (1 - xx) ** 3) - 3 * xx**3 / (2 * (1 - xx) ** 4) * mp.log(xx)


def check_meg():
    section("5. Prototype mu -> e gamma, exact vs first-order Theta (same matrix)")
    MW, alpha = 80.379, mp.mpf(1) / 137.036
    d, U, _ = ms.inputs("normal")
    for logM in [1, 2, 3]:
        for y in [4, 6, 8]:
            with mp.workdps(120):
                M1 = mp.mpf(10) ** logM
                D = [M1, mp.mpf("1.5") * M1]
                lo = casas_ibarra_leading_order(d, D, O_no(mp.mpc(0.3, y)), U)
                masses, Ut = takagi_factorization_mp(lo["M"])
                Th, Mh = Ut[0:3, 3:5], masses[3:]
                A_ex = sum(Th[0, i] * mp.conj(Th[1, i]) * G(Mh[i] ** 2 / MW**2) for i in range(2))
                Th1 = lo["m_D"] * mp.inverse(lo["M_R"])
                A_lo = sum(mp.conj(Th1[0, i]) * Th1[1, i] * G(D[i] ** 2 / MW**2) for i in range(2))
                pref = 3 * alpha / (32 * mp.pi)
                U2 = sum(abs(Th[a, i]) ** 2 for a in range(3) for i in range(2))
                print("log10 M %d y %d U2 %.2e Br %.2e rel. diff %.2e" % (
                    logM, y, U2, pref * abs(A_ex) ** 2, abs(A_lo) ** 2 / abs(A_ex) ** 2 - 1))


def check_csv():
    section("6. LO accuracy from CSV outputs")
    base = os.path.join(ROOT, "paper_results", "output")
    for o in ["no", "io"]:
        f = pd.read_csv(os.path.join(base, "lo_accuracy_%s.csv" % o))
        g = f[f.U2 > 1e-12]
        print(o, "lo_max/U2 %.2f-%.2f, eta/U2 %.2f-%.2f, max lo_max with eta<1e-3: %.2e" % (
            (g.lo_max / g.U2).min(), (g.lo_max / g.U2).max(), (g.eta_max / g.U2).min(),
            (g.eta_max / g.U2).max(), f[f.eta_max < 1e-3].lo_max.max()))


if __name__ == "__main__":
    check_11()
    check_galois()
    check_exact_ci()
    check_splitting()
    check_meg()
    check_csv()

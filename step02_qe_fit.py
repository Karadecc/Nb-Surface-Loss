"""Step 2 - Refit the published Q0(E) curves with the interacting-TLS model.

Model (Gorgichuk, Junginger & de Sousa, PR Applied 19, 024006 (2023), Eq. 5, one TLS species):
    1/Q(E) = A * < B(E_loc / E_c, xi) >_S + 1/Q_nonTLS
    B(x, xi) = (1 - 1/xi)/ln(xi) * ln( xi * sqrt((1 + (x/xi)^2) / (1 + x^2)) )
               + (1/xi) / sqrt(1 + (x/xi)^2)
where <.>_S is the |E|^2-weighted average over the cavity surface, A = 4 c g / eps0 is the
low-field TLS loss, E_c the saturation field and xi >= 1 the spectral-diffusion ratio
(xi = 1: non-interacting TLS, 1/Q ~ 1/sqrt(1 + (E/E_c)^2); xi >> 1: the logarithmic
interacting regime of Faoro & Ioffe).

Simplification: the CEA group integrates the COMSOL surface field of the TESLA cell. Here the
surface field is that of the pillbox end caps, E_loc = kappa * E_acc * J0(k r), with kappa = 2
(peak surface field / accelerating gradient of a TESLA cell). E_c is therefore only comparable
to the published values to within a factor ~2.

c is not an independent result: it is the fitted low-field amplitude A converted with the
g = 8.8 1/m obtained in step 1 from the same tables. The independent checks are the shape of
Q0(E) (E_c, xi) and the high-field plateau 1/Q_nonTLS. When the data only cover the
logarithmic regime (E_c << E << xi E_c), xi and E_c are degenerate and only xi * E_c is fixed.

Data: digitised from Fig. 1 of both papers (digitize_fig1.py). Fit range E <= 5 MV/m, before
the high-field Q drop. Weights: relative (fit of log Q).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.special import j0
from nbsurf import EPS0

KAPPA = 2.0
G_EFF = 8.8          # 1/m, step 1
u = np.linspace(0, 2.405, 400)               # k r over one end cap
w = j0(u)**2 * u                              # |E|^2 dS weight
w /= w.sum()
prof = j0(u)


def bracket(x, xi):
    x = np.asarray(x, float)
    return ((1 - 1 / xi) / np.log(xi) * np.log(xi * np.sqrt((1 + (x / xi)**2) / (1 + x**2)))
            + 1 / xi / np.sqrt(1 + (x / xi)**2))


def inv_q(E_MVm, A, xi, Ec, qn):
    Eloc = KAPPA * np.asarray(E_MVm)[:, None] * 1e6 * np.abs(prof)[None, :]
    return A * (bracket(Eloc / Ec, xi) * w).sum(1) + qn


def fit(E, Q):
    m = E <= 5
    E, Q = E[m], Q[m]

    def res(p):
        A, lxi, lEc, qn = 10**p[0], 1 + 10**p[1], 10**p[2], 10**p[3]
        return np.log(1 / inv_q(E, A, lxi, lEc, qn)) - np.log(Q)

    best = None
    for lxi0 in (0.5, 1.5, 2.5):
        for lEc0 in (2.5, 3.5, 4.5):
            r = least_squares(res, [np.log10(1 / Q.min()) - 0.3, lxi0, lEc0, -10.7],
                              bounds=([-13, -3, 0, -13], [-9, 4, 8, -9.5]))
            if best is None or r.cost < best.cost:
                best = r
    J = best.jac
    cov = np.linalg.pinv(J.T @ J) * (2 * best.cost / max(1, len(E) - 4))
    err = np.sqrt(np.diag(cov))
    p = best.x
    out = dict(A=10**p[0], xi=1 + 10**p[1], Ec=10**p[2], qn=10**p[3],
               dA=10**p[0] * np.log(10) * err[0], dEc=10**p[2] * np.log(10) * err[2],
               dqn=10**p[3] * np.log(10) * err[3], rms=np.sqrt(np.mean(best.fun**2)))
    out["c"] = out["A"] * EPS0 / (4 * G_EFF)
    return out


# published values (Table I of each paper): c, xi, E_c, 1/Q_nonTLS
published = {
    "apl2024_4h_baseline": (9.0e-24, 140, 2e4, 2.7e-11),
    "apl2024_4h_treated": (3.8e-24, 500, 9e2, 2.1e-11),
    "apl2024_10h_baseline": (4.8e-24, 40, 3e4, 2.5e-11),
    "apl2024_10h_treated": (1.6e-24, 750, 4e2, 1.7e-11),
    "arxiv2410_anneal_baseline": (1.6e-23, 200, 1.4e4, 3.4e-11),
    "arxiv2410_anneal_treated": (8.5e-25, 600, 2e3, 0.76e-11),
}
titles = {"apl2024_4h": "ALD Al₂O₃ + 650 °C 4 h (APL 2024)",
          "apl2024_10h": "ALD Al₂O₃ + 650 °C 10 h (APL 2024)",
          "arxiv2410_anneal": "650 °C 10 h, no ALD (arXiv 2410)"}

fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
results = {}
print(f"{'test':<27}{'c (C²/J)':>20}{'ξ':>16}{'E_c (V/m)':>20}{'1/Q_non-TLS':>22}{'rms':>7}")
for i, key in enumerate(titles):
    a = ax[0, i]
    for k, col in (("baseline", "#3B6D11"), ("treated", "#185FA5")):
        name = f"{key}_{k}"
        d = np.loadtxt(f"data/{name}.csv", delimiter=",", skiprows=1)
        E, Q = d[:, 0], d[:, 1]
        r = fit(E, Q)
        results[name] = r
        pc, pxi, pEc, pqn = published[name]
        print(f"{name:<27}{r['c']:9.2e} ({pc:7.1e}){r['xi']:7.0f} ({pxi:4.0f})"
              f"{r['Ec']:9.1e} ({pEc:6.0e}){r['qn']:10.2e} ({pqn:7.1e}){r['rms']:7.3f}")
        a.semilogx(E, Q, ".", color=col, ms=2.5, alpha=0.5)
        Ef = np.logspace(np.log10(E.min()), np.log10(5), 200)
        a.semilogx(Ef, 1 / inv_q(Ef, r["A"], r["xi"], r["Ec"], r["qn"]), color=col, lw=2,
                   label=f"{k}: ξ = {r['xi']:.0f}, E_c = {r['Ec']:.0e} V/m")
        a.axhline(1 / r["qn"], color=col, ls=":", lw=1)
    a.axvline(5, color="0.6", lw=0.8)
    a.set(xlabel="E_acc (MV/m)", ylabel="Q₀", title=titles[key])
    a.legend(fontsize=7.5, loc="upper left")

# bottom row: compare fitted and published parameters, and show what each parameter does
names = list(published)
short = ["EP", "ALD 4h", "EP", "ALD 10h", "EP", "anneal"]
x = np.arange(len(names))
for j, (key, lab, idx) in enumerate([("c", "c (C²/J)", 0), ("xi", "ξ (spectral diffusion)", 1),
                                    ("Ec", "E_c (V/m)", 2)]):
    a = ax[1, j]
    fitted = [results[n][key] for n in names]
    pub = [published[n][idx] for n in names]
    a.bar(x - 0.2, pub, 0.4, color="0.7", label="published (Table I)")
    a.bar(x + 0.2, fitted, 0.4, color=["#639922", "#378ADD"] * 3, label="this refit")
    a.set_yscale("log")
    a.set_xticks(x, short)
    for k in (1.5, 3.5):
        a.axvline(k, color="k", lw=0.5)
    a.set(ylabel=lab, title=f"({'def'[j]}) {lab.split(' (')[0]}: published vs refit")
    a.legend(fontsize=8)

fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/step02_qe_fit.png", dpi=150)
print("saved figures/step02_qe_fit.png")

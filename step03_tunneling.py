"""Step 3 - What a tunnel junction sees on annealed Nb: Dynes vs proximity-coupled N layer.

Point-contact tunneling (SIN junction, Au tip, oxide barrier) measures
    dI/dV(V) ∝ ∫ n(E) [-df(E + eV)/d(eV)] dE                   (Kalboussi et al. 2410, Eq. 1)
Two models for the density of states n(E), energies in units of the bulk gap Delta:
  * Dynes:     n(e) = Re[(e + iG) / sqrt((e + iG)^2 - 1)]
  * Proximity: thin normal layer (thickness d, interface resistance R_B) on bulk S,
    Gurevich & Kubo, PRB 96, 184515 (2017), Eq. (54) at the outer surface:
        n_N(e) = Re[(cosh t0 - i b e) / sqrt(1 - b^2 e^2 - 2 i b e cosh t0)],
        cosh t0 = e / sqrt(e^2 - 1)   (BCS Green function of S, e -> e + iG)
    b = beta = (4 e^2 / hbar) R_B N_N Delta d. The induced minigap e0 obeys
        beta = (1/e0) sqrt((1 - e0) / (1 + e0))                    (G&K Eq. 57)
    Simplification: the suppression of Delta on the S side (terms in alpha = N_N d / N_S xi_S)
    is neglected, which is reasonable for the alpha ~ 0.15 found on annealed Nb.

Units: the caption of Fig. 5 gives Delta and Gamma without units; they are read here as meV
(Delta ~ 1.5 meV for bulk Nb), and alpha, beta are dimensionless.

This script
  1. checks the numerical minigap against Eq. 57;
  2. recomputes the conductance curves for the parameter sets in the caption of Fig. 5 of
     arXiv:2410.06805 (Usadel fits of the annealed sample, Dynes fits of the reference);
  3. fits a synthetic proximity spectrum with the Dynes model, to see what "Delta" a Dynes fit
     reports when the surface really carries a normal layer;
  4. maps the zero-energy DOS n_N(0) (subgap states -> residual RF losses) vs beta and Gamma.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq, least_squares

KB_meV = 8.617333e-2      # meV/K
T_MEAS = 1.8              # K, as in the paper


def g_bcs(e):
    g = e / np.sqrt(e * e - 1 + 0j)
    return np.where(g.real < 0, -g, g)


def dos_dynes(E, D, G):
    return g_bcs((E + 1j * G) / D).real


def dos_prox(E, D, G, beta):
    e = (E + 1j * G) / D
    ch = g_bcs(e)
    den = np.sqrt(1 - beta**2 * e**2 - 2j * beta * e * ch)
    n = ((ch - 1j * beta * e) / den).real
    return np.abs(n)


def minigap_eq57(beta):
    return brentq(lambda x: np.sqrt((1 - x) / (1 + x)) / x - beta, 1e-9, 1 - 1e-12)


def conductance(V, dos, T=T_MEAS, **kw):
    """Normalised dI/dV of an SIN junction (V in mV, energies in meV)."""
    E = np.linspace(-8, 8, 6001)
    n = dos(E, **kw)
    kT = KB_meV * T
    out = []
    for v in np.atleast_1d(V):
        x = (E + v) / kT
        w = 1 / (4 * kT * np.cosh(x / 2)**2)
        out.append(np.trapezoid(n * w, E))
    return np.array(out)


# ---- 1. minigap check ------------------------------------------------------------------
print("minigap e0 = E_g / Delta: numeric (G = 1e-4) vs Eq. 57")
for b in (0.3, 1, 3, 10):
    e = np.linspace(0, 1.2, 24001)
    n = dos_prox(e, 1.0, 1e-4, b)
    print(f"   beta = {b:4}: {e[np.argmax(n > 0.05)]:.3f} vs {minigap_eq57(b):.3f}")

# ---- 2. Fig. 5 parameter sets ---------------------------------------------------------
usadel = [(0.64, 0.09, 0.094, 3.18), (0.8, 0.07, 0.15, 2.9), (1.01, 0.09, 0.2, 3.1),
          (1.13, 0.1, 0.2, 2.0), (1.35, 0.09, 0.15, 1.44), (1.05, 0.045, 0.13, 0.93),
          (1.28, 0.045, 0.15, 0.47)]          # Delta, Gamma (meV), alpha, beta
dynes_ref = [(1.08, 0.06), (1.26, 0.12), (1.42, 0.02), (1.47, 0.05), (1.51, 0.1),
             (1.55, 0.07), (1.53, 0.07)]       # Delta, Gamma (meV)
V = np.linspace(-4, 4, 401)

# ---- 3. Dynes fit of a proximity spectrum ----------------------------------------------
rng = np.random.default_rng(1)
fits = []
betas = np.array([0.3, 0.5, 1, 1.5, 2, 3, 4])
for b in betas:
    Vs = np.linspace(-3, 3, 241)
    y = conductance(Vs, dos_prox, D=1.45, G=0.05, beta=b)
    y = y + rng.normal(0, 0.01, y.size)

    def res(p):
        return conductance(Vs, dos_dynes, D=p[0], G=p[1]) * p[2] - y
    r = least_squares(res, [1.0, 0.05, 1.0], bounds=([0.05, 1e-4, 0.5], [2.5, 1.0, 1.5]))
    chi_d = np.sqrt(np.mean(r.fun**2))
    fits.append((b, r.x[0], r.x[1], chi_d, minigap_eq57(b) * 1.45))
    if b == 2:
        demo = (Vs, y, r.x)
print("Dynes fit of a proximity spectrum (true Delta = 1.45 meV, Gamma = 0.05 meV, 1 % noise):")
for b, D, G, chi, eg in fits:
    print(f"   beta = {b:3}: Dynes Delta = {D:.2f} meV (minigap {eg:.2f}), "
          f"Gamma = {G:.3f}, rms = {chi:.3f}")

# ---- figure -------------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(13, 10))
a = ax[0, 0]
E = np.linspace(0, 3, 3000)
a.plot(E, dos_dynes(E, 1.45, 0.05), "k", label="Dynes, Γ = 0.05 meV")
for b, c in ((0.5, "#378ADD"), (2, "#1D9E75"), (5, "#D85A30")):
    a.plot(E, dos_prox(E, 1.45, 0.01, b), color=c, label=f"N layer, β = {b}")
    a.axvline(minigap_eq57(b) * 1.45, color=c, ls=":", lw=0.8)
a.set(xlabel="E (meV)", ylabel="n(E) / N(0)", ylim=(0, 4),
      title="(a) DOS at the surface: Dynes vs proximity N layer\n(Δ = 1.45 meV; dotted: minigap from Eq. 57)")
a.legend(fontsize=8)

a = ax[0, 1]
for k, (D, G, al, b) in enumerate(usadel):
    a.plot(V, conductance(V, dos_prox, D=D, G=G, beta=b) + 0.5 * k, color="#1D9E75")
    a.text(3.3, 1 + 0.5 * k, f"β={b}", fontsize=7, va="bottom")
for k, (D, G) in enumerate(dynes_ref):
    a.plot(V, conductance(V, dos_dynes, D=D, G=G) + 0.5 * k, color="#993C1D", ls="--", lw=0.9)
a.set(xlabel="V (mV)", ylabel="dI/dV (normalised, offset)",
      title="(b) conductance at 1.8 K for the fit parameters of Fig. 5 (arXiv 2410)\n"
            "green: annealed (proximity), dashed red: reference (Dynes)")

a = ax[1, 0]
Vs, y, p = demo
a.plot(Vs, y, ".", color="#1D9E75", ms=3, label="proximity spectrum, β = 2 (+1 % noise)")
a.plot(Vs, conductance(Vs, dos_dynes, D=p[0], G=p[1]) * p[2], "k",
       label=f"best Dynes fit: Δ = {p[0]:.2f} meV, Γ = {p[1]:.2f} meV")
a.set(xlabel="V (mV)", ylabel="dI/dV (normalised)",
      title="(c) a Dynes fit of a proximity spectrum reports the minigap,\n"
            "not the bulk gap (true Δ = 1.45 meV)")
a.legend(fontsize=8)
ins = a.inset_axes([0.62, 0.12, 0.34, 0.34])
ins.plot(betas, [f[1] for f in fits], "ko", ms=4, label="Dynes Δ")
ins.plot(betas, [f[4] for f in fits], "-", color="#1D9E75", label="minigap")
ins.set_xlabel("β", fontsize=7); ins.set_ylabel("meV", fontsize=7)
ins.tick_params(labelsize=7); ins.legend(fontsize=6)

a = ax[1, 1]
bb = np.logspace(-2, 1, 200)
for G, c in ((0.01, "#185FA5"), (0.05, "#378ADD"), (0.1, "#85B7EB")):
    nN = G * (1 + bb * np.sqrt(1 + G**2)) / np.sqrt((1 + bb**2 * G**2) * (1 + G**2)
                                                     + 2 * bb * G**2 * np.sqrt(1 + G**2))
    a.loglog(bb, nN, color=c, label=f"Γ/Δ = {G}")
    a.axhline(G / np.sqrt(1 + G**2), color=c, ls=":", lw=0.8)
a.set(xlabel="β (interface resistance × N-layer thickness)", ylabel="n_N(0): subgap DOS at E = 0",
      title="(d) subgap states at the surface (G&K Eq. 61)\n"
            "dotted: bare Dynes n(0) = Γ/√(1+Γ²); they feed the residual RF resistance")
a.legend(fontsize=8)
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/step03_tunneling.png", dpi=150)
print("saved figures/step03_tunneling.png")

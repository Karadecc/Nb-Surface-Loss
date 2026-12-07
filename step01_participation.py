"""Step 1 - How big must the oxide loss tangent be to explain the low-field Q of a Nb cavity?

At low field, the quality factor of a bulk Nb cavity drops because two-level systems (TLS) in
the surface oxide absorb photons. The CEA group fits Q0(E) at 1.43-1.5 K with the interacting-
TLS model of Gorgichuk, Junginger & de Sousa (PR Applied 19, 024006 (2023)), whose low-field
limit is
    1/Q_TLS(E -> 0) = c * int_S |E|^2 dS / W,      W = (1/4) eps0 int_V |E|^2 dV
                    = (4 c / eps0) * g,           g = int_S |E|^2 dS / int_V |E|^2 dV  [1/m]
and they convert the fitted c into a loss tangent with
    tan(delta) = 4 c / (tanh(hf / 2kT) * eps_r * eps0 * d).                        (CEA)

This script
  1. checks the closed-form fields of a TM010 pillbox (G factor, energy balance, g = 2/L);
  2. backs out g from the six published fits (c, 1/Q_non-TLS, low-field Q read off Fig. 1):
     if the model is read correctly, g must be the same for every test of the same cavity shape;
  3. compares the CEA conversion with the textbook thin-layer participation. On a metal wall
     the field is normal, D is continuous, so inside a layer of permittivity eps_r the field is
     E / eps_r and the layer participation is p = g d / eps_r. Then
         1/Q_TLS = p tan(delta) tanh(hf/2kT)
         -> tan(delta) = 4 c eps_r / (tanh * eps0 * d)                           (screened)
     The two conversions differ by eps_r^2 (~900 for Nb2O5). The CEA form is what one gets if
     the field inside the oxide equals the vacuum field at the surface.

Data: Kalboussi et al., APL 124, 134001 (2024), doi:10.1063/5.0202214 [arXiv:2402.04137], Table I, Fig. 1;
      Kalboussi et al., PR Applied 23, 044023 (2025) [arXiv:2410.06805], Table I, Fig. 1. The low-field Q values are read
      off the figures by eye (+-5 %); everything else is copied from the tables. Oxide
      thicknesses: 5 / 10 nm as listed in the APL table; 6.5 nm (EP + HPR) and 4 nm (annealed)
      from the TEM images of arXiv 2410, which reproduce its published tan(delta) exactly.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from nbsurf import (pillbox_radius, pillbox_geometry_factor, pillbox_numeric, participation,
                    tls_factor, C0, EPS0)

f0 = 1.3e9
R = pillbox_radius(f0)
L = C0 / f0 / 2

# ---- 1. pillbox checks -------------------------------------------------------------------
num = pillbox_numeric(R, L)
G = pillbox_geometry_factor(R, L)
g_pill = num["int_E2_caps"] / num["int_E2_dV"]
print(f"pillbox at {f0 / 1e9:.1f} GHz: R = {R * 1e3:.1f} mm, L = {L * 1e3:.1f} mm")
print(f"   G = {G:.1f} Ohm analytic, {num['G']:.1f} Ohm numeric")
print(f"   electric / magnetic energy = {num['energy_balance']:.6f}")
print(f"   g = int_S E^2 / int_V E^2 = {g_pill:.2f} 1/m (2/L = {2 / L:.2f})")
print(f"   p(5 nm, eps 30) = {participation(5e-9, 30, L):.3e}")

# ---- 2. published fits ------------------------------------------------------------------
#        label, c [C^2/J], 1/Q_nonTLS, Q0 at lowest field (read), T [K], eps_r, d [nm],
#        tan delta as published, paper
tests = [
    ("EP (a)",          9.0e-24, 2.7e-11,  1.5e10, 1.5,  30,  5, 1.5e-3, "APL 2024"),
    ("ALD + 650°C 4 h", 3.8e-24, 2.1e-11, 2.75e10, 1.5,  10, 10, 7.7e-4, "APL 2024"),
    ("EP (b)",          4.8e-24, 2.5e-11,  2.3e10, 1.5,  30,  5, 6.9e-4, "APL 2024"),
    ("ALD + 650°C 10 h", 1.6e-24, 1.7e-11, 4.4e10, 1.5,  10, 10, 3.2e-4, "APL 2024"),
    ("EP + HPR",        1.6e-23, 3.4e-11,  1.0e10, 1.43, 30, 6.5, 1.7e-3, "arXiv 2410"),
    ("650°C 10 h + HPR", 8.5e-25, 0.76e-11, 9.2e10, 1.43, 30,  4, 1.5e-4, "arXiv 2410"),
]
print("\npublished fits:")
gs, tan_cea, tan_scr, inv_q_tls = [], [], [], []
for lab, c, qn, Q, T, er, d, tpub, ref in tests:
    q_tls = 1 / Q - qn
    g = EPS0 * q_tls / (4 * c)
    th = tls_factor(f0, T)
    t_cea = 4 * c / (th * er * EPS0 * d * 1e-9)
    t_scr = 4 * c * er / (th * EPS0 * d * 1e-9)
    gs.append(g); tan_cea.append(t_cea); tan_scr.append(t_scr); inv_q_tls.append(q_tls)
    print(f"   {lab:<17} 1/Q_TLS = {q_tls:.2e}  g = {g:5.2f} 1/m  tan(CEA) = {t_cea:.1e} "
          f"(published {tpub:.1e})  tan(screened) = {t_scr:.2f}")
gs = np.array(gs)
print(f"   g = {gs.mean():.1f} +- {gs.std():.1f} 1/m over the six tests "
      f"(pillbox of the same frequency: {g_pill:.1f} 1/m)")
print(f"   tanh(hf/2kT) at 1.43 K = {tls_factor(f0, 1.43):.4f}: thermal saturation x"
      f"{1 / tls_factor(f0, 1.43):.0f} compared with T -> 0")

# what loss tangent a 5 nm Nb2O5 layer would need, screened field, mK vs 1.43 K
t_need_mK = inv_q_tls[4] / (gs.mean() * 6.5e-9 / 30)
print(f"   screened 6.5 nm Nb2O5 would need tan(delta) = {t_need_mK:.2f} even with no thermal saturation "
      f"(Verjauw 2021, mK: 9.9e-3)")

# ---- figure ------------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(13, 10.5))
cols = {"Nb": "#B4B2A9", "Nb2O5": "#F0997B", "NbOx": "#FAC775", "Al2O3": "#85B7EB",
        "NbO": "#5DCAA5"}

# (a) the three surfaces seen by TEM / XPS
a = ax[0, 0]
stacks = [("EP + HPR\n(baseline)", [("Nb", 6, "Nb"), ("NbOx", 1.5, "NbOₓ"),
                                     ("Nb2O5", 5, "Nb₂O₅ ~5 nm")]),
          ("ALD Al₂O₃ +\n650 °C", [("Nb", 6, "Nb"), ("NbOx", 1.8, "NbO / Nb₂O"),
                                    ("Al2O3", 10, "Al₂O₃ 10 nm")]),
          ("650 °C 10 h,\nthen air + HPR", [("Nb", 6, "Nb"), ("NbO", 2, "NbO nano-\ncrystals"),
                                            ("Nb2O5", 2, "Nb₂O₅ (thin)")])]
for i, (title, st) in enumerate(stacks):
    x0, y = i * 1.3, 0
    for key, th, lab in st:
        a.add_patch(Rectangle((x0, y), 1, th, fc=cols[key], ec="k", lw=0.5))
        a.text(x0 + 0.5, y + th / 2, lab, ha="center", va="center", fontsize=8)
        y += th
    a.text(x0 + 0.5, 19.5, title, ha="center", va="bottom", fontsize=9)
a.set(xlim=(-0.15, 3.75), ylim=(0, 23.5))
a.axis("off")
a.set_title("(a) the surfaces behind the three treatments\n(TEM/XPS of Kalboussi et al.; Nb not to scale)")

# (b) thermal saturation of TLS
b = ax[0, 1]
T = np.logspace(-2, 0.6, 300)
b.loglog(T * 1e3, tls_factor(f0, T), "k")
b.axvline(1430, color="C3", ls="--", lw=1)
b.text(1430 * 0.92, 0.5, f"CEA tests, 1.43–1.5 K\ntanh ≈ {tls_factor(f0, 1.43):.3f}",
       ha="right", color="C3", fontsize=9)
b.axvline(20, color="C0", ls="--", lw=1)
b.text(22, 0.04, "dilution fridge\n(qubits, FNAL)", color="C0", fontsize=9)
b.set(xlabel="temperature (mK)", ylabel="tanh(hf / 2k_BT) at 1.3 GHz",
      title="(b) at 1.4 K the TLS are ~45× saturated thermally")

# (c) g from each published fit
cc = ax[1, 0]
labs = [t[0] for t in tests]
colors = ["#F0997B", "#85B7EB", "#F0997B", "#85B7EB", "#F0997B", "#5DCAA5"]
cc.bar(range(6), gs, color=colors)
cc.axhline(gs.mean(), color="k", lw=1)
cc.axhline(g_pill, color="k", ls=":", lw=1)
cc.text(5.4, g_pill + 0.3, f"pillbox 2/L = {g_pill:.1f}", ha="right", fontsize=8)
cc.text(5.4, gs.mean() + 0.3, f"mean {gs.mean():.1f} ± {gs.std():.1f}", ha="right", fontsize=8)
cc.set_xticks(range(6), labs, rotation=25, ha="right", fontsize=8)
cc.set(ylabel="g = ∫|E|²dS / ∫|E|²dV  (1/m)", ylim=(0, 20),
       title="(c) the six fits give the same surface-field factor g:\n"
             "c, 1/Q_non-TLS and the low-field Q are read consistently")

# (d) loss tangent: CEA conversion vs screened participation
d = ax[1, 1]
x = np.arange(6)
d.bar(x - 0.2, tan_cea, 0.4, color="C0", label="CEA conversion (field in oxide = surface field)")
d.bar(x + 0.2, tan_scr, 0.4, color="C3", label="screened normal field (E/ε_r in the oxide)")
d.axhspan(1e-3, 1e-2, color="0.85", zorder=0)
d.text(-0.45, 2.2e-3, "amorphous oxides, mK\n(Verjauw 2021, Martinis 2005)", fontsize=7.5)
d.set_yscale("log")
d.set_xticks(x, labs, rotation=25, ha="right", fontsize=8)
d.set(ylabel="tan δ at T → 0 implied by the fit", ylim=(5e-5, 50),
      title="(d) the two conversions differ by ε_r² (~900 for Nb₂O₅)")
d.legend(fontsize=8, loc="upper right")

fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/step01_participation.png", dpi=150)
print("saved figures/step01_participation.png")

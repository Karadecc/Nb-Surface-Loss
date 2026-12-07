# Nb-Surface-Loss

A short study of the surface losses of bulk niobium SRF cavities in the low-field (TLS) regime. It is built on the published results of the CEA Irfu group:

- Y. Kalboussi *et al.*, *Reducing two-level system dissipations in 3D superconducting Niobium resonators by atomic layer deposition and high temperature heat treatment*, Appl. Phys. Lett. 124, 134001 (2024), doi:10.1063/5.0202214, arXiv:2402.04137. Referred to below as APL 2024.
- Y. Kalboussi, I. Curci *et al.*, *Crystallinity in Niobium oxides: A pathway to mitigate Two-Level System Defects in Niobium 3D Resonator for quantum applications*, Phys. Rev. Applied 23, 044023 (2025), arXiv:2410.06805. Referred to below as arXiv 2410.

The goal is to understand these results quantitatively. It is not a new measurement: every number comes from the papers, and the scripts say where each one is taken from.

## Key results

| | |
|---|---|
| **Pillbox check** | Analytic TM010 fields reproduce G = 256.6 Ω and the energy balance (10⁻⁷). The thin-layer participation p = 2t/(ε_r L) matches the numerical integral. |
| **Surface-field factor** | Backing g = ∫\|E\|²dS / ∫\|E\|²dV out of the six published fits gives **g = 8.8 ± 0.6 m⁻¹** for every test. The fitted c, 1/Q_non-TLS and low-field Q are therefore read consistently. For comparison, a pillbox gives 17.3 m⁻¹. |
| **Loss-tangent conversion** | The published conversion c → tan δ is reproduced to ≤ 15 % (exactly for arXiv 2410 with the TEM oxide thicknesses, 6.5 and 4 nm). It assumes the field inside the oxide equals the surface field. With a screened normal field (E/ε_r, D continuous), the same data imply tan δ ≈ 0.6–1.5 for the EP baselines. That is ε_r² ≈ 900 times more, and unphysical for an amorphous oxide (see the open questions). |
| **Q₀(E) refit** | Six curves were digitised from the papers and refitted with the interacting-TLS model (Gorgichuk *et al.* 2023). The high-field plateau 1/Q_non-TLS agrees with the tables to ≤ 8 % and E_c to within a factor ~2; the low-field amplitude (converted to c with g from step 1, so not independent) to ≤ 17 %. In the logarithmic regime only ξ·E_c is fixed: for the annealed cavity ξ runs to the fit bound, but ξ·E_c = 1.9×10⁶ V/m vs 1.2×10⁶ published. |
| **Tunneling** | A Dynes fit of a proximity-layer spectrum returns the **minigap, not the bulk gap**: 1.2 → 0.3 meV for β = 0.3 → 4, with true Δ = 1.45 meV. This matches the Dynes "gaps" reported on the annealed sample (0.19–0.83 meV in Fig. 5, histogram centred at 0.9 meV against 1.45 meV on the reference). |

## Contents

| File | What it does |
|---|---|
| `nbsurf.py` | Pillbox TM010 fields, G factor, oxide participation, thermal TLS factor |
| `step01_participation.py` | Pillbox checks, g from the published fits, the two tan δ conversions |
| `digitize_fig1.py` | Colour-mask digitiser for Fig. 1 of both papers (calibrated on the tick marks) |
| `step02_qe_fit.py` | Refit of Q₀(E) with the interacting-TLS model, compared with Table I |
| `step03_tunneling.py` | SIN conductance, Dynes vs proximity DOS (Gurevich & Kubo 2017), Dynes-on-proximity bias, subgap DOS |
| `data/` | Digitised Q₀(E) points, as CSV |
| `figures/` | Output of each step |

## 1. How large must the oxide loss tangent be?

![step 1](figures/step01_participation.png)

At 1.43 K and 1.3 GHz, tanh(hf/2kT) ≈ 0.022: the TLS are already saturated about 45× by temperature alone (b). The interacting-TLS model gives, at low field, 1/Q_TLS = 4cg/ε₀.

Panel (c) uses this relation to extract g for each test. All six values agree, which confirms the reading of the model.

Converting c into a loss tangent then depends on the field inside the oxide. On a metal wall the field is normal, so inside a layer of permittivity ε_r it is E/ε_r. Panel (d) shows how much this changes the result.

## 2. Refitting Q₀(E)

![step 2](figures/step02_qe_fit.png)

The surface field is modelled with the pillbox end-cap profile, scaled to the TESLA ratio E_pk/E_acc = 2, rather than with the real COMSOL field map. This is why E_c is only comparable to the published values to within a factor ~2.

The fitted range stops at 5 MV/m, before the high-field Q drop. The low-field amplitude is converted to c with g from step 1, so the agreement on c is a consistency check, not an independent measurement; the shape (E_c, ξ) and the plateau are independent.

## 3. What a tunnel junction sees on annealed Nb

![step 3](figures/step03_tunneling.png)

On the annealed surface, the NbO nanocrystals act as a thin normal layer proximity-coupled to Nb. In that case:

- The DOS shows a minigap ε₀ < Δ, set by β (a).
- The parameter sets of Fig. 5 in arXiv 2410 give the conductance curves shown in (b).
- A Dynes fit locks onto the minigap and leaves systematic residuals (c).
- The subgap DOS at E = 0, which feeds the residual RF resistance, grows with β on top of the Dynes Γ (d).

The same proximity picture is used by Curci *et al.* (arXiv:2609.21865) for the minigap regions seen on electropolished Nb and attributed to hydrides, which low-temperature baking suppresses.

The S-side suppression of Δ (terms in α) is neglected. This is reasonable for the α ≈ 0.15 found on annealed Nb.

## Open questions

1. **Where do the TLS sit, given the field they see?** With a screened normal field, a 5 nm Nb₂O₅ layer cannot produce the measured 1/Q_TLS ≈ 2–7×10⁻¹¹ at 1.4–1.5 K unless tan δ ~ 1. Possible explanations include TLS located in the suboxide/metal interface rather than in the bulk of the oxide, a non-resonant (relaxation) contribution that is not suppressed by tanh at 1.4 K, or a different effective ε. Which picture does the group favour?
2. **Is NbO "less lossy" or simply "metallic"?** The tenfold gain after the 650 °C anneal goes together with a metallic NbO layer, seen in TEM and as a proximity effect in tunneling. A metallic layer removes dielectric volume, but it adds subgap states (step 3d). How do the two effects balance at mK, where the TLS are no longer thermally saturated?
3. **ALD Al₂O₃ after annealing.** Its tan δ (~3×10⁻⁴) is ten times lower than as-deposited ALD alumina. Can this be tracked against the OH content (densification 3.0 → 3.5 g/cm³), for example by TOF-SIMS?

## Usage

```bash
pip install numpy scipy matplotlib pillow
python step01_participation.py
# Fig. 1 images: pdfimages -png -f 4 -l 4 2402.04137.pdf a ; pdfimages -png -f 3 -l 3 2410.06805.pdf b
python digitize_fig1.py a-000.png b-000.png
python step02_qe_fit.py
python step03_tunneling.py
```

## Limits

- The geometry is a pillbox, not a TESLA cell, so absolute E_c and g are approximate.
- The digitised data carry a ~2–5 % uncertainty in Q.
- The proximity DOS is evaluated at the outer surface, without self-consistency on the S side.
- No new measurements: this repository re-analyses published data only.

## References

- N. Gorgichuk, T. Junginger, R. de Sousa, PR Applied 19, 024006 (2023), arXiv:2203.05054.
- A. Gurevich, T. Kubo, PRB 96, 184515 (2017), arXiv:1711.03077.
- J. Verjauw *et al.*, PR Applied 16, 014018 (2021).
- A. Romanenko, D. I. Schuster, PRL 119, 264801 (2017).
- R. C. Dynes, V. Narayanamurti, J. P. Garno, PRL 41, 1509 (1978).
- I. Curci *et al.*, *Tunneling Spectroscopy Study of Low Baked Bulk Niobium for Superconducting RF Cavity Applications*, arXiv:2609.21865.

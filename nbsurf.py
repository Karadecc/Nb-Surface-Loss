"""Surface losses of a superconducting niobium cavity: shared functions.

Toy cavity: a cylindrical pillbox (radius R, length L) in its TM010 mode, whose fields are
known in closed form:
    E_z(r)   = E0 J0(k r)
    H_phi(r) = (E0 / eta) J1(k r)      (90 degrees out of phase with E)
    k = j01 / R,  j01 = 2.405 (first zero of J0),  f0 = c j01 / (2 pi R)

Used for: the geometry factor G = omega mu0 int|H|^2 dV / int_S |H|^2 dS, the surface-field
factor g = int_S |E|^2 dS / int_V |E|^2 dV, and the participation of a thin oxide layer.

SI units throughout.
"""
import numpy as np
from scipy.special import j0, j1, jn_zeros

C0 = 299792458.0
MU0 = 4e-7 * np.pi
EPS0 = 1 / (MU0 * C0**2)
ETA0 = MU0 * C0
HBAR = 1.054571817e-34
KB = 1.380649e-23
J01 = jn_zeros(0, 1)[0]


def pillbox_radius(f0):
    return C0 * J01 / (2 * np.pi * f0)


def pillbox_geometry_factor(R, L):
    """Analytic G of the TM010 pillbox: G = eta0 j01 L / (2 (R + L))."""
    return ETA0 * J01 * L / (2 * (R + L))


def pillbox_numeric(R, L, n=4000):
    """Numerical energies and surface integrals of the TM010 mode (E0 = 1 V/m), to check the
    closed forms. Returns a dict."""
    k = J01 / R
    r = np.linspace(0, R, n)
    Ez2 = j0(k * r)**2
    H2 = (j1(k * r) / ETA0)**2
    w = 2 * np.pi * r
    int_E2_dV = L * np.trapezoid(Ez2 * w, r)
    int_H2_dV = L * np.trapezoid(H2 * w, r)
    int_E2_caps = 2 * np.trapezoid(Ez2 * w, r)                  # E normal to the two end caps
    int_H2_S = 2 * np.trapezoid(H2 * w, r) + 2 * np.pi * R * L * (j1(J01) / ETA0)**2
    omega = C0 * k
    G = omega * MU0 * int_H2_dV / int_H2_S
    return dict(int_E2_dV=int_E2_dV, int_H2_dV=int_H2_dV, int_E2_caps=int_E2_caps,
                int_H2_S=int_H2_S, G=G, energy_balance=EPS0 * int_E2_dV / (MU0 * int_H2_dV))


def participation(t, eps_r, L):
    """Electric participation of a thin dielectric layer (thickness t, relative permittivity
    eps_r) covering both end caps of a TM010 pillbox, where E is normal to the wall.
    D is continuous across the layer, so E_layer = E_vac / eps_r and the energy density in the
    layer is eps0 E_vac^2 / (2 eps_r). Integrating over the caps and dividing by the total
    electric energy gives p = 2 t / (eps_r L) (the J0^2 profiles cancel). Valid for t << L."""
    return 2 * t / (eps_r * L)


def tls_factor(f, T, n_over_nc=0.0, beta=0.5):
    """Resonant TLS loss suppression by temperature and by field (saturation)."""
    x = HBAR * 2 * np.pi * f / (2 * KB * np.asarray(T, float))
    return np.tanh(x) / (1 + n_over_nc)**beta

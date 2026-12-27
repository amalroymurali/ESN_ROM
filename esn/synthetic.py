"""Synthetic 10-mode low-RPM open-fan SPOD temporal signal generator.

Constructs a compact, dynamically closed chaotic + cyclostationary benchmark
combining:
  - Dual-timescale coupled Lorenz-63 chaotic turbulence (slow wake + fast
    tip/shear-layer broadband dynamics),
  - Blade-passing frequency (f_BPF) tonal harmonics (1x, 2x, 3x) with
    cyclostationary amplitude modulation (haystacking), and
  - Smooth spatial mixing + weak quadratic cross-mode coupling across N_u = 10
    SPOD temporal mode channels with a realistic modal energy hierarchy.
"""

from __future__ import annotations

import numpy as np


def _coupled_lorenz_rhs(state: np.ndarray, tau1: float, tau2: float, coup: float) -> np.ndarray:
    x1, y1, z1, x2, y2, z2 = state
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

    dx1 = tau1 * (sigma * (y1 - x1) + coup * (x2 - x1))
    dy1 = tau1 * (x1 * (rho - z1) - y1)
    dz1 = tau1 * (x1 * y1 - beta * z1)

    dx2 = tau2 * (sigma * (y2 - x2) + coup * (x1 - x2))
    dy2 = tau2 * (x2 * (rho - z2) - y2)
    dz2 = tau2 * (x2 * y2 - beta * z2)

    return np.array([dx1, dy1, dz1, dx2, dy2, dz2], dtype=np.float64)


def _rk4_step(state: np.ndarray, dt: float, tau1: float, tau2: float, coup: float) -> np.ndarray:
    k1 = _coupled_lorenz_rhs(state, tau1, tau2, coup)
    k2 = _coupled_lorenz_rhs(state + 0.5 * dt * k1, tau1, tau2, coup)
    k3 = _coupled_lorenz_rhs(state + 0.5 * dt * k2, tau1, tau2, coup)
    k4 = _coupled_lorenz_rhs(state + dt * k3, tau1, tau2, coup)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def generate_synthetic_openfan_spod(
    n_tot: int = 5000,
    n_u: int = 10,
    f_s: float = 10000.0,
    f_bpf: float = 300.0,
    n_harmonics: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a (n_tot, n_u) float64 synthetic low-RPM open-fan SPOD dataset."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / f_s

    # Dual chaotic timescales (slow wake ~160 Hz, faster shear turbulence ~480 Hz)
    tau1 = 120.0
    tau2 = 340.0
    coup = 0.65
    n_sub = 4
    dt_sub = dt / n_sub
    n_spinup = 2500

    state = np.array([1.2, -2.5, 22.0, -3.1, 4.2, 26.0], dtype=np.float64)
    for _ in range(n_spinup):
        for _ in range(n_sub):
            state = _rk4_step(state, dt_sub, tau1, tau2, coup)

    latent = np.empty((n_tot, 6), dtype=np.float64)
    for n in range(n_tot):
        latent[n] = state
        for _ in range(n_sub):
            state = _rk4_step(state, dt_sub, tau1, tau2, coup)

    # Standardize raw chaotic latent coordinates to O(1)
    latent = (latent - latent.mean(axis=0, keepdims=True)) / (
        latent.std(axis=0, keepdims=True) + 1e-12
    )

    t = np.arange(n_tot, dtype=np.float64) * dt
    omega_bpf = 2.0 * np.pi * f_bpf

    # Cyclostationary tonal harmonics modulated by slow chaotic wake state
    mod = 1.0 + 0.18 * latent[:, 0]
    tones = []
    for k in range(1, n_harmonics + 1):
        amp = 1.0 / (k**1.15)
        tones.append(amp * mod * np.cos(k * omega_bpf * t))
        tones.append(amp * mod * np.sin(k * omega_bpf * t))
    tones_arr = np.column_stack(tones)  # (n_tot, 2 * n_harmonics)

    # Weak quadratic cross-mode nonlinearities (triadic energy transfer proxy)
    quad = np.column_stack([
        latent[:, 0] * latent[:, 3],
        latent[:, 1] * latent[:, 4],
    ])

    # Assemble core 8-DOF closed basis [6 chaotic states + fundamental BPF cos/sin]
    # plus higher harmonics & quadratic mixing mapped onto N_u = 10 SPOD modes
    base_features = np.column_stack([latent, tones_arr, quad])  # (n_tot, 6 + 6 + 2 = 14)

    # Well-conditioned mixing matrix with SPOD-like modal energy decay
    mix = rng.normal(0.0, 1.0, size=(base_features.shape[1], n_u))
    # Guarantee strong direct observability of the 8 core dynamical states
    for idx in range(min(8, n_u)):
        mix[idx, idx] += 2.2
    # Normalize columns and apply SPOD modal energy hierarchy
    mix /= np.linalg.norm(mix, axis=0, keepdims=True) + 1e-12
    modal_scales = np.geomspace(1.0, 0.22, n_u)
    signals = (base_features @ mix) * modal_scales[None, :]

    return t, signals.astype(np.float64)

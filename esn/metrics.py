"""Aeroacoustic, spectral, correlation, and stability metrics for ESN ROMs."""

from __future__ import annotations

import numpy as np
from scipy import signal as sp_signal


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_vpt(y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.4) -> int:
    """Valid Prediction Time (in steps) before normalized L2 error exceeds threshold."""
    centered = y_true - np.mean(y_true, axis=0, keepdims=True)
    rms_norm = float(np.sqrt(np.mean(np.sum(centered**2, axis=-1)))) + 1e-12
    err = np.linalg.norm(y_true - y_pred, axis=-1) / rms_norm
    exceed = np.where(err > threshold)[0]
    return int(exceed[0]) if exceed.size > 0 else int(len(y_true))


def compute_welch_psd(y: np.ndarray, spectral_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-sided Welch PSD for each mode channel. Returns (freqs, psd[F, N_u])."""
    n_samples = y.shape[0]
    nperseg = min(int(spectral_cfg.get("nperseg", 256)), n_samples)
    noverlap = min(int(spectral_cfg.get("noverlap", nperseg // 2)), nperseg - 1)
    nfft = max(int(spectral_cfg.get("nfft", nperseg)), nperseg)

    freqs, pxx = sp_signal.welch(
        y,
        fs=float(spectral_cfg["f_s"]),
        window=spectral_cfg.get("window", "hann"),
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend=spectral_cfg.get("detrend", "constant"),
        scaling=spectral_cfg.get("scaling", "density"),
        axis=0,
    )
    return freqs, pxx


def compute_spectral_errors(
    y_val: np.ndarray, y_gen: np.ndarray, spectral_cfg: dict
) -> dict[str, float]:
    """Compute full-band integrated PSD errors (linear and dB) and BPF peak accuracy."""
    freqs, p_val = compute_welch_psd(y_val, spectral_cfg)
    _, p_gen = compute_welch_psd(y_gen, spectral_cfg)

    f_min = float(spectral_cfg.get("f_min", freqs[1] if len(freqs) > 1 else freqs[0]))
    f_max = float(spectral_cfg.get("f_max", freqs[-1]))
    floor = float(spectral_cfg.get("psd_floor", 1e-16))
    p_ref = float(spectral_cfg.get("p_ref", 1.0))

    mask = (freqs >= f_min - 1e-9) & (freqs <= f_max + 1e-9)
    f_band = freqs[mask]
    pv = np.maximum(p_val[mask], floor)
    pg = np.maximum(p_gen[mask], floor)

    pv_db = 10.0 * np.log10(pv / (p_ref**2))
    pg_db = 10.0 * np.log10(pg / (p_ref**2))

    # Trapezoidal integrals across [f_min, f_max], averaged over all N_u modes
    _trapz = np.trapezoid if hasattr(np, "trapezoid") else getattr(np, "trapz")
    e_psd_modes = _trapz(np.abs(pv - pg), f_band, axis=0)
    e_psd_db_modes = _trapz(np.abs(pv_db - pg_db), f_band, axis=0)

    e_psd = float(np.mean(e_psd_modes))
    e_psd_db = float(np.mean(e_psd_db_modes))
    bandwidth = float(f_band[-1] - f_band[0]) if len(f_band) > 1 else 1.0
    mean_psd_err_db = e_psd_db / max(bandwidth, 1e-12)

    # Tonal BPF peak accuracy on mode-averaged PSD in a +/- 120 Hz window around f_BPF
    f_bpf = float(spectral_cfg.get("f_BPF", 300.0))
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    bpf_mask = (freqs >= max(f_min, f_bpf - 120.0)) & (freqs <= f_bpf + 120.0)
    if np.any(bpf_mask):
        pv_avg_db = 10.0 * np.log10(np.maximum(np.mean(p_val[bpf_mask], axis=1), floor) / (p_ref**2))
        pg_avg_db = 10.0 * np.log10(np.maximum(np.mean(p_gen[bpf_mask], axis=1), floor) / (p_ref**2))
        idx_v = int(np.argmax(pv_avg_db))
        idx_g = int(np.argmax(pg_avg_db))
        bpf_level_err_db = float(abs(pv_avg_db[idx_v] - pg_avg_db[idx_g]))
        bpf_freq_err_bins = int(abs(idx_v - idx_g))
    else:
        bpf_level_err_db = float("nan")
        bpf_freq_err_bins = 0

    return {
        "E_PSD": e_psd,
        "E_PSD_dB": e_psd_db,
        "mean_psd_err_dB": mean_psd_err_db,
        "bpf_level_err_dB": bpf_level_err_db,
        "bpf_freq_err_bins": float(bpf_freq_err_bins),
        "df": df,
    }


def compute_correlation_error(y_val: np.ndarray, y_gen: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Relative Frobenius error of the N_u x N_u zero-lag correlation matrix."""
    c_val = np.corrcoef(y_val, rowvar=False)
    c_gen = np.corrcoef(y_gen, rowvar=False)
    c_val = np.nan_to_num(c_val, nan=0.0)
    c_gen = np.nan_to_num(c_gen, nan=0.0)
    frob_err = float(np.linalg.norm(c_val - c_gen, ord="fro") / (np.linalg.norm(c_val, ord="fro") + 1e-12))
    return frob_err, c_val, c_gen


def compute_extrapolation_stability(
    y_extrap_norm: np.ndarray,
    y_extrap_denorm: np.ndarray,
    spectral_cfg: dict,
    segment_len: int = 2000,
) -> dict[str, float]:
    """Evaluate boundedness, variance stationarity, and PSD drift on a long rollout."""
    max_rollout_sigma = float(np.max(np.abs(y_extrap_norm)))
    is_finite = bool(np.all(np.isfinite(y_extrap_norm)))

    seg = min(segment_len, y_extrap_denorm.shape[0] // 2)
    early = y_extrap_denorm[:seg]
    late = y_extrap_denorm[-seg:]

    var_early = float(np.mean(np.var(early, axis=0)))
    var_late = float(np.mean(np.var(late, axis=0)))
    var_drift = abs(var_late - var_early) / (var_early + 1e-12)

    drift_spec = compute_spectral_errors(early, late, spectral_cfg)
    return {
        "is_finite": float(is_finite),
        "max_rollout_sigma": max_rollout_sigma,
        "var_drift": float(var_drift),
        "psd_drift_dB": float(drift_spec["mean_psd_err_dB"]),
    }

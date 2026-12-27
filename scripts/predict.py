"""Evaluate best autonomous ESN on 1000-step validation and 10,000-step extrapolation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import yaml

from esn.model import LeakyESN
from esn.metrics import (
    compute_correlation_error,
    compute_extrapolation_stability,
    compute_rmse,
    compute_spectral_errors,
    compute_vpt,
)
from esn.plotting import (
    plot_correlation_comparison,
    plot_extrapolation_diagnostics,
    plot_psd_comparison,
    plot_raw_vs_pred,
)


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate autonomous ESN rollout and extrapolation")
    parser.add_argument("--data-config", default="configs/data_config.yaml")
    parser.add_argument("--spectral-config", default="configs/spectral_config.yaml")
    parser.add_argument("--predict-config", default="configs/predict_config.yaml")
    args = parser.parse_args()

    data_cfg = load_yaml(args.data_config)["data"]
    spec_cfg = load_yaml(args.spectral_config)["spectral"]
    pred_cfg = load_yaml(args.predict_config)["prediction"]

    proc_dir = Path(data_cfg["processed_dir"])
    out_dir = Path(pred_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    u_train_norm = np.load(proc_dir / "u_train_norm.npy")
    u_val_norm = np.load(proc_dir / "u_val_norm.npy")
    u_val_raw = np.load(proc_dir / "u_val_raw.npy")
    scaler = joblib.load(proc_dir / "train_scaler.joblib")

    n_wash = int(data_cfg["N_wash"])
    n_val = int(pred_cfg["N_val_rollout"])
    n_extrap = int(pred_cfg["N_extrap"])
    fs = float(spec_cfg["f_s"])

    esn = LeakyESN.load(pred_cfg["model_path"])
    u_warm = u_train_norm[-n_wash:]

    # 1. One-step validation RMSE
    u_1step_norm = esn.predict_one_step(u_warm, u_val_norm)
    rmse_1step = compute_rmse(u_val_norm, u_1step_norm)

    # 2. Purely autonomous 1000-step validation rollout (zero phase substitution)
    u_gen_norm = esn.rollout_from_warmup(u_warm, n_val)
    u_gen_raw = scaler.inverse_transform(u_gen_norm)
    rmse_val = compute_rmse(u_val_norm, u_gen_norm)
    vpt_steps = compute_vpt(u_val_norm, u_gen_norm, threshold=0.4)
    spec = compute_spectral_errors(u_val_raw, u_gen_raw, spec_cfg)
    corr_err, c_val, c_gen = compute_correlation_error(u_val_raw, u_gen_raw)

    # 3. Long-horizon 10,000-step autonomous extrapolation stability test
    u_extrap_norm = esn.rollout_from_warmup(u_warm, n_extrap)
    u_extrap_raw = scaler.inverse_transform(u_extrap_norm)
    stab = compute_extrapolation_stability(u_extrap_norm, u_extrap_raw, spec_cfg, segment_len=2000)

    np.save(out_dir / "val_generated_raw.npy", u_gen_raw)
    np.save(out_dir / "extrap_10k_raw.npy", u_extrap_raw)

    acc = pred_cfg["acceptance"]
    checks = {
        "psd_err_dB_pass": bool(spec["mean_psd_err_dB"] <= acc["max_psd_err_dB"]),
        "bpf_level_pass": bool(spec["bpf_level_err_dB"] <= acc["max_bpf_level_err_dB"]),
        "bpf_freq_pass": bool(spec["bpf_freq_err_bins"] <= acc["max_bpf_freq_err_bins"]),
        "corr_frob_pass": bool(corr_err <= acc["max_corr_frob_err"]),
        "bounded_10k_pass": bool(stab["max_rollout_sigma"] <= acc["max_rollout_sigma"]),
        "var_drift_pass": bool(stab["var_drift"] <= acc["max_var_drift"]),
        "psd_drift_pass": bool(stab["psd_drift_dB"] <= acc["max_psd_drift_dB"]),
    }

    summary = {
        "model_cfg": esn.cfg.__dict__,
        "rmse_1step_norm": rmse_1step,
        "rmse_val_norm": rmse_val,
        "vpt_steps": vpt_steps,
        "vpt_seconds": vpt_steps / fs,
        "spectral_1000": spec,
        "corr_frob_err": corr_err,
        "extrapolation_10000": stab,
        "acceptance_checks": checks,
        "all_passed": all(checks.values()),
    }
    (out_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Generate complete diagnostic plots
    modes = [0, 1, 4, 9]
    plot_raw_vs_pred(
        u_val_raw,
        u_gen_raw,
        fs=fs,
        modes=modes,
        save_path=str(out_dir / "final_raw_vs_pred.png"),
        title=f"Final autonomous ESN vs. validation (VPT={vpt_steps} steps = {vpt_steps/fs*1000:.1f} ms)",
    )
    plot_psd_comparison(
        u_val_raw,
        u_gen_raw,
        spec_cfg,
        modes=modes,
        save_path=str(out_dir / "final_psd_val_vs_gen.png"),
        title="Final Welch PSD: Validation (1000 steps) vs. Autonomous ESN (1000 steps)",
        metrics_note=(
            f"mean_PSD_err={spec['mean_psd_err_dB']:.2f} dB | E_PSD={spec['E_PSD']:.3e} | "
            f"BPF_err={spec['bpf_level_err_dB']:.2f} dB ({int(spec['bpf_freq_err_bins'])} bins)"
        ),
    )
    plot_correlation_comparison(
        c_val, c_gen, corr_err, save_path=str(out_dir / "final_correlation_matrix.png")
    )
    plot_extrapolation_diagnostics(
        u_val_raw,
        u_extrap_raw,
        spec_cfg,
        save_path=str(out_dir / "final_extrapolation_10k.png"),
        note=f"max_sigma={stab['max_rollout_sigma']:.2f}, var_drift={stab['var_drift']*100:.1f}%, psd_drift={stab['psd_drift_dB']:.2f} dB",
    )

    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

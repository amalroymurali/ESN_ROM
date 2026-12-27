"""Train stateful JAX float64 ESN with recycle validation and live spectral monitoring."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import glob
import os
from pathlib import Path
import shutil
import time
import joblib
import numpy as np
import yaml

from esn.model import ESNConfig, LeakyESN
from esn.metrics import (
    compute_correlation_error,
    compute_rmse,
    compute_spectral_errors,
    compute_vpt,
)
from esn.plotting import plot_psd_comparison, plot_raw_vs_pred, plot_training_progress


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def sample_trial_configs(model_cfg: dict, train_cfg: dict) -> list[dict]:
    """Build deterministic trial schedule starting with the BillBoard baseline."""
    base = model_cfg["baseline"]
    bounds = train_cfg["search_bounds"]
    n_trials = int(train_cfg.get("n_trials", 40))
    rng = np.random.default_rng(int(train_cfg.get("base_seed", 100)))

    trials = [
        {
            "n_r": int(model_cfg["N_r"]),
            "rho": float(base["rho"]),
            "alpha": float(base["alpha"]),
            "sigma_in": float(base["sigma_in"]),
            "beta": float(base["beta"]),
            "sigma_noise": float(base["sigma_noise"]),
            "seed": int(train_cfg.get("base_seed", 100)),
        }
    ]

    nr_choices = [int(x) for x in bounds["N_r"]]
    for idx in range(1, n_trials):
        n_r = int(nr_choices[idx % len(nr_choices)])
        rho = float(rng.uniform(bounds["rho"][0], bounds["rho"][1]))
        alpha = float(rng.uniform(bounds["alpha"][0], bounds["alpha"][1]))
        sigma_in = float(rng.uniform(bounds["sigma_in"][0], bounds["sigma_in"][1]))
        log_beta = float(rng.uniform(np.log10(bounds["beta"][0]), np.log10(bounds["beta"][1])))
        beta = float(10.0**log_beta)
        # Mix zero and log-uniform small training noise
        if idx % 5 == 0:
            sigma_noise = 0.0
        else:
            log_n = float(rng.uniform(np.log10(1e-4), np.log10(bounds["sigma_noise"][1])))
            sigma_noise = float(10.0**log_n)
        trials.append(
            {
                "n_r": n_r,
                "rho": rho,
                "alpha": alpha,
                "sigma_in": sigma_in,
                "beta": beta,
                "sigma_noise": sigma_noise,
                "seed": int(train_cfg.get("base_seed", 100)) + idx,
            }
        )
    return trials


def evaluate_recycle_windows(
    esn: LeakyESN,
    u_train_norm: np.ndarray,
    scaler,
    n_wash: int,
    k_win: int,
    l_rv: int,
    spec_cfg: dict,
    vpt_thr: float,
) -> dict[str, float]:
    """Closed-loop recycle validation across K_win windows inside the training split."""
    n_tr = len(u_train_norm)
    start_min = n_wash + 50
    start_max = n_tr - l_rv
    if start_max <= start_min:
        starts = [max(n_wash, n_tr - l_rv)]
    else:
        starts = np.linspace(start_min, start_max, k_win, dtype=int).tolist()

    psd_db_list, e_psd_list, vpt_list, max_sig_list = [], [], [], []
    for s in starts:
        u_warm = u_train_norm[s - n_wash : s]
        u_true_norm = u_train_norm[s : s + l_rv]
        u_gen_norm = esn.rollout_from_warmup(u_warm, l_rv)
        max_sig = float(np.max(np.abs(u_gen_norm)))
        max_sig_list.append(max_sig)

        if (not np.all(np.isfinite(u_gen_norm))) or max_sig > 25.0:
            psd_db_list.append(99.0)
            e_psd_list.append(1e6)
            vpt_list.append(0)
            continue

        u_true_raw = scaler.inverse_transform(u_true_norm)
        u_gen_raw = scaler.inverse_transform(u_gen_norm)
        spec = compute_spectral_errors(u_true_raw, u_gen_raw, spec_cfg)
        psd_db_list.append(spec["mean_psd_err_dB"])
        e_psd_list.append(spec["E_PSD"])
        vpt_list.append(compute_vpt(u_true_norm, u_gen_norm, threshold=vpt_thr))

    return {
        "rv_mean_psd_err_dB": float(np.mean(psd_db_list)),
        "rv_E_PSD": float(np.mean(e_psd_list)),
        "rv_vpt_steps": float(np.mean(vpt_list)),
        "rv_max_sigma": float(np.max(max_sig_list)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train autonomous JAX ESN with monitoring")
    parser.add_argument("--data-config", default="configs/data_config.yaml")
    parser.add_argument("--model-config", default="configs/model_config.yaml")
    parser.add_argument("--train-config", default="configs/train_config.yaml")
    parser.add_argument("--spectral-config", default="configs/spectral_config.yaml")
    args = parser.parse_args()

    data_cfg = load_yaml(args.data_config)["data"]
    model_cfg = load_yaml(args.model_config)["model"]
    train_cfg = load_yaml(args.train_config)["training"]
    spec_cfg = load_yaml(args.spectral_config)["spectral"]

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = Path(train_cfg["log_dir"]) / run_id
    model_dir = Path(train_cfg["model_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Archive all YAML configs in timestamped log directory
    if train_cfg.get("archive_configs", True):
        for cfg_file in glob.glob("configs/*.yaml"):
            shutil.copy(cfg_file, log_dir / Path(cfg_file).name)

    proc_dir = Path(data_cfg["processed_dir"])
    u_train_norm = np.load(proc_dir / "u_train_norm.npy")
    u_val_norm = np.load(proc_dir / "u_val_norm.npy")
    u_val_raw = np.load(proc_dir / "u_val_raw.npy")
    scaler = joblib.load(proc_dir / "train_scaler.joblib")

    n_u = int(data_cfg["N_u"])
    n_wash = int(data_cfg["N_wash"])
    n_val = int(data_cfg["N_val"])
    k_win = int(train_cfg["K_win"])
    l_rv = int(train_cfg["L_rv"])
    vpt_thr = float(train_cfg["vpt_threshold"])
    n_monitor = int(train_cfg["n_monitor_signal"])
    monitor_modes = [int(m) for m in train_cfg["monitor_modes"]]
    fs = float(spec_cfg["f_s"])

    trials = sample_trial_configs(model_cfg, train_cfg)
    metrics_path = log_dir / train_cfg["metrics_file"]
    fieldnames = [
        "trial",
        "N_r",
        "rho",
        "alpha",
        "sigma_in",
        "beta",
        "sigma_noise",
        "seed",
        "rmse_1step_train",
        "rmse_1step",
        "rmse_val",
        "vpt_steps",
        "rv_mean_psd_err_dB",
        "rv_max_sigma",
        "E_PSD",
        "E_PSD_dB",
        "mean_psd_err_dB",
        "bpf_level_err_dB",
        "bpf_freq_err_bins",
        "corr_frob_err",
        "max_abs_rollout",
        "elapsed_s",
    ]

    best_score = float("inf")
    best_row: dict | None = None
    best_model_path = model_dir / "esn_best.npz"
    all_rows: list[dict] = []

    print(f"=== Starting ESN training sweep: run_id={run_id}, trials={len(trials)} ===", flush=True)
    print(f"Logs & live monitoring plots: {log_dir}", flush=True)

    with open(metrics_path, "w", newline="") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
        writer.writeheader()
        csv_f.flush()

        for trial_idx, params in enumerate(trials, start=1):
            t0 = time.perf_counter()
            cfg = ESNConfig(
                n_u=n_u,
                n_r=params["n_r"],
                rho=params["rho"],
                alpha=params["alpha"],
                sigma_in=params["sigma_in"],
                p_conn=float(model_cfg["p_conn"]),
                b_in=float(model_cfg["b_in"]),
                readout_order=int(model_cfg["readout_order"]),
                beta=params["beta"],
                sigma_noise=params["sigma_noise"],
                seed=params["seed"],
            )
            esn = LeakyESN(cfg)
            fit_stats = esn.fit(u_train_norm, n_wash=n_wash)

            # Recycle validation inside training split (for model selection without test leakage)
            rv = evaluate_recycle_windows(
                esn, u_train_norm, scaler, n_wash, k_win, l_rv, spec_cfg, vpt_thr
            )

            # One-step teacher-forced validation RMSE + 1000-step autonomous rollout on held-out val
            u_warm_val = u_train_norm[-n_wash:]
            u_1step_val = esn.predict_one_step(u_warm_val, u_val_norm)
            rmse_1step = compute_rmse(u_val_norm, u_1step_val)

            u_gen_norm = esn.rollout_from_warmup(u_warm_val, n_val)
            max_abs = float(np.max(np.abs(u_gen_norm)))
            if (not np.all(np.isfinite(u_gen_norm))) or max_abs > 25.0:
                u_gen_raw = np.zeros_like(u_val_raw)
                rmse_val = float(min(max_abs, 1e3))
                vpt_steps = 0
                spec = {
                    "E_PSD": 1e6,
                    "E_PSD_dB": 1e6,
                    "mean_psd_err_dB": 99.0,
                    "bpf_level_err_dB": 99.0,
                    "bpf_freq_err_bins": 99.0,
                }
                corr_err = 1.0
            else:
                u_gen_raw = scaler.inverse_transform(u_gen_norm)
                rmse_val = compute_rmse(u_val_norm, u_gen_norm)
                vpt_steps = compute_vpt(u_val_norm, u_gen_norm, threshold=vpt_thr)
                spec = compute_spectral_errors(u_val_raw, u_gen_raw, spec_cfg)
                corr_err, _, _ = compute_correlation_error(u_val_raw, u_gen_raw)

            elapsed = time.perf_counter() - t0
            row = {
                "trial": trial_idx,
                "N_r": params["n_r"],
                "rho": round(params["rho"], 4),
                "alpha": round(params["alpha"], 4),
                "sigma_in": round(params["sigma_in"], 4),
                "beta": f"{params['beta']:.2e}",
                "sigma_noise": f"{params['sigma_noise']:.2e}",
                "seed": params["seed"],
                "rmse_1step_train": fit_stats["rmse_1step_train"],
                "rmse_1step": rmse_1step,
                "rmse_val": rmse_val,
                "vpt_steps": vpt_steps,
                "rv_mean_psd_err_dB": rv["rv_mean_psd_err_dB"],
                "rv_max_sigma": rv["rv_max_sigma"],
                "E_PSD": spec["E_PSD"],
                "E_PSD_dB": spec["E_PSD_dB"],
                "mean_psd_err_dB": spec["mean_psd_err_dB"],
                "bpf_level_err_dB": spec["bpf_level_err_dB"],
                "bpf_freq_err_bins": spec["bpf_freq_err_bins"],
                "corr_frob_err": corr_err,
                "max_abs_rollout": max_abs,
                "elapsed_s": round(elapsed, 2),
            }
            writer.writerow(row)
            csv_f.flush()
            all_rows.append(row)

            # Selection objective: recycle-validation closed-loop mean PSD error (dB) with boundedness filter
            bounded = rv["rv_max_sigma"] <= 5.0 and max_abs <= 5.0
            score = rv["rv_mean_psd_err_dB"] + (0.0 if bounded else 100.0)
            is_new_best = score < best_score
            if is_new_best:
                best_score = score
                best_row = row
                esn.save(str(best_model_path))
                esn.save(str(log_dir / "esn_best.npz"))

            tag = " *BEST*" if is_new_best else ""
            print(
                f"Trial {trial_idx:02d}/{len(trials)} | Nr={params['n_r']} rho={params['rho']:.2f} "
                f"alpha={params['alpha']:.2f} beta={params['beta']:.1e} noise={params['sigma_noise']:.1e} | "
                f"1step_RMSE={rmse_1step:.4f} VPT={vpt_steps:4d} "
                f"RV_PSD={rv['rv_mean_psd_err_dB']:.2f}dB Val_PSD={spec['mean_psd_err_dB']:.2f}dB "
                f"E_PSD={spec['E_PSD']:.3e} max_sig={max_abs:.2f} ({elapsed:.1f}s){tag}",
                flush=True,
            )

            # Monitoring checkpoint every n_monitor_signal trials or on new best
            if (trial_idx % n_monitor == 0) or is_new_best or (trial_idx == len(trials)):
                suffix = f"trial_{trial_idx:03d}" + ("_best" if is_new_best else "")
                note = (
                    f"Trial {trial_idx}: Nr={params['n_r']}, rho={params['rho']:.2f}, "
                    f"alpha={params['alpha']:.2f}, beta={params['beta']:.1e} | "
                    f"mean_PSD_err={spec['mean_psd_err_dB']:.2f} dB, E_PSD={spec['E_PSD']:.3e}, VPT={vpt_steps}"
                )
                if train_cfg.get("plot_raw_vs_pred", True) and max_abs <= 25.0:
                    plot_raw_vs_pred(
                        u_val_raw,
                        u_gen_raw,
                        fs=fs,
                        modes=monitor_modes,
                        save_path=str(log_dir / f"raw_vs_pred_{suffix}.png"),
                        title=f"Raw vs. autonomous ESN ({suffix})",
                    )
                if train_cfg.get("plot_val_vs_gen_psd", True) and max_abs <= 25.0:
                    plot_psd_comparison(
                        u_val_raw,
                        u_gen_raw,
                        spec_cfg,
                        modes=monitor_modes,
                        save_path=str(log_dir / f"psd_val_vs_gen_{suffix}.png"),
                        title=f"Welch PSD: Val vs. Generated ({suffix})",
                        metrics_note=note,
                    )
                plot_training_progress(all_rows, str(log_dir / "training_progress.png"))

    # Write pointer to latest run directory for downstream prediction/sync
    (Path(train_cfg["log_dir"]) / "latest_run.txt").write_text(str(log_dir) + "\n")
    print("\n=== Training sweep complete ===", flush=True)
    if best_row is not None:
        print(f"Best trial: {best_row}", flush=True)
        print(f"Best weights saved to: {best_model_path}", flush=True)


if __name__ == "__main__":
    main()

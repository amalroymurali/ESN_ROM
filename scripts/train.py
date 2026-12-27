"""Train stateful JAX float64 ESN: Stage 1 ridge sweep + Stage 2 1,000-frame JAX refinement."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import glob
from pathlib import Path
import shutil
import time
import joblib
import numpy as np
import yaml
import jax
import jax.numpy as jnp

from esn.model import ESNConfig, LeakyESN, _augment_state, _closed_loop_scan
from esn.metrics import (
    compute_correlation_error,
    compute_rmse,
    compute_spectral_errors,
    compute_vpt,
)
from esn.plotting import (
    TrainingGifRecorder,
    plot_psd_comparison,
    plot_raw_vs_pred,
    plot_training_progress,
)

jax.config.update("jax_enable_x64", True)


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def sample_trial_configs(model_cfg: dict, train_cfg: dict) -> list[dict]:
    """Build deterministic Stage 1 trial schedule starting with the BillBoard baseline."""
    base = model_cfg["baseline"]
    bounds = train_cfg["search_bounds"]
    n_trials = int(train_cfg.get("n_trials", 25))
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


def run_stage2_refinement_and_gif(
    esn: LeakyESN,
    u_train_norm: np.ndarray,
    u_val_norm: np.ndarray,
    u_val_raw: np.ndarray,
    scaler,
    n_wash: int,
    spec_cfg: dict,
    train_cfg: dict,
    log_dir: Path,
    best_model_path: Path,
) -> dict:
    """Run 1,000-step JAX Adam readout refinement and compile a 1,000-frame animated GIF."""
    s2 = train_cfg["stage2"]
    n_steps = int(s2.get("n_steps", 1000))
    lr_init = float(s2.get("lr", 1.0e-4))
    h_roll = int(s2.get("rollout_horizon", 32))
    n_win = int(s2.get("n_rollout_windows", 8))
    w_roll = float(s2.get("w_rollout", 0.5))
    w_spec = float(s2.get("w_spec", 0.05))
    clip_norm = float(s2.get("grad_clip_norm", 1.0))
    gif_fps = int(s2.get("gif_fps", 20))
    gif_name = str(s2.get("gif_filename", "training_evolution_1000frames.gif"))
    snap_every = int(s2.get("snapshot_every", 100))
    vpt_thr = float(train_cfg["vpt_threshold"])
    monitor_modes = [int(m) for m in train_cfg["monitor_modes"]]
    fs = float(spec_cfg["f_s"])
    n_val = len(u_val_norm)

    print(f"\n=== Stage 2: {n_steps}-step JAX readout refinement + {n_steps}-frame GIF ===", flush=True)

    # Precompute clean open-loop reservoir states on training split
    r_tr = esn.collect_states(u_train_norm[:-1])  # (N_tr - 1, N_r)
    phi_tr = _augment_state(r_tr[n_wash:], esn.cfg.readout_order)  # (T_eff, N_phi)
    y_tr = jnp.asarray(u_train_norm[n_wash + 1 :], dtype=jnp.float64)
    target_fft_log = jnp.log(jnp.abs(jnp.fft.rfft(y_tr, axis=0)) ** 2 + 1e-12)

    # Precompute initial reservoir states for n_win closed-loop training rollout windows
    win_starts = np.linspace(n_wash + 10, len(u_train_norm) - h_roll - 2, n_win, dtype=int)
    r0_wins = jnp.stack([r_tr[s - 1] for s in win_starts], axis=0)  # (n_win, N_r)
    u0_wins = jnp.asarray(np.stack([u_train_norm[s] for s in win_starts], axis=0), dtype=jnp.float64)
    y_wins = jnp.asarray(
        np.stack([u_train_norm[s + 1 : s + 1 + h_roll] for s in win_starts], axis=0),
        dtype=jnp.float64,
    )

    # Precompute warm-up state for validation evaluation (fixed reservoir => constant r_warm_val!)
    r_val_hist = esn.collect_states(u_train_norm[-n_wash:-1])
    r_warm_val = r_val_hist[-1]
    u_warm_last = jnp.asarray(u_train_norm[-1], dtype=jnp.float64)

    # Precompute teacher-forced validation features for instant 1-step RMSE
    u_val_all = np.vstack([u_train_norm[-n_wash:], u_val_norm[:-1]])
    r_val_all = esn.collect_states(u_val_all)
    phi_val_1step = _augment_state(r_val_all[n_wash - 1 :], esn.cfg.readout_order)
    y_val_jnp = jnp.asarray(u_val_norm, dtype=jnp.float64)

    w_in = esn.w_in
    w_res = esn.w_res
    alpha = float(esn.cfg.alpha)
    b_in = float(esn.cfg.b_in)
    order = int(esn.cfg.readout_order)
    beta_reg = float(esn.cfg.beta)
    w_out_ridge = esn.w_out

    def _single_rollout(r0, u0, w_out):
        _, u_seq = _closed_loop_scan(r0, u0, w_in, w_res, w_out, alpha, b_in, order, h_roll)
        return u_seq

    _batch_rollout = jax.vmap(_single_rollout, in_axes=(0, 0, None))

    def loss_fn(w_out):
        y_hat = phi_tr @ w_out.T
        loss_1step = jnp.mean((y_hat - y_tr) ** 2)

        pred_fft_log = jnp.log(jnp.abs(jnp.fft.rfft(y_hat, axis=0)) ** 2 + 1e-12)
        loss_spec = jnp.mean((pred_fft_log - target_fft_log) ** 2)

        u_roll = _batch_rollout(r0_wins, u0_wins, w_out)
        loss_roll = jnp.mean((u_roll - y_wins) ** 2)

        loss_reg = beta_reg * jnp.mean(w_out**2) + 1e-4 * jnp.mean((w_out - w_out_ridge) ** 2)
        return loss_1step + w_roll * loss_roll + w_spec * loss_spec + loss_reg

    @jax.jit
    def adam_step(w_out, m, v, step_idx, lr):
        loss_val, grad = jax.value_and_grad(loss_fn)(w_out)
        g_norm = jnp.linalg.norm(grad)
        scale = jnp.minimum(1.0, clip_norm / (g_norm + 1e-12))
        grad = grad * scale

        b1, b2, eps = 0.9, 0.999, 1e-8
        m_new = b1 * m + (1.0 - b1) * grad
        v_new = b2 * v + (1.0 - b2) * (grad * grad)
        m_hat = m_new / (1.0 - b1**step_idx)
        v_hat = v_new / (1.0 - b2**step_idx)
        w_new = w_out - lr * m_hat / (jnp.sqrt(v_hat) + eps)

        # Evaluate 1-step val RMSE and full 1000-step autonomous rollout inside JIT
        y_1step = phi_val_1step @ w_new.T
        rmse_1 = jnp.sqrt(jnp.mean((y_1step - y_val_jnp) ** 2))
        _, u_gen_val = _closed_loop_scan(
            r_warm_val, u_warm_last, w_in, w_res, w_new, alpha, b_in, order, n_val
        )
        return w_new, m_new, v_new, loss_val, rmse_1, u_gen_val

    w_out = w_out_ridge
    m = jnp.zeros_like(w_out)
    v = jnp.zeros_like(w_out)

    recorder = TrainingGifRecorder(
        y_val=u_val_raw, spectral_cfg=spec_cfg, total_frames=n_steps, fps=gif_fps, dpi=90
    )

    s2_csv_path = log_dir / "stage2_metrics.csv"
    s2_fields = [
        "step",
        "loss",
        "rmse_1step",
        "vpt_steps",
        "E_PSD",
        "E_PSD_dB",
        "mean_psd_err_dB",
        "bpf_level_err_dB",
        "max_abs_rollout",
    ]

    best_s2_psd_db = float("inf")
    best_s2_step = 0
    best_s2_w_out = w_out_ridge
    t_start = time.perf_counter()

    with open(s2_csv_path, "w", newline="") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=s2_fields)
        writer.writeheader()

        for step in range(1, n_steps + 1):
            # Cosine annealing learning rate
            lr = lr_init * 0.5 * (1.0 + np.cos(np.pi * (step - 1) / max(1, n_steps)))
            w_out, m, v, loss_val, rmse_1, u_gen_jnp = adam_step(
                w_out, m, v, jnp.float64(step), jnp.float64(lr)
            )
            u_gen_norm = np.asarray(u_gen_jnp, dtype=np.float64)
            max_abs = float(np.max(np.abs(u_gen_norm)))
            rmse_1_f = float(rmse_1)

            if (not np.all(np.isfinite(u_gen_norm))) or max_abs > 25.0:
                u_gen_raw = np.zeros_like(u_val_raw)
                vpt_steps = 0
                spec = {
                    "E_PSD": 1e6,
                    "E_PSD_dB": 1e6,
                    "mean_psd_err_dB": 40.0,
                    "bpf_level_err_dB": 40.0,
                }
            else:
                u_gen_raw = scaler.inverse_transform(u_gen_norm)
                vpt_steps = compute_vpt(u_val_norm, u_gen_norm, threshold=vpt_thr)
                spec = compute_spectral_errors(u_val_raw, u_gen_raw, spec_cfg)

            recorder.add_frame(
                step=step,
                y_gen_raw=u_gen_raw,
                mean_psd_err_db=spec["mean_psd_err_dB"],
                e_psd=spec["E_PSD"],
                rmse_1step=rmse_1_f,
                vpt_steps=vpt_steps,
            )

            writer.writerow(
                {
                    "step": step,
                    "loss": float(loss_val),
                    "rmse_1step": rmse_1_f,
                    "vpt_steps": vpt_steps,
                    "E_PSD": spec["E_PSD"],
                    "E_PSD_dB": spec["E_PSD_dB"],
                    "mean_psd_err_dB": spec["mean_psd_err_dB"],
                    "bpf_level_err_dB": spec["bpf_level_err_dB"],
                    "max_abs_rollout": max_abs,
                }
            )

            if max_abs <= 5.0 and spec["mean_psd_err_dB"] < best_s2_psd_db:
                best_s2_psd_db = spec["mean_psd_err_dB"]
                best_s2_step = step
                best_s2_w_out = w_out

            if (step % snap_every == 0) or step == 1 or step == n_steps:
                f_csv.flush()
                elapsed = time.perf_counter() - t_start
                print(
                    f"Stage2 {step:04d}/{n_steps} | loss={float(loss_val):.4e} "
                    f"1step_RMSE={rmse_1_f:.4f} VPT={vpt_steps:4d} "
                    f"Val_PSD={spec['mean_psd_err_dB']:.2f}dB (best={best_s2_psd_db:.2f}dB@{best_s2_step}) "
                    f"max_sig={max_abs:.2f} ({elapsed:.1f}s)",
                    flush=True,
                )
                if max_abs <= 25.0:
                    plot_raw_vs_pred(
                        u_val_raw,
                        u_gen_raw,
                        fs=fs,
                        modes=monitor_modes,
                        save_path=str(log_dir / f"stage2_raw_vs_pred_step_{step:04d}.png"),
                        title=f"Stage 2 refinement step {step:04d}/{n_steps}",
                    )
                    plot_psd_comparison(
                        u_val_raw,
                        u_gen_raw,
                        spec_cfg,
                        modes=monitor_modes,
                        save_path=str(log_dir / f"stage2_psd_step_{step:04d}.png"),
                        title=f"Stage 2 Welch PSD step {step:04d}/{n_steps}",
                        metrics_note=f"PSD err={spec['mean_psd_err_dB']:.2f} dB | E_PSD={spec['E_PSD']:.3e} | VPT={vpt_steps}",
                    )

    gif_path = log_dir / gif_name
    print(f"Compiling {n_steps}-frame animated GIF to {gif_path} ...", flush=True)
    n_saved = recorder.save(str(gif_path))
    gif_mb = gif_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Saved animated GIF: {gif_path} ({n_saved} frames, {gif_mb:.2f} MB)", flush=True)

    # Copy GIF into models/prediction_outputs for easy retrieval
    pred_out_dir = best_model_path.parent / "prediction_outputs"
    pred_out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(gif_path, pred_out_dir / gif_name)

    # Only replace esn_best.npz if Stage 2 produced a valid bounded refinement
    if best_s2_step > 0:
        esn.w_out = best_s2_w_out
        esn.save(str(best_model_path))
        esn.save(str(log_dir / "esn_best.npz"))
    return {
        "best_step": best_s2_step,
        "best_val_psd_err_dB": best_s2_psd_db,
        "gif_path": str(gif_path),
        "gif_frames": n_saved,
        "gif_size_mb": round(gif_mb, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train autonomous JAX ESN with monitoring & GIF")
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
    best_esn: LeakyESN | None = None
    best_model_path = model_dir / "esn_best.npz"
    all_rows: list[dict] = []

    print(f"=== Stage 1: ESN ridge recycle-validation sweep: run_id={run_id}, trials={len(trials)} ===", flush=True)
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

            rv = evaluate_recycle_windows(
                esn, u_train_norm, scaler, n_wash, k_win, l_rv, spec_cfg, vpt_thr
            )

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

            bounded = rv["rv_max_sigma"] <= 5.0 and max_abs <= 5.0
            score = rv["rv_mean_psd_err_dB"] + (0.0 if bounded else 100.0)
            is_new_best = score < best_score
            if is_new_best:
                best_score = score
                best_row = row
                best_esn = esn
                esn.save(str(best_model_path))
                esn.save(str(log_dir / "esn_stage1_best.npz"))

            tag = " *BEST*" if is_new_best else ""
            print(
                f"Trial {trial_idx:02d}/{len(trials)} | Nr={params['n_r']} rho={params['rho']:.2f} "
                f"alpha={params['alpha']:.2f} beta={params['beta']:.1e} noise={params['sigma_noise']:.1e} | "
                f"1step_RMSE={rmse_1step:.4f} VPT={vpt_steps:4d} "
                f"RV_PSD={rv['rv_mean_psd_err_dB']:.2f}dB Val_PSD={spec['mean_psd_err_dB']:.2f}dB "
                f"E_PSD={spec['E_PSD']:.3e} max_sig={max_abs:.2f} ({elapsed:.1f}s){tag}",
                flush=True,
            )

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

    if train_cfg.get("stage2_jax_refinement", False) and best_esn is not None:
        s2_info = run_stage2_refinement_and_gif(
            esn=best_esn,
            u_train_norm=u_train_norm,
            u_val_norm=u_val_norm,
            u_val_raw=u_val_raw,
            scaler=scaler,
            n_wash=n_wash,
            spec_cfg=spec_cfg,
            train_cfg=train_cfg,
            log_dir=log_dir,
            best_model_path=best_model_path,
        )
        print(f"Stage 2 summary: {s2_info}", flush=True)

    (Path(train_cfg["log_dir"]) / "latest_run.txt").write_text(str(log_dir) + "\n")
    print("\n=== Training complete ===", flush=True)
    if best_row is not None:
        print(f"Best Stage 1 trial: {best_row}", flush=True)
        print(f"Best weights saved to: {best_model_path}", flush=True)


if __name__ == "__main__":
    main()

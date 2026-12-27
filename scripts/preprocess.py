"""Preprocess (or generate) the 10-mode open-fan SPOD dataset and baseline diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np
import yaml
from sklearn.preprocessing import StandardScaler

from esn.synthetic import generate_synthetic_openfan_spod
from esn.plotting import plot_raw_vs_pred, plot_psd_comparison


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate/preprocess 10-mode SPOD data")
    parser.add_argument("--data-config", default="configs/data_config.yaml")
    parser.add_argument("--spectral-config", default="configs/spectral_config.yaml")
    args = parser.parse_args()

    data_cfg = load_yaml(args.data_config)["data"]
    spec_cfg = load_yaml(args.spectral_config)["spectral"]

    raw_path = Path(data_cfg["raw_path"])
    proc_dir = Path(data_cfg["processed_dir"])
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    syn = data_cfg["synthetic"]
    t, signals = generate_synthetic_openfan_spod(
        n_tot=int(data_cfg["N_tot"]),
        n_u=int(data_cfg["N_u"]),
        f_s=float(syn["f_s"]),
        f_bpf=float(syn["f_BPF"]),
        n_harmonics=int(syn["N_harmonics"]),
        seed=int(data_cfg["seed"]),
    )

    np.save(raw_path, signals)
    size_kb = raw_path.stat().st_size / 1024.0
    print(f"Saved raw synthetic SPOD data to {raw_path} (shape={signals.shape}, dtype={signals.dtype}, size={size_kb:.1f} KB)")

    n_tr = int(data_cfg["N_tr"])
    n_val = int(data_cfg["N_val"])
    u_train_raw = signals[:n_tr]
    u_val_raw = signals[n_tr : n_tr + n_val]

    # Fit StandardScaler strictly on training split (no validation leakage)
    scaler = StandardScaler()
    u_train_norm = scaler.fit_transform(u_train_raw)
    u_val_norm = scaler.transform(u_val_raw)

    np.save(proc_dir / "u_train_norm.npy", u_train_norm.astype(np.float64))
    np.save(proc_dir / "u_val_norm.npy", u_val_norm.astype(np.float64))
    np.save(proc_dir / "u_train_raw.npy", u_train_raw.astype(np.float64))
    np.save(proc_dir / "u_val_raw.npy", u_val_raw.astype(np.float64))
    joblib.dump(scaler, proc_dir / "train_scaler.joblib")

    print(f"Train split: {u_train_norm.shape} (mean={u_train_norm.mean():.2e}, std={u_train_norm.std():.4f})")
    print(f"Val split:   {u_val_norm.shape} (mean={u_val_norm.mean():.2e}, std={u_val_norm.std():.4f})")

    # Baseline diagnostic plots (comparing first 1000 vs last 1000 train vs val PSD for stationarity check)
    plot_psd_comparison(
        u_val_raw,
        u_train_raw[-n_val:],
        spec_cfg,
        modes=[0, 1, 4, 9],
        save_path=str(proc_dir / "baseline_stationarity_psd.png"),
        title="Baseline dataset stationarity check: Val (1000) vs. Train tail (1000)",
    )
    print(f"Saved baseline stationarity PSD plot to {proc_dir / 'baseline_stationarity_psd.png'}")


if __name__ == "__main__":
    main()

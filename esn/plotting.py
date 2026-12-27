"""Diagnostic and monitoring plotting utilities for open-fan SPOD ESN."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .metrics import compute_welch_psd


def plot_raw_vs_pred(
    y_val: np.ndarray,
    y_pred: np.ndarray,
    fs: float,
    modes: list[int],
    save_path: str,
    title: str = "Validation vs. autonomous ESN prediction",
) -> None:
    t = np.arange(y_val.shape[0], dtype=np.float64) / fs
    n_plots = len(modes)
    fig, axes = plt.subplots(n_plots, 1, figsize=(11, 2.4 * n_plots), sharex=True)
    if n_plots == 1:
        axes = [axes]

    for ax, m in zip(axes, modes):
        ax.plot(t, y_val[:, m], color="#1f4e79", lw=1.1, label="Validation (raw)")
        ax.plot(t, y_pred[:, m], color="#d95f02", lw=1.0, ls="--", alpha=0.9, label="ESN autonomous")
        ax.set_ylabel(f"Mode {m + 1}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Time [s]")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_psd_comparison(
    y_val: np.ndarray,
    y_gen: np.ndarray,
    spectral_cfg: dict,
    modes: list[int],
    save_path: str,
    title: str = "Welch PSD: validation vs. autonomous ESN (1000 steps)",
    metrics_note: str = "",
) -> None:
    freqs, p_val = compute_welch_psd(y_val, spectral_cfg)
    _, p_gen = compute_welch_psd(y_gen, spectral_cfg)

    floor = float(spectral_cfg.get("psd_floor", 1e-16))
    p_ref = float(spectral_cfg.get("p_ref", 1.0))
    f_min = float(spectral_cfg.get("f_min", freqs[1] if len(freqs) > 1 else freqs[0]))
    f_bpf = float(spectral_cfg.get("f_BPF", 300.0))

    mask = freqs >= f_min - 1e-9
    f_plot = freqs[mask]
    pv_db = 10.0 * np.log10(np.maximum(p_val[mask], floor) / (p_ref**2))
    pg_db = 10.0 * np.log10(np.maximum(p_gen[mask], floor) / (p_ref**2))

    pv_avg = 10.0 * np.log10(np.maximum(np.mean(p_val[mask], axis=1), floor) / (p_ref**2))
    pg_avg = 10.0 * np.log10(np.maximum(np.mean(p_gen[mask], axis=1), floor) / (p_ref**2))

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    ax_list = axes.ravel()

    # Panel 0: mode-averaged PSD
    ax0 = ax_list[0]
    ax0.semilogx(f_plot, pv_avg, color="#1f4e79", lw=1.6, label="Validation")
    ax0.semilogx(f_plot, pg_avg, color="#d95f02", lw=1.4, ls="--", label="ESN generated")
    for k in (1, 2, 3):
        ax0.axvline(k * f_bpf, color="gray", lw=0.7, ls=":", alpha=0.6)
    ax0.set_title("Mode-averaged PSD")
    ax0.set_ylabel("PSD [dB / Hz]")
    ax0.set_xlabel("Frequency [Hz]")
    ax0.grid(True, which="both", alpha=0.3)
    ax0.legend(fontsize=8)

    # Panels 1..4: selected modes
    for idx, m in enumerate(modes[:4], start=1):
        ax = ax_list[idx]
        ax.semilogx(f_plot, pv_db[:, m], color="#1f4e79", lw=1.3, label="Validation")
        ax.semilogx(f_plot, pg_db[:, m], color="#d95f02", lw=1.2, ls="--", label="ESN generated")
        for k in (1, 2, 3):
            ax.axvline(k * f_bpf, color="gray", lw=0.7, ls=":", alpha=0.6)
        ax.set_title(f"Mode {m + 1}")
        ax.set_xlabel("Frequency [Hz]")
        ax.set_ylabel("PSD [dB / Hz]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)

    # Panel 5: pointwise absolute dB error across frequency
    ax_err = ax_list[5]
    err_db = np.mean(np.abs(pv_db - pg_db), axis=1)
    ax_err.semilogx(f_plot, err_db, color="#7570b3", lw=1.4)
    ax_err.axhline(2.0, color="#1b9e77", lw=1.0, ls="--", label="2.0 dB target")
    ax_err.set_title("Mean |PSD error| across modes")
    ax_err.set_xlabel("Frequency [Hz]")
    ax_err.set_ylabel("|Error| [dB]")
    ax_err.grid(True, which="both", alpha=0.3)
    ax_err.legend(fontsize=8)

    full_title = f"{title}\n{metrics_note}" if metrics_note else title
    fig.suptitle(full_title, fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_progress(metrics_rows: list[dict], save_path: str) -> None:
    if not metrics_rows:
        return
    trials = [r["trial"] for r in metrics_rows]
    psd_db = [min(r["mean_psd_err_dB"], 50.0) for r in metrics_rows]
    e_psd = [min(r["E_PSD"], 1e3) for r in metrics_rows]
    rmse_1 = [r["rmse_1step"] for r in metrics_rows]
    vpt = [r["vpt_steps"] for r in metrics_rows]

    best_psd_db = np.minimum.accumulate(psd_db)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(trials, psd_db, "o-", ms=3, alpha=0.6, label="Trial mean PSD err [dB]")
    axes[0, 0].plot(trials, best_psd_db, "-", lw=2.0, color="#1b9e77", label="Best so far")
    axes[0, 0].axhline(2.0, color="gray", ls="--", lw=0.9, label="2.0 dB target")
    axes[0, 0].set_ylabel("Mean PSD error [dB]")
    axes[0, 0].set_title("Fourier PSD error (dB)")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].semilogy(trials, np.maximum(e_psd, 1e-12), "o-", ms=3, color="#d95f02")
    axes[0, 1].set_ylabel("Integrated E_PSD")
    axes[0, 1].set_title("Linear integrated PSD error")
    axes[0, 1].grid(True, which="both", alpha=0.3)

    axes[1, 0].semilogy(trials, np.maximum(rmse_1, 1e-12), "o-", ms=3, color="#1f4e79")
    axes[1, 0].set_xlabel("Trial")
    axes[1, 0].set_ylabel("1-step RMSE (normalized)")
    axes[1, 0].set_title("One-step validation RMSE")
    axes[1, 0].grid(True, which="both", alpha=0.3)

    axes[1, 1].plot(trials, vpt, "o-", ms=3, color="#7570b3")
    axes[1, 1].set_xlabel("Trial")
    axes[1, 1].set_ylabel("VPT [steps]")
    axes[1, 1].set_title("Valid Prediction Time (closed-loop)")
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("ESN hyperparameter search & recycle-validation monitoring", fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_correlation_comparison(
    c_val: np.ndarray, c_gen: np.ndarray, frob_err: float, save_path: str
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    im0 = axes[0].imshow(c_val, vmin=-1, vmax=1, cmap="RdBu_r")
    axes[0].set_title("Validation correlation")
    im1 = axes[1].imshow(c_gen, vmin=-1, vmax=1, cmap="RdBu_r")
    axes[1].set_title("ESN autonomous correlation")
    im2 = axes[2].imshow(c_val - c_gen, vmin=-0.5, vmax=0.5, cmap="RdBu_r")
    axes[2].set_title(f"Difference (rel. Frob err = {frob_err:.3f})")
    for ax in axes:
        ax.set_xlabel("Mode")
        ax.set_ylabel("Mode")
    fig.colorbar(im0, ax=axes[:2], shrink=0.8)
    fig.colorbar(im2, ax=axes[2], shrink=0.8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_extrapolation_diagnostics(
    y_val: np.ndarray,
    y_extrap: np.ndarray,
    spectral_cfg: dict,
    save_path: str,
    note: str = "",
) -> None:
    fs = float(spectral_cfg["f_s"])
    t_ext = np.arange(y_extrap.shape[0], dtype=np.float64) / fs
    seg = min(2000, y_extrap.shape[0] // 3)

    freqs, p_val = compute_welch_psd(y_val, spectral_cfg)
    _, p_early = compute_welch_psd(y_extrap[:seg], spectral_cfg)
    _, p_mid = compute_welch_psd(y_extrap[seg : 2 * seg], spectral_cfg)
    _, p_late = compute_welch_psd(y_extrap[-seg:], spectral_cfg)

    floor = float(spectral_cfg.get("psd_floor", 1e-16))
    p_ref = float(spectral_cfg.get("p_ref", 1.0))
    f_min = float(spectral_cfg.get("f_min", freqs[1]))
    mask = freqs >= f_min - 1e-9
    f_plot = freqs[mask]

    def _avg_db(p):
        return 10.0 * np.log10(np.maximum(np.mean(p[mask], axis=1), floor) / (p_ref**2))

    fig, axes = plt.subplots(2, 1, figsize=(11, 7.2))
    axes[0].plot(t_ext, y_extrap[:, 0], color="#1f4e79", lw=0.7, label="Mode 1")
    axes[0].plot(t_ext, y_extrap[:, 4], color="#d95f02", lw=0.7, alpha=0.8, label="Mode 5")
    axes[0].set_title(f"10,000-step autonomous rollout envelope ({note})")
    axes[0].set_xlabel("Time [s]")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].semilogx(f_plot, _avg_db(p_val), color="black", lw=1.6, label="Validation (1000 steps)")
    axes[1].semilogx(f_plot, _avg_db(p_early), color="#1b9e77", lw=1.2, ls="--", label="Extrap early (0-2k)")
    axes[1].semilogx(f_plot, _avg_db(p_mid), color="#7570b3", lw=1.2, ls="-.", label="Extrap mid (2k-4k)")
    axes[1].semilogx(f_plot, _avg_db(p_late), color="#d95f02", lw=1.2, ls=":", label="Extrap late (8k-10k)")
    axes[1].set_title("Long-horizon spectral stationarity (mode-averaged Welch PSD)")
    axes[1].set_xlabel("Frequency [Hz]")
    axes[1].set_ylabel("PSD [dB / Hz]")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


class TrainingGifRecorder:
    """Fast single-figure renderer that compiles 1,000 training frames into an animated GIF."""

    def __init__(
        self,
        y_val: np.ndarray,
        spectral_cfg: dict,
        total_frames: int = 1000,
        fps: int = 20,
        dpi: int = 90,
    ) -> None:
        from PIL import Image

        self._Image = Image
        self.y_val = y_val
        self.spectral_cfg = spectral_cfg
        self.total_frames = total_frames
        self.fps = fps
        self.fs = float(spectral_cfg["f_s"])
        self.floor = float(spectral_cfg.get("psd_floor", 1e-16))
        self.p_ref = float(spectral_cfg.get("p_ref", 1.0))
        self.f_bpf = float(spectral_cfg.get("f_BPF", 300.0))

        # Precompute validation PSD and display window (first 400 steps = 40 ms = 12 BPF cycles)
        self.n_zoom = min(400, y_val.shape[0])
        self.t_zoom = np.arange(self.n_zoom, dtype=np.float64) / self.fs
        freqs, p_val = compute_welch_psd(y_val, spectral_cfg)
        f_min = float(spectral_cfg.get("f_min", freqs[1] if len(freqs) > 1 else freqs[0]))
        self.f_mask = freqs >= f_min - 1e-9
        self.f_plot = freqs[self.f_mask]
        self.pv_avg_db = 10.0 * np.log10(
            np.maximum(np.mean(p_val[self.f_mask], axis=1), self.floor) / (self.p_ref**2)
        )

        # Build reusable compact figure (720 x 405 px at 90 dpi)
        self.fig, axes = plt.subplots(2, 2, figsize=(8.0, 4.5), dpi=dpi)
        self.ax_m1, self.ax_psd = axes[0, 0], axes[0, 1]
        self.ax_m5, self.ax_err = axes[1, 0], axes[1, 1]

        # Panel 1: Mode 1 signal overlay
        self.ax_m1.plot(self.t_zoom, y_val[: self.n_zoom, 0], color="#1f4e79", lw=1.0, label="Val")
        (self.line_m1,) = self.ax_m1.plot(
            self.t_zoom, np.zeros(self.n_zoom), color="#d95f02", lw=0.9, ls="--", label="ESN"
        )
        y1_lim = float(np.max(np.abs(y_val[:, 0]))) * 1.35 + 1e-6
        self.ax_m1.set_ylim(-y1_lim, y1_lim)
        self.ax_m1.set_ylabel("Mode 1")
        self.ax_m1.set_title("Time series (Mode 1, 40 ms)", fontsize=9)
        self.ax_m1.grid(True, alpha=0.25)
        self.ax_m1.legend(loc="upper right", fontsize=7)

        # Panel 2: Mode 5 signal overlay
        self.ax_m5.plot(self.t_zoom, y_val[: self.n_zoom, 4], color="#1f4e79", lw=1.0, label="Val")
        (self.line_m5,) = self.ax_m5.plot(
            self.t_zoom, np.zeros(self.n_zoom), color="#d95f02", lw=0.9, ls="--", label="ESN"
        )
        y5_lim = float(np.max(np.abs(y_val[:, 4]))) * 1.35 + 1e-6
        self.ax_m5.set_ylim(-y5_lim, y5_lim)
        self.ax_m5.set_xlabel("Time [s]")
        self.ax_m5.set_ylabel("Mode 5")
        self.ax_m5.set_title("Time series (Mode 5, 40 ms)", fontsize=9)
        self.ax_m5.grid(True, alpha=0.25)

        # Panel 3: Mode-averaged Welch PSD
        self.ax_psd.semilogx(self.f_plot, self.pv_avg_db, color="#1f4e79", lw=1.3, label="Val PSD")
        (self.line_psd,) = self.ax_psd.semilogx(
            self.f_plot, self.pv_avg_db, color="#d95f02", lw=1.1, ls="--", label="ESN PSD"
        )
        for k in (1, 2, 3):
            self.ax_psd.axvline(k * self.f_bpf, color="gray", lw=0.6, ls=":", alpha=0.6)
        psd_lo = float(np.min(self.pv_avg_db)) - 12.0
        psd_hi = float(np.max(self.pv_avg_db)) + 8.0
        self.ax_psd.set_ylim(psd_lo, psd_hi)
        self.ax_psd.set_ylabel("PSD [dB / Hz]")
        self.ax_psd.set_title("Welch PSD (1000-step rollout)", fontsize=9)
        self.ax_psd.grid(True, which="both", alpha=0.25)
        self.ax_psd.legend(loc="lower left", fontsize=7)

        # Panel 4: Live PSD error convergence curve
        (self.line_err,) = self.ax_err.plot([], [], color="#7570b3", lw=1.1, label="PSD err [dB]")
        (self.line_best,) = self.ax_err.plot([], [], color="#1b9e77", lw=1.3, label="Best [dB]")
        self.ax_err.axhline(2.0, color="gray", lw=0.8, ls="--", label="2.0 dB target")
        self.ax_err.set_xlim(1, max(2, total_frames))
        self.ax_err.set_ylim(0.0, 25.0)
        self.ax_err.set_xlabel("Training iteration")
        self.ax_err.set_ylabel("Mean PSD err [dB]")
        self.ax_err.set_title("Fourier PSD error convergence", fontsize=9)
        self.ax_err.grid(True, alpha=0.25)
        self.ax_err.legend(loc="upper right", fontsize=7)

        self.suptitle = self.fig.suptitle("", fontsize=9.5)
        self.fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])

        self.steps: list[int] = []
        self.errs: list[float] = []
        self.best_errs: list[float] = []
        self.frames: list = []

    def add_frame(
        self,
        step: int,
        y_gen_raw: np.ndarray,
        mean_psd_err_db: float,
        e_psd: float,
        rmse_1step: float,
        vpt_steps: int,
    ) -> None:
        _, p_gen = compute_welch_psd(y_gen_raw, self.spectral_cfg)
        pg_avg_db = 10.0 * np.log10(
            np.maximum(np.mean(p_gen[self.f_mask], axis=1), self.floor) / (self.p_ref**2)
        )

        self.line_m1.set_ydata(y_gen_raw[: self.n_zoom, 0])
        self.line_m5.set_ydata(y_gen_raw[: self.n_zoom, 4])
        self.line_psd.set_ydata(pg_avg_db)

        clipped_err = float(min(mean_psd_err_db, 40.0))
        self.steps.append(step)
        self.errs.append(clipped_err)
        best_so_far = min(self.best_errs[-1], clipped_err) if self.best_errs else clipped_err
        self.best_errs.append(best_so_far)

        self.line_err.set_data(self.steps, self.errs)
        self.line_best.set_data(self.steps, self.best_errs)
        ymax = max(10.0, min(30.0, max(self.errs) * 1.15))
        self.ax_err.set_ylim(0.0, ymax)

        self.suptitle.set_text(
            f"Step {step:04d}/{self.total_frames} | PSD err={mean_psd_err_db:.2f} dB "
            f"(best {best_so_far:.2f} dB) | E_PSD={e_psd:.3e} | 1-step RMSE={rmse_1step:.4f} | VPT={vpt_steps}"
        )

        self.fig.canvas.draw()
        rgba = np.asarray(self.fig.canvas.buffer_rgba())
        img = self._Image.fromarray(rgba[:, :, :3]).quantize(colors=64, method=self._Image.Quantize.FASTOCTREE)
        self.frames.append(img)

    def save(self, save_path: str) -> int:
        if not self.frames:
            plt.close(self.fig)
            return 0
        duration_ms = max(20, int(round(1000.0 / self.fps)))
        self.frames[0].save(
            save_path,
            save_all=True,
            append_images=self.frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
        n_saved = len(self.frames)
        plt.close(self.fig)
        return n_saved

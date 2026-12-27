"""Stateful 1-step autonomous closed-loop leaky ESN in JAX (float64)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(5,))
def _open_loop_scan(
    u_seq: jnp.ndarray,
    r0: jnp.ndarray,
    w_in: jnp.ndarray,
    w_res: jnp.ndarray,
    alpha: float,
    b_in: float,
) -> jnp.ndarray:
    """Teacher-forced reservoir update over sequence u_seq of shape (T, N_u)."""
    bias_col = jnp.full((u_seq.shape[0], 1), b_in, dtype=jnp.float64)
    u_aug = jnp.concatenate([u_seq, bias_col], axis=-1)

    def step(r_prev, u_t):
        pre = u_t @ w_in.T + r_prev @ w_res.T
        r_next = (1.0 - alpha) * r_prev + alpha * jnp.tanh(pre)
        return r_next, r_next

    _, r_seq = jax.lax.scan(step, r0, u_aug)
    return r_seq


def _augment_state(r: jnp.ndarray, readout_order: int) -> jnp.ndarray:
    """Build symmetry-breaking readout features phi(r) = [1, r, r^2]."""
    ones = jnp.ones((*r.shape[:-1], 1), dtype=jnp.float64)
    if readout_order == 2:
        return jnp.concatenate([ones, r, r * r], axis=-1)
    return jnp.concatenate([ones, r], axis=-1)


@partial(jax.jit, static_argnums=(6, 7, 8))
def _closed_loop_scan(
    r0: jnp.ndarray,
    u0: jnp.ndarray,
    w_in: jnp.ndarray,
    w_res: jnp.ndarray,
    w_out: jnp.ndarray,
    alpha: float,
    b_in: float,
    readout_order: int,
    n_steps: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Purely autonomous closed-loop rollout for n_steps."""
    b_arr = jnp.array([b_in], dtype=jnp.float64)

    def step(carry, _):
        r_prev, u_prev = carry
        u_aug = jnp.concatenate([u_prev, b_arr], axis=-1)
        pre = u_aug @ w_in.T + r_prev @ w_res.T
        r_next = (1.0 - alpha) * r_prev + alpha * jnp.tanh(pre)
        phi = _augment_state(r_next, readout_order)
        u_next = phi @ w_out.T
        # Clip extreme runaway to prevent NaN propagation during unstable trials
        u_next = jnp.clip(u_next, -1e6, 1e6)
        return (r_next, u_next), u_next

    (r_final, _), u_pred = jax.lax.scan(step, (r0, u0), None, length=n_steps)
    return r_final, u_pred


@dataclass
class ESNConfig:
    n_u: int = 10
    n_r: int = 1000
    rho: float = 0.95
    alpha: float = 0.25
    sigma_in: float = 0.20
    p_conn: float = 0.10
    b_in: float = 1.0
    readout_order: int = 2
    beta: float = 1e-5
    sigma_noise: float = 1e-3
    seed: int = 100


class LeakyESN:
    """Single-layer stateful autonomous closed-loop leaky ESN in float64 JAX."""

    def __init__(self, cfg: ESNConfig):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)

        # Input matrix W_in: shape (N_r, N_u + 1)
        w_in = rng.uniform(-cfg.sigma_in, cfg.sigma_in, size=(cfg.n_r, cfg.n_u + 1)).astype(
            np.float64
        )

        # Sparse recurrent matrix W rescaled to exact spectral radius rho
        w_res = rng.uniform(-1.0, 1.0, size=(cfg.n_r, cfg.n_r)).astype(np.float64)
        mask = rng.random(size=(cfg.n_r, cfg.n_r)) < cfg.p_conn
        w_res *= mask
        eigvals = np.linalg.eigvals(w_res)
        max_eig = float(np.max(np.abs(eigvals)))
        if max_eig > 1e-12:
            w_res *= cfg.rho / max_eig

        self.w_in = jnp.asarray(w_in, dtype=jnp.float64)
        self.w_res = jnp.asarray(w_res, dtype=jnp.float64)
        self.w_out: jnp.ndarray | None = None

    def collect_states(
        self, u_seq: np.ndarray, r0: jnp.ndarray | None = None
    ) -> jnp.ndarray:
        if r0 is None:
            r0 = jnp.zeros((self.cfg.n_r,), dtype=jnp.float64)
        u_jnp = jnp.asarray(u_seq, dtype=jnp.float64)
        return _open_loop_scan(
            u_jnp, r0, self.w_in, self.w_res, float(self.cfg.alpha), float(self.cfg.b_in)
        )

    def fit(self, u_train: np.ndarray, n_wash: int) -> dict[str, float]:
        """Teacher-forced open-loop pass + closed-form Tikhonov ridge regression."""
        rng = np.random.default_rng(self.cfg.seed + 7919)
        u_in = np.asarray(u_train[:-1], dtype=np.float64)
        u_target = np.asarray(u_train[1:], dtype=np.float64)

        if self.cfg.sigma_noise > 0.0:
            noise = rng.normal(0.0, self.cfg.sigma_noise, size=u_in.shape)
            u_driven = u_in + noise
        else:
            u_driven = u_in

        r_seq = self.collect_states(u_driven)
        phi = _augment_state(r_seq[n_wash:], self.cfg.readout_order)  # (T_eff, N_phi)
        y = jnp.asarray(u_target[n_wash:], dtype=jnp.float64)  # (T_eff, N_u)

        n_phi = phi.shape[-1]
        gram = phi.T @ phi + float(self.cfg.beta) * jnp.eye(n_phi, dtype=jnp.float64)
        rhs = phi.T @ y
        w_out_t = jnp.linalg.solve(gram, rhs)  # (N_phi, N_u)
        self.w_out = w_out_t.T  # (N_u, N_phi)

        # Evaluate noise-free one-step training RMSE
        r_clean = self.collect_states(u_in)
        phi_clean = _augment_state(r_clean[n_wash:], self.cfg.readout_order)
        y_hat = phi_clean @ self.w_out.T
        rmse_1step = float(jnp.sqrt(jnp.mean((y_hat - y) ** 2)))
        return {"rmse_1step_train": rmse_1step}

    def rollout_from_warmup(self, u_warm: np.ndarray, n_steps: int) -> np.ndarray:
        """Warm up on u_warm[:-1], then roll out n_steps autonomously from u_warm[-1]."""
        if self.w_out is None:
            raise RuntimeError("ESN must be fitted before autonomous rollout.")
        r_hist = self.collect_states(u_warm[:-1])
        r_last = r_hist[-1]
        u_last = jnp.asarray(u_warm[-1], dtype=jnp.float64)
        _, u_pred = _closed_loop_scan(
            r_last,
            u_last,
            self.w_in,
            self.w_res,
            self.w_out,
            float(self.cfg.alpha),
            float(self.cfg.b_in),
            int(self.cfg.readout_order),
            int(n_steps),
        )
        return np.asarray(u_pred, dtype=np.float64)

    def predict_one_step(self, u_warm: np.ndarray, u_eval: np.ndarray) -> np.ndarray:
        """Teacher-forced one-step predictions across u_eval after warming on u_warm."""
        if self.w_out is None:
            raise RuntimeError("ESN must be fitted before prediction.")
        u_all = np.vstack([u_warm, u_eval[:-1]])
        r_all = self.collect_states(u_all)
        r_eval = r_all[len(u_warm) - 1 :]  # r_t predicts u_{t+1}
        phi = _augment_state(r_eval, self.cfg.readout_order)
        return np.asarray(phi @ self.w_out.T, dtype=np.float64)

    def save(self, path: str) -> None:
        if self.w_out is None:
            raise RuntimeError("Cannot save an unfitted ESN.")
        np.savez(
            path,
            w_in=np.asarray(self.w_in, dtype=np.float64),
            w_res=np.asarray(self.w_res, dtype=np.float64),
            w_out=np.asarray(self.w_out, dtype=np.float64),
            n_u=np.int64(self.cfg.n_u),
            n_r=np.int64(self.cfg.n_r),
            rho=np.float64(self.cfg.rho),
            alpha=np.float64(self.cfg.alpha),
            sigma_in=np.float64(self.cfg.sigma_in),
            p_conn=np.float64(self.cfg.p_conn),
            b_in=np.float64(self.cfg.b_in),
            readout_order=np.int64(self.cfg.readout_order),
            beta=np.float64(self.cfg.beta),
            sigma_noise=np.float64(self.cfg.sigma_noise),
            seed=np.int64(self.cfg.seed),
        )

    @classmethod
    def load(cls, path: str) -> "LeakyESN":
        data = np.load(path)
        cfg = ESNConfig(
            n_u=int(data["n_u"]),
            n_r=int(data["n_r"]),
            rho=float(data["rho"]),
            alpha=float(data["alpha"]),
            sigma_in=float(data["sigma_in"]),
            p_conn=float(data["p_conn"]),
            b_in=float(data["b_in"]),
            readout_order=int(data["readout_order"]),
            beta=float(data["beta"]),
            sigma_noise=float(data["sigma_noise"]),
            seed=int(data["seed"]),
        )
        obj = cls.__new__(cls)
        obj.cfg = cfg
        obj.w_in = jnp.asarray(data["w_in"], dtype=jnp.float64)
        obj.w_res = jnp.asarray(data["w_res"], dtype=jnp.float64)
        obj.w_out = jnp.asarray(data["w_out"], dtype=jnp.float64)
        return obj

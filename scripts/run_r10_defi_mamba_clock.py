"""ICLR R10 Backbone-Controlled DeFi Hybrid Ablation: 2L-Mamba + M4-Renewal-Clock.

Isolates the probabilistic renewal survival head from the causal sequence backbone on the
exact 16-panel, 183,881-opportunity multi-chain DeFi dataset (Jan-Jul 2025, BSC & Base):
  - Backbone (100% matched): Pre-LayerNorm Residual 2-layer Mamba (H=32, Xavier init,
    b_z=1.0, identical Feb-val AdamW grid, gradient clipping=1.0, 2-seed ensemble).
  - Head A (`deep_2layer_mamba_adamw`, 9,107p): Fixed-horizon binary sigmoid classifier
    receiving [17 covariates, log(1+age)].
  - Head B (`deep_2layer_mamba_m4_clock`, 9,129p): Differentiable proportional-scale M=4
    Hyper-Erlang Renewal Clock head receiving ONLY the 17 pool covariates (no log_age in
    the sequence encoder!) and injecting raw age a & horizon dt analytically via
        P(sale in [a, a+dt] | T > a, h_t) = 1 - S(a + dt | h_t) / S(a | h_t).
  - Reference (`neural_clock_m4`, 490p): Single-snapshot tabular M=4 Renewal Clock.

Evaluates Regime A (young -> deep age), Regime B (5-month drift), Regime C (BSC <-> Base
cross-chain), and Part B (zero-shot multi-horizon quiet-spell transfer dt=10m -> 120m,
comparing exact continuous-time analytical survival evaluation vs hazard compounding),
with 1,000-resample paired UTC-day block bootstraps.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from time import perf_counter

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scripts.run_r7_defi_neural_clock import (  # noqa: E402
    FEAT_COLS,
    HORIZON_MIN,
    load_defi_panels,
)
from scripts.run_r8_defi_upgraded import (  # noqa: E402
    build_multi_horizon_quiet_targets,
    fit_tab_val_tuned,
    metrics_dict,
    paired_day_bootstrap,
    predict_tab,
    run_deep_2layer_mamba_defi,
)

OUT_PATH = ROOT / "results" / "archived" / "r10_defi_mamba_clock.json"
DATA_DIR = Path(os.environ.get("DRN_DEFI_DIR", "/tmp/drn_r10_data/defi"))


def build_pool_sequences_with_age(
    df: pd.DataFrame,
    feat_mat: np.ndarray,
    age_vec: np.ndarray,
    y_vec: np.ndarray,
    mask_train: np.ndarray,
):
    """Build causal pool history chunks of length L=32 using ONLY the 17 pool covariates
    (no log_age feature!) while carrying exact raw age_vec for analytical renewal conditioning."""
    L = 32
    d_in = feat_mat.shape[1]
    order = np.lexsort((df["start"].to_numpy(), df["target"].to_numpy(), df["chain"].to_numpy()))
    chains = df["chain"].to_numpy()[order]
    targets = df["target"].to_numpy()[order]
    starts = df["start"].to_numpy()[order]
    breaks = np.where(
        (chains[1:] != chains[:-1]) | (targets[1:] != targets[:-1]) | ((starts[1:] - starts[:-1]) > 3600)
    )[0] + 1
    runs = np.split(order, breaks)

    seqs_X, seqs_dt, seqs_age, seqs_y, seqs_m, seqs_orig = [], [], [], [], [], []
    for run in runs:
        for i0 in range(0, len(run), L):
            chunk = run[i0 : i0 + L]
            n = len(chunk)
            x_pad = np.zeros((L, d_in), dtype=np.float64)
            dt_pad = np.ones(L, dtype=np.float64)
            a_pad = np.zeros(L, dtype=np.float64)
            y_pad = np.zeros(L, dtype=np.float64)
            m_pad = np.zeros(L, dtype=np.float64)
            idx_pad = np.full(L, -1, dtype=np.int64)
            x_pad[:n] = feat_mat[chunk]
            a_pad[:n] = age_vec[chunk]
            ts_c = df["start"].to_numpy()[chunk]
            if n > 1:
                dt_pad[1:n] = np.clip((ts_c[1:] - ts_c[:-1]) / 600.0, 0.1, 6.0)
            y_pad[:n] = y_vec[chunk]
            m_pad[:n] = mask_train[chunk].astype(np.float64)
            idx_pad[:n] = chunk
            seqs_X.append(x_pad)
            seqs_dt.append(dt_pad)
            seqs_age.append(a_pad)
            seqs_y.append(y_pad)
            seqs_m.append(m_pad)
            seqs_orig.append(idx_pad)
    return (
        np.asarray(seqs_X),
        np.asarray(seqs_dt),
        np.asarray(seqs_age),
        np.asarray(seqs_y),
        np.asarray(seqs_m),
        np.asarray(seqs_orig),
    )


def _make_mamba_m4_model(d_in: int, H: int = 32):
    """Pre-LN Residual 2-layer Mamba encoder + exact proportional-scale M=4 Renewal Clock head."""

    def init_m(seed: int):
        r = np.random.default_rng(seed)
        s_in = 1.0 / np.sqrt(d_in)
        s_h = 1.0 / np.sqrt(H)
        return {
            "in_w": jnp.asarray(r.normal(0, s_in, (d_in, H))),
            "in_b": jnp.zeros(H),
            "log_a1": jnp.asarray(np.linspace(np.log(0.1), np.log(3.0), H)),
            "w_dt1": jnp.asarray(r.normal(0, s_h, (H, H))),
            "b_dt1": jnp.full(H, -0.5),
            "w_b1": jnp.asarray(r.normal(0, s_h, (H, H))),
            "b_b1": jnp.zeros(H),
            "w_z1": jnp.asarray(r.normal(0, s_h, (H, H))),
            "b_z1": jnp.full(H, 1.0),
            "w_o1": jnp.asarray(r.normal(0, s_h * 0.5, (H, H))),
            "log_a2": jnp.asarray(np.linspace(np.log(0.1), np.log(3.0), H)),
            "w_dt2": jnp.asarray(r.normal(0, s_h, (H, H))),
            "b_dt2": jnp.full(H, -0.5),
            "w_b2": jnp.asarray(r.normal(0, s_h, (H, H))),
            "b_b2": jnp.zeros(H),
            "w_z2": jnp.asarray(r.normal(0, s_h, (H, H))),
            "b_z2": jnp.full(H, 1.0),
            "w_o2": jnp.asarray(r.normal(0, s_h * 0.5, (H, H))),
            # M4 Renewal Clock readout: (H + d_in) -> (g_rate, g_tilt) + 8 shared global anchors
            "w_o": jnp.asarray(r.normal(0, 0.5 / np.sqrt(H + d_in), (H + d_in, 2))),
            "b_o": jnp.zeros(2),
            "sh": jnp.array([-7.2, -4.5, -2.5, -0.5, 0.3, 0.2, 0.1, -0.5], dtype=jnp.float64),
        }

    def _ln(x):
        return (x - jnp.mean(x, axis=-1, keepdims=True)) / jnp.sqrt(
            jnp.var(x, axis=-1, keepdims=True) + 1e-5
        )

    def fwd_batch(p, X_b, dt_b, age_b, horizon_min: float):
        na1 = -jnp.exp(jnp.clip(p["log_a1"], -3.0, 2.5))
        na2 = -jnp.exp(jnp.clip(p["log_a2"], -3.0, 2.5))
        sh = p["sh"]
        log_l0 = -7.0 + 3.5 * jnp.tanh((sh[0] + 7.0) / 3.5)
        d1_b = jnp.exp(-4.5 + 3.0 * jnp.tanh((sh[1] + 4.5) / 3.0))
        d2_b = jnp.exp(-2.5 + 3.0 * jnp.tanh((sh[2] + 2.5) / 3.0))
        d3_b = jnp.exp(-0.5 + 3.0 * jnp.tanh((sh[3] + 0.5) / 3.0))
        l0_b = jnp.exp(log_l0)
        l1_b = l0_b + d1_b
        l2_b = l1_b + d2_b
        l3_b = l2_b + d3_b
        base_m = jnp.array([sh[4], sh[5], sh[6], 0.0])
        tilt_vec = jnp.array([-1.5, -0.5, 0.5, 1.5])
        w2_s = jax.nn.sigmoid(sh[7])

        X_t = jnp.swapaxes(X_b, 0, 1)
        dt_t = jnp.swapaxes(dt_b, 0, 1)
        age_t = jnp.swapaxes(age_b, 0, 1)

        def step(carry, inp):
            h1, h2 = carry
            xt, dtt, at = inp
            u0 = xt @ p["in_w"] + p["in_b"]
            x1 = _ln(u0)
            d1 = jax.nn.softplus(x1 @ p["w_dt1"] + p["b_dt1"]) * dtt[:, None]
            ab1 = jnp.exp(d1 * na1[None, :])
            bb1 = (jnp.expm1(d1 * na1[None, :]) / na1[None, :]) * jnp.tanh(x1 @ p["w_b1"] + p["b_b1"])
            h1_n = ab1 * h1 + bb1
            y1 = u0 + (h1_n * jax.nn.silu(x1 @ p["w_z1"] + p["b_z1"])) @ p["w_o1"]

            x2 = _ln(y1)
            d2 = jax.nn.softplus(x2 @ p["w_dt2"] + p["b_dt2"]) * dtt[:, None]
            ab2 = jnp.exp(d2 * na2[None, :])
            bb2 = (jnp.expm1(d2 * na2[None, :]) / na2[None, :]) * jnp.tanh(x2 @ p["w_b2"] + p["b_b2"])
            h2_n = ab2 * h2 + bb2
            y2 = y1 + (h2_n * jax.nn.silu(x2 @ p["w_z2"] + p["b_z2"])) @ p["w_o2"]

            out = jnp.concatenate([_ln(y2), xt], axis=-1) @ p["w_o"] + p["b_o"]
            g_rate = 3.5 * jnp.tanh(out[:, 0] / 3.5)
            g_tilt = 3.0 * jnp.tanh(out[:, 1] / 3.0)
            scale = jnp.exp(g_rate)
            l0, l1, l2, l3 = l0_b * scale, l1_b * scale, l2_b * scale, l3_b * scale
            pi = jax.nn.softmax(base_m[None, :] + g_tilt[:, None] * tilt_vec[None, :], axis=-1)

            e1a = jnp.exp(-jnp.minimum((l1 - l0) * at, 500.0))
            e2a = jnp.exp(-jnp.minimum((l2 - l0) * at, 500.0))
            e3a = jnp.exp(-jnp.minimum((l3 - l0) * at, 500.0))
            den = pi[:, 0] * (1.0 + w2_s * l0 * at) + pi[:, 1] * e1a + pi[:, 2] * e2a + pi[:, 3] * e3a
            num = (
                pi[:, 0] * jnp.exp(-jnp.minimum(l0 * horizon_min, 500.0)) * (1.0 + w2_s * l0 * (at + horizon_min))
                + pi[:, 1] * e1a * jnp.exp(-jnp.minimum(l1 * horizon_min, 500.0))
                + pi[:, 2] * e2a * jnp.exp(-jnp.minimum(l2 * horizon_min, 500.0))
                + pi[:, 3] * e3a * jnp.exp(-jnp.minimum(l3 * horizon_min, 500.0))
            )
            prob = jnp.clip(1.0 - num / jnp.maximum(den, 1e-300), 1e-7, 1.0 - 1e-7)
            return (h1_n, h2_n), prob

        B = X_b.shape[0]
        _, probs_t = jax.lax.scan(step, (jnp.zeros((B, H)), jnp.zeros((B, H))), (X_t, dt_t, age_t))
        return jnp.swapaxes(probs_t, 0, 1)

    return init_m, fwd_batch


def verify_mamba_m4_gradients() -> dict:
    """Self-audit: verify healthy Layer-1/2/head gradients & < 1e-6 FD agreement before running."""
    init_m, fwd_batch = _make_mamba_m4_model(d_in=17, H=32)
    p0 = init_m(17)
    rng = np.random.default_rng(7)
    Xb = jnp.asarray(rng.normal(0, 1, (8, 12, 17)))
    dtb = jnp.asarray(rng.uniform(0.2, 2.0, (8, 12)))
    ab = jnp.asarray(rng.uniform(0.5, 90.0, (8, 12)))
    yb = jnp.asarray(rng.integers(0, 2, (8, 12)).astype(np.float64))

    def loss_fn(p):
        q = fwd_batch(p, Xb, dtb, ab, 5.0)
        return -jnp.mean(yb * jnp.log(q) + (1.0 - yb) * jnp.log(1.0 - q))

    v, g = jax.value_and_grad(loss_fn)(p0)
    l1_min = min(float(jnp.max(jnp.abs(g[k]))) for k in ("w_dt1", "w_b1", "w_z1", "w_o1"))
    l2_min = min(float(jnp.max(jnp.abs(g[k]))) for k in ("w_dt2", "w_b2", "w_z2", "w_o2"))
    sh_max = float(jnp.max(jnp.abs(g["sh"])))
    assert np.isfinite(float(v)) and l1_min > 1e-4 and l2_min > 1e-4 and sh_max > 1e-4, (
        f"Gradient health failed: l1={l1_min}, l2={l2_min}, sh={sh_max}"
    )
    # Central finite-difference check on w_o2[0,0], w_dt1[0,0], sh[0]
    eps = 1e-6
    max_fd_err = 0.0
    for key, idx in [("w_dt1", (0, 0)), ("w_o2", (0, 0)), ("w_o", (0, 0)), ("sh", (0,))]:
        p_plus = dict(p0); p_minus = dict(p0)
        p_plus[key] = p0[key].at[idx].add(eps)
        p_minus[key] = p0[key].at[idx].add(-eps)
        fd = (float(loss_fn(p_plus)) - float(loss_fn(p_minus))) / (2.0 * eps)
        ad = float(g[key][idx])
        err = abs(fd - ad) / max(abs(fd), abs(ad), 1e-8)
        max_fd_err = max(max_fd_err, err)
    assert max_fd_err < 1e-6, f"FD check failed: {max_fd_err}"
    info = {
        "layer1_min_max_grad": l1_min,
        "layer2_min_max_grad": l2_min,
        "clock_anchor_max_grad": sh_max,
        "max_fd_rel_err": max_fd_err,
    }
    print(f"[Audit 2L-Mamba+M4-Clock] PASSED: {info}", flush=True)
    return info


def run_deep_2layer_mamba_m4_clock(
    df: pd.DataFrame,
    feat_mat: np.ndarray,
    age_vec: np.ndarray,
    y_vec: np.ndarray,
    mask_jan: np.ndarray,
    mask_feb: np.ndarray,
    mask_full: np.ndarray,
    *,
    train_dt: float = HORIZON_MIN,
    eval_horizons: tuple[float, ...] = (HORIZON_MIN,),
) -> tuple[dict[float, np.ndarray], int, float, dict]:
    """Train 2L-Mamba + M4-Renewal-Clock under the EXACT same Feb-val AdamW protocol as 2L-Mamba."""
    sX, sdt, sage, sy, sm_jan, sorig = build_pool_sequences_with_age(df, feat_mat, age_vec, y_vec, mask_jan)
    _, _, _, _, sm_feb, _ = build_pool_sequences_with_age(df, feat_mat, age_vec, y_vec, mask_feb)
    _, _, _, _, sm_full, _ = build_pool_sequences_with_age(df, feat_mat, age_vec, y_vec, mask_full)
    d_in = sX.shape[-1]
    init_m, fwd_batch = _make_mamba_m4_model(d_in=d_in, H=32)
    p_ref = init_m(17)
    n_params = sum(int(v.size) for v in p_ref.values())
    wd_mask = {
        k: (0.0 if (k.startswith("b_") or k.endswith("_b") or k.startswith("log_") or k == "sh") else 1.0)
        for k in p_ref
    }
    sh0 = jnp.array([-5.5, -3.5, -2.0, -0.5, 0.0, 0.0, 0.0, -0.5], dtype=jnp.float64)

    jan_seq = np.where(sm_jan.sum(axis=1) > 0)[0]
    feb_seq = np.where(sm_feb.sum(axis=1) > 0)[0]
    full_seq = np.where(sm_full.sum(axis=1) > 0)[0]

    X_jan, dt_jan, a_jan, y_jan, m_jan = sX[jan_seq], sdt[jan_seq], sage[jan_seq], sy[jan_seq], sm_jan[jan_seq]
    X_feb_j, dt_feb_j, a_feb_j = jnp.asarray(sX[feb_seq]), jnp.asarray(sdt[feb_seq]), jnp.asarray(sage[feb_seq])
    y_feb_np, m_feb_np = sy[feb_seq], sm_feb[feb_seq]
    X_full, dt_full, a_full, y_full, m_full = sX[full_seq], sdt[full_seq], sage[full_seq], sy[full_seq], sm_full[full_seq]

    fwd_jit = jax.jit(fwd_batch, static_argnums=(4,))

    @jax.jit
    def adamw_step(p, m_s, v_s, X_b, dt_b, a_b, y_b, m_b, it, lr, wd):
        def loss(pr):
            q = fwd_batch(pr, X_b, dt_b, a_b, train_dt)
            nll = -(y_b * jnp.log(q) + (1.0 - y_b) * jnp.log(1.0 - q))
            return jnp.sum(nll * m_b) / jnp.maximum(jnp.sum(m_b), 1.0) + 1e-4 * jnp.mean((pr["sh"] - sh0) ** 2)

        val, g = jax.value_and_grad(loss)(p)
        gnorm = jnp.sqrt(sum(jnp.sum(gi * gi) for gi in jax.tree.leaves(g)) + 1e-12)
        gscale = jnp.minimum(1.0, 1.0 / gnorm)
        g = jax.tree.map(lambda gi: gi * gscale, g)
        b1, b2, eps = 0.9, 0.999, 1e-8
        mn = jax.tree.map(lambda m, gi: b1 * m + (1 - b1) * gi, m_s, g)
        vn = jax.tree.map(lambda v, gi: b2 * v + (1 - b2) * gi * gi, v_s, g)
        bc1, bc2 = 1 - b1 ** (it + 1), 1 - b2 ** (it + 1)
        pn = {
            k: p[k] * (1.0 - lr * wd * wd_mask[k]) - lr * (mn[k] / bc1) / (jnp.sqrt(vn[k] / bc2) + eps)
            for k in p
        }
        return pn, mn, vn, val

    t0 = perf_counter()
    best_cfg = (3e-3, 5e-2, 90)
    best_val_nll = 1e9
    max_tune = 180
    mb_jan = min(256, len(X_jan))
    denom_feb = float(max(m_feb_np.sum(), 1.0))
    for lr_c in (1e-3, 3e-3):
        for wd_c in (1e-2, 5e-2, 2e-1):
            p = init_m(17)
            ms = jax.tree.map(jnp.zeros_like, p)
            vs = jax.tree.map(jnp.zeros_like, p)
            rng = np.random.default_rng(17)
            for it in range(max_tune):
                idx = rng.integers(0, len(X_jan), size=mb_jan)
                lr_t = (0.1 * lr_c) + 0.5 * (lr_c - 0.1 * lr_c) * (1.0 + np.cos(np.pi * it / max_tune))
                p, ms, vs, _ = adamw_step(
                    p, ms, vs,
                    jnp.asarray(X_jan[idx]), jnp.asarray(dt_jan[idx]), jnp.asarray(a_jan[idx]),
                    jnp.asarray(y_jan[idx]), jnp.asarray(m_jan[idx]),
                    it, lr_t, wd_c,
                )
                if (it + 1) % 15 == 0 or it == max_tune - 1:
                    qv = np.asarray(fwd_jit(p, X_feb_j, dt_feb_j, a_feb_j, train_dt))
                    vnll = float(-np.sum(m_feb_np * (y_feb_np * np.log(qv) + (1.0 - y_feb_np) * np.log(1.0 - qv))) / denom_feb)
                    if vnll < best_val_nll:
                        best_val_nll = vnll
                        best_cfg = (lr_c, wd_c, it + 1)

    lr_star, wd_star, steps_star = best_cfg
    mb_full = min(256, len(X_full))
    preds_accum = {float(h): np.zeros(len(df), dtype=np.float64) for h in eval_horizons}
    refit_seeds = (17, 41)
    for sd in refit_seeds:
        p = init_m(sd)
        ms = jax.tree.map(jnp.zeros_like, p)
        vs = jax.tree.map(jnp.zeros_like, p)
        rng = np.random.default_rng(sd)
        for it in range(steps_star):
            idx = rng.integers(0, len(X_full), size=mb_full)
            lr_t = (0.1 * lr_star) + 0.5 * (lr_star - 0.1 * lr_star) * (1.0 + np.cos(np.pi * it / max_tune))
            p, ms, vs, _ = adamw_step(
                p, ms, vs,
                jnp.asarray(X_full[idx]), jnp.asarray(dt_full[idx]), jnp.asarray(a_full[idx]),
                jnp.asarray(y_full[idx]), jnp.asarray(m_full[idx]),
                it, lr_t, wd_star,
            )
        bs = 1024
        for h_ev in eval_horizons:
            h_f = float(h_ev)
            preds_s = np.full(len(df), 0.5, dtype=np.float64)
            for i0 in range(0, len(sX), bs):
                q = np.asarray(
                    fwd_jit(
                        p,
                        jnp.asarray(sX[i0 : i0 + bs]),
                        jnp.asarray(sdt[i0 : i0 + bs]),
                        jnp.asarray(sage[i0 : i0 + bs]),
                        h_f,
                    )
                )
                idx = sorig[i0 : i0 + bs]
                valid = idx >= 0
                preds_s[idx[valid]] = q[valid]
            preds_accum[h_f] += preds_s / len(refit_seeds)

    dt_sec = round(perf_counter() - t0, 2)
    meta = {
        "best_lr": lr_star,
        "best_wd": wd_star,
        "best_steps": int(steps_star),
        "feb_val_logloss": round(float(best_val_nll), 5),
    }
    return {k: np.clip(v, 1e-7, 1.0 - 1e-7) for k, v in preds_accum.items()}, n_params, dt_sec, meta


def main() -> None:
    t0 = perf_counter()
    audit = verify_mamba_m4_gradients()

    df, _ = load_defi_panels(DATA_DIR)
    df = df.copy()
    is_jan = df["period"].to_numpy() == "Jan"
    is_feb = df["period"].to_numpy() == "Feb"
    is_dev = is_jan | is_feb
    is_test = ~is_dev
    days_all = df["day_id"].to_numpy()
    age_all = df["age_clean"].to_numpy(dtype=np.float64)
    la_raw = np.log1p(age_all)
    y_sale = df["sale"].to_numpy(dtype=np.float64)
    X_raw = df[FEAT_COLS].to_numpy(dtype=np.float64)

    def _std_x(mask: np.ndarray) -> np.ndarray:
        mu = X_raw[mask].mean(axis=0)
        sd = np.maximum(X_raw[mask].std(axis=0), 1e-6)
        return np.clip((X_raw - mu) / sd, -8.0, 8.0)

    X_std = _std_x(is_dev)
    out: dict = {"gradient_audit": audit}

    # Part A: Regimes A & B
    for reg_name, m_tr in [
        ("regime_a_zeroshot_deep_age", is_dev & (age_all <= 15.0)),
        ("regime_b_temporal_drift", is_dev),
    ]:
        print(f"\n=== DeFi R10 Hybrid Ablation: {reg_name} ===", flush=True)
        X_r = X_std
        la_mu_r = float(la_raw[m_tr].mean())
        la_sd_r = float(max(la_raw[m_tr].std(), 1e-6))
        la_r = (la_raw - la_mu_r) / la_sd_r
        m_jan_r, m_feb_r = m_tr & is_jan, m_tr & is_feb
        a_te, y_te, d_te = age_all[is_test], y_sale[is_test], days_all[is_test]

        # 1. Hybrid 2L-Mamba + M4-Renewal-Clock
        p_mc_d, n_p_mc, sec_mc, meta_mc = run_deep_2layer_mamba_m4_clock(
            df, X_r, age_all, y_sale, m_jan_r, m_feb_r, m_tr,
            train_dt=HORIZON_MIN, eval_horizons=(HORIZON_MIN,),
        )
        p_mc = p_mc_d[HORIZON_MIN][is_test]

        # 2. Backbone-matched 2L-Mamba (Sigmoid)
        p_ms_all, n_p_ms, sec_ms, meta_ms = run_deep_2layer_mamba_defi(
            df, X_r, la_r, y_sale, m_jan_r, m_feb_r, m_tr
        )
        p_ms = p_ms_all[is_test]

        # 3. Single-snapshot tabular M4-Clock
        par_nc, n_p_nc, reg_nc, sec_nc = fit_tab_val_tuned(
            "neural_clock_m4",
            X_r[m_jan_r], age_all[m_jan_r], la_r[m_jan_r], y_sale[m_jan_r],
            X_r[m_feb_r], age_all[m_feb_r], la_r[m_feb_r], y_sale[m_feb_r],
            X_r[m_tr], age_all[m_tr], la_r[m_tr], y_sale[m_tr],
            dt=HORIZON_MIN,
        )
        p_nc = np.asarray(predict_tab("neural_clock_m4", par_nc, jnp.asarray(X_r[is_test]), jnp.asarray(a_te), jnp.asarray(la_r[is_test]), HORIZON_MIN))

        def _pack(p_arr, n_p, sec, extra):
            return {
                "params": n_p, "seconds": sec, **extra,
                "all": metrics_dict(y_te, p_arr),
                "le15": metrics_dict(y_te[a_te <= 15.0], p_arr[a_te <= 15.0]),
                "15_60": metrics_dict(y_te[(a_te > 15.0) & (a_te <= 60.0)], p_arr[(a_te > 15.0) & (a_te <= 60.0)]),
                "gt60": metrics_dict(y_te[a_te > 60.0], p_arr[a_te > 60.0]),
            }

        reg_res = {
            "mamba_2l_m4_clock": _pack(p_mc, n_p_mc, sec_mc, meta_mc),
            "mamba_2l_sigmoid": _pack(p_ms, n_p_ms, sec_ms, meta_ms),
            "tabular_m4_clock": _pack(p_nc, n_p_nc, sec_nc, {"reg": reg_nc}),
            "boot_sigmoid_minus_mamba_m4": paired_day_bootstrap(y_te, d_te, p_mc, p_ms),
            "boot_tabular_m4_minus_mamba_m4": paired_day_bootstrap(y_te, d_te, p_mc, p_nc),
        }
        print(
            f"  Mamba+M4 ({n_p_mc}p): all={reg_res['mamba_2l_m4_clock']['all']['logloss']:.5f} gt60={reg_res['mamba_2l_m4_clock']['gt60']['logloss']:.4f} | "
            f"Mamba-Sig ({n_p_ms}p): all={reg_res['mamba_2l_sigmoid']['all']['logloss']:.5f} gt60={reg_res['mamba_2l_sigmoid']['gt60']['logloss']:.4f} | "
            f"Tab-M4: all={reg_res['tabular_m4_clock']['all']['logloss']:.5f} | "
            f"Sig-MambaM4 diff={reg_res['boot_sigmoid_minus_mamba_m4']['mean_diff_alt_minus_ref']:+.5f} p={reg_res['boot_sigmoid_minus_mamba_m4']['p_value']:.4f}",
            flush=True,
        )
        out[reg_name] = reg_res

    # Part A Cross-Chain Regime C (both directions)
    is_bsc = df["chain"].to_numpy() == "BSC"
    is_base = ~is_bsc
    for cname, src_m, tgt_m in [
        ("regime_c_bsc_to_base_young", is_bsc & is_dev & (age_all <= 15.0), is_base & is_test),
        ("regime_c_base_to_bsc_young", is_base & is_dev & (age_all <= 15.0), is_bsc & is_test),
    ]:
        print(f"\n=== DeFi R10 Cross-Chain: {cname} ===", flush=True)
        X_r = _std_x(src_m)
        la_mu_r = float(la_raw[src_m].mean())
        la_sd_r = float(max(la_raw[src_m].std(), 1e-6))
        la_r = (la_raw - la_mu_r) / la_sd_r
        s_jan, s_feb = src_m & is_jan, src_m & is_feb
        a_t, y_t, d_t = age_all[tgt_m], y_sale[tgt_m], days_all[tgt_m]

        p_mc_d, n_p_mc, sec_mc, meta_mc = run_deep_2layer_mamba_m4_clock(
            df, X_r, age_all, y_sale, s_jan, s_feb, src_m,
            train_dt=HORIZON_MIN, eval_horizons=(HORIZON_MIN,),
        )
        p_mc = p_mc_d[HORIZON_MIN][tgt_m]
        p_ms_all, n_p_ms, sec_ms, meta_ms = run_deep_2layer_mamba_defi(df, X_r, la_r, y_sale, s_jan, s_feb, src_m)
        p_ms = p_ms_all[tgt_m]

        c_res = {
            "mamba_2l_m4_clock": {
                "params": n_p_mc, "seconds": sec_mc, **meta_mc,
                "all": metrics_dict(y_t, p_mc),
                "gt60": metrics_dict(y_t[a_t > 60.0], p_mc[a_t > 60.0]),
            },
            "mamba_2l_sigmoid": {
                "params": n_p_ms, "seconds": sec_ms, **meta_ms,
                "all": metrics_dict(y_t, p_ms),
                "gt60": metrics_dict(y_t[a_t > 60.0], p_ms[a_t > 60.0]),
            },
            "boot_sigmoid_minus_mamba_m4": paired_day_bootstrap(y_t, d_t, p_mc, p_ms),
        }
        print(
            f"  Mamba+M4: all={c_res['mamba_2l_m4_clock']['all']['logloss']:.5f} gt60={c_res['mamba_2l_m4_clock']['gt60']['logloss']:.4f} | "
            f"Mamba-Sig: all={c_res['mamba_2l_sigmoid']['all']['logloss']:.5f} gt60={c_res['mamba_2l_sigmoid']['gt60']['logloss']:.4f} | "
            f"diff={c_res['boot_sigmoid_minus_mamba_m4']['mean_diff_alt_minus_ref']:+.5f} p={c_res['boot_sigmoid_minus_mamba_m4']['p_value']:.4f}",
            flush=True,
        )
        out[cname] = c_res

    # Part B: Multi-Horizon Quiet-Spell Transfer (train ONLY on dt=10m -> test {10, 20, 30, 60, 120}m!)
    print("\n=== DeFi R10 Part B: Multi-Horizon Transfer (all_age_train_dt10) ===", flush=True)
    k_steps = (1, 2, 3, 6, 12)
    y_mh, v_mh = build_multi_horizon_quiet_targets(df, k_steps=k_steps)
    y10, v10 = y_mh[10], v_mh[10]
    tr_all = is_dev & v10
    tr_jan, tr_feb = is_jan & v10, is_feb & v10
    X_r = X_std
    la_mu_r = float(la_raw[tr_all].mean())
    la_sd_r = float(max(la_raw[tr_all].std(), 1e-6))
    la_r = (la_raw - la_mu_r) / la_sd_r

    eval_dts = tuple(float(10 * k) for k in k_steps)
    p_mc_mh, n_p_mc, sec_mc, meta_mc = run_deep_2layer_mamba_m4_clock(
        df, X_r, age_all, y10, tr_jan, tr_feb, tr_all,
        train_dt=10.0, eval_horizons=eval_dts,
    )
    p_ms_10, _, _, _ = run_deep_2layer_mamba_defi(df, X_r, la_r, y10, tr_jan, tr_feb, tr_all)

    mh_out = {"meta_mamba_m4": {"params": n_p_mc, "seconds": sec_mc, **meta_mc}}
    for k in k_steps:
        dt_m = 10 * k
        te_m = is_test & v_mh[dt_m]
        yk, dk = y_mh[dt_m][te_m], days_all[te_m]
        p_mc_exact = p_mc_mh[float(dt_m)][te_m]
        p_mc_comp = np.clip(1.0 - (1.0 - p_mc_mh[10.0][te_m]) ** k, 1e-7, 1.0 - 1e-7)
        p_ms_comp = np.clip(1.0 - (1.0 - p_ms_10[te_m]) ** k, 1e-7, 1.0 - 1e-7)
        mh_out[f"dt_{dt_m}m"] = {
            "n_test": int(te_m.sum()),
            "mamba_m4_exact_ct": metrics_dict(yk, p_mc_exact),
            "mamba_m4_compounded": metrics_dict(yk, p_mc_comp),
            "mamba_sigmoid_compounded": metrics_dict(yk, p_ms_comp),
            "boot_sig_comp_minus_mamba_m4_exact": paired_day_bootstrap(yk, dk, p_mc_exact, p_ms_comp),
            "boot_sig_comp_minus_mamba_m4_comp": paired_day_bootstrap(yk, dk, p_mc_comp, p_ms_comp),
        }
        print(
            f"  [dt={dt_m:3d}m] Mamba+M4(exact)={mh_out[f'dt_{dt_m}m']['mamba_m4_exact_ct']['logloss']:.4f} | "
            f"Mamba+M4(comp)={mh_out[f'dt_{dt_m}m']['mamba_m4_compounded']['logloss']:.4f} | "
            f"Mamba-Sig(comp)={mh_out[f'dt_{dt_m}m']['mamba_sigmoid_compounded']['logloss']:.4f}",
            flush=True,
        )
    out["multi_horizon_all_age_dt10"] = mh_out
    out["total_seconds"] = round(perf_counter() - t0, 2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_PATH} in {out['total_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()

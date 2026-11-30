"""ICLR R10 Controls: (1) Zero-Shot Clamped-Stay Hidden-State Warm-Start & Neural-CME(t+a)
on IT Helpdesk & MOOC; (2) 1,000-Resample Paired User-Level Cluster Bootstraps on MOOC
(1,410 held-out users) & StackOverflow (401 held-out users).

Directly answers two anticipated ICLR reviewer questions:
  1. "Could fresh_only neural SSMs/ODEs generalize zero-shot to aged cohorts if conditioned
      on observing the stay X([0,a]) = u (clamped-stay latent warm-start over [0,a], or
      time-shifting Neural-CME(t+a)) rather than evaluating at age=0?"
     We test clean age=0, clamped-stay hidden-state warm-start, and Neural-CME(t+a) across
     Helpdesk (5-fold CV, a=7d) and MOOC (V=98, a=6h, including 134k-param Deep 2L-Mamba).
  2. "What are the statistical uncertainty intervals and paired p-values on MOOC and
      StackOverflow?"
     We compute exact per-user held-out snapshot count tensors and run 1,000-resample
     paired user-level cluster bootstraps across all primary models.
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
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from diff_renewal.reduction import calibrate_universal_pos_clock  # noqa: E402
from scripts.run_helpdesk_extended_baselines import (  # noqa: E402
    init_helpdesk_ltc,
    init_helpdesk_s4d,
    predict_helpdesk_ltc,
    predict_helpdesk_s4d,
)
from scripts.run_helpdesk_systems_benchmark import (  # noqa: E402
    AGED_THRESHOLD_DAYS,
    E_EDGES,
    EDGES as HDK_EDGES,
    HORIZONS_DAYS,
    V_NODES as HDK_V,
    _exp_euler_helpdesk_step,
    empirical_kl,
    ensure_helpdesk_csv,
    extract_snapshot_tables,
    init_helpdesk_latent_ode,
    init_helpdesk_neural_cme,
    load_ticket_trajectories,
    predict_helpdesk_latent_ode,
    predict_helpdesk_neural_cme,
)
from scripts.run_r7_mamba_and_thp_baselines import make_mamba_graph_model  # noqa: E402
from scripts.run_r7_temporal_networks import (  # noqa: E402
    extract_general_snapshots,
    load_mooc,
    load_stackoverflow,
    make_exact_ctmc,
    make_scalable_neural_baseline,
    weighted_kl,
)
from scripts.run_r8_temporal_networks_upgraded import (  # noqa: E402
    _prep_dataset,
    fit_talbot_model,
    make_talbot_frailty_drn,
    make_talbot_hyper_drn,
    make_universal_hyper_pos_talbot,
)

OUT_PATH = ROOT / "results" / "archived" / "r10_zeroshot_warmstart_and_bootstraps.json"
STARTS = (17, 41, 89)


# ---------------------------------------------------------------------------
# PART 1A: IT Helpdesk (5-fold CV) Clamped-Stay Warm-Start & Neural-CME(t+7d)
# ---------------------------------------------------------------------------
def _helpdesk_warmstart_eval(kind: str, theta: jax.Array, horizons: np.ndarray, age_days: float = AGED_THRESHOLD_DAYS) -> np.ndarray:
    """Roll fresh-trained Helpdesk neural SSM/ODE over [0, age_days] with p clamped at e_u
    (or clock-shifted t+age_days for Neural-CME), then forecast [age_days, age_days+h]."""
    init_p = jnp.eye(HDK_V, dtype=jnp.float64)[1:4]  # aged starting states 1, 2, 3
    if kind == "neural_cme":
        w_dim = 20
        p1 = 4 * w_dim
        w1 = theta[:p1].reshape(4, w_dim)
        b1 = theta[p1 : p1 + w_dim]
        p2 = p1 + w_dim
        w2 = theta[p2 : p2 + w_dim * E_EDGES].reshape(w_dim, E_EDGES)
        b2 = theta[p2 + w_dim * E_EDGES :]
        n_steps, dt = 180, 0.25
        h_idx = jnp.asarray(np.round(horizons / dt).astype(int) - 1)

        def step(carry, _):
            p, t_cur = carry
            t_mid = (t_cur + 0.5 * dt) / 45.0
            feat = jnp.array([t_mid, jnp.sin(2.0 * jnp.pi * t_mid), jnp.cos(2.0 * jnp.pi * t_mid), 0.0])
            rates = 1e-4 + 4.0 * jax.nn.sigmoid(jax.nn.gelu(feat @ w1 + b1) @ w2 + b2)
            pn = _exp_euler_helpdesk_step(p, rates, dt)
            return (pn, t_cur + dt), pn

        _, traj = jax.lax.scan(step, (init_p, float(age_days)), None, length=n_steps)
        return np.asarray(jnp.swapaxes(traj[h_idx], 0, 1))

    if kind == "mamba":
        src_idx = jnp.asarray([u for u, _ in HDK_EDGES], dtype=jnp.int32)
        dst_idx = jnp.asarray([v for _, v in HDK_EDGES], dtype=jnp.int32)
        latent, dt_step = 10, 0.5
        shapes = [
            (HDK_V + 1, latent), (latent,), (latent,), (HDK_V, latent), (latent,),
            (HDK_V, latent), (HDK_V, latent), (HDK_V, latent), (latent,),
            (latent + HDK_V, E_EDGES), (E_EDGES,),
        ]
        ps, i = [], 0
        for sh in shapes:
            sz = int(np.prod(sh))
            ps.append(theta[i : i + sz].reshape(sh)); i += sz
        enc, eb, log_a, w_dt, b_dt, w_b, w_c, w_z, b_z, w_o, b_o = ps
        neg_a = -jnp.exp(jnp.clip(log_a, -4.0, 3.0))
        a_col = jnp.zeros((init_p.shape[0], 1), dtype=jnp.float64)
        h = jnp.tanh(jnp.concatenate([init_p, a_col], axis=-1) @ enc + eb)
        n_warm = int(round(age_days / dt_step))
        n_steps = int(round(max(horizons) / dt_step))
        h_idx = jnp.asarray([int(round(hv / dt_step)) - 1 for hv in horizons], dtype=jnp.int32)

        def warm_step(hc, _):
            delta = jax.nn.softplus(init_p @ w_dt + b_dt) * dt_step
            a_bar = jnp.exp(delta * neg_a[None, :])
            b_bar = ((a_bar - 1.0) / neg_a[None, :]) * jnp.tanh(init_p @ w_b)
            return a_bar * hc + b_bar, None

        h_warm, _ = jax.lax.scan(warm_step, h, None, length=n_warm)

        def free_step(carry, _):
            p, hc = carry
            delta = jax.nn.softplus(p @ w_dt + b_dt) * dt_step
            a_bar = jnp.exp(delta * neg_a[None, :])
            b_bar = ((a_bar - 1.0) / neg_a[None, :]) * jnp.tanh(p @ w_b)
            hn = a_bar * hc + b_bar
            y_sel = jnp.tanh(p @ w_c) * hn * jax.nn.silu(p @ w_z + b_z)
            rates = 1e-4 + 4.0 * jax.nn.sigmoid(jnp.concatenate([y_sel, p], axis=-1) @ w_o + b_o)
            tot_out = jax.vmap(lambda r: jax.ops.segment_sum(r, src_idx, num_segments=HDK_V))(rates)
            frac_leave = 1.0 - jnp.exp(-jnp.minimum(tot_out * dt_step, 50.0))
            scale = frac_leave / jnp.maximum(tot_out, 1e-30)
            edge_mass = p[:, src_idx] * scale[:, src_idx] * rates
            pn = p * (1.0 - frac_leave)
            pn = pn.at[:, dst_idx].add(edge_mass)
            pn = jnp.maximum(pn, 1e-12)
            pn = pn / jnp.sum(pn, axis=-1, keepdims=True)
            return (pn, hn), pn

        _, traj = jax.lax.scan(free_step, (init_p, h_warm), None, length=n_steps)
        return np.asarray(jnp.transpose(traj[h_idx], (1, 0, 2)))

    n_steps, dt = 180, 0.25
    n_warm = int(round(age_days / dt))
    h_idx = jnp.asarray(np.round(horizons / dt).astype(int) - 1)
    age_col = jnp.zeros((init_p.shape[0], 1), dtype=jnp.float64)

    if kind == "ltc_ode":
        z_dim, w_dim = 6, 12
        i = 0
        enc = theta[i : i + 6 * z_dim].reshape(6, z_dim); i += 6 * z_dim
        eb = theta[i : i + z_dim]; i += z_dim
        wh = theta[i : i + (HDK_V + z_dim) * w_dim].reshape(HDK_V + z_dim, w_dim); i += (HDK_V + z_dim) * w_dim
        bh = theta[i : i + w_dim]; i += w_dim
        wa = theta[i : i + w_dim * z_dim].reshape(w_dim, z_dim); i += w_dim * z_dim
        ba = theta[i : i + z_dim]; i += z_dim
        wt = theta[i : i + w_dim * z_dim].reshape(w_dim, z_dim); i += w_dim * z_dim
        bt = theta[i : i + z_dim]; i += z_dim
        wf = theta[i : i + (HDK_V + z_dim) * E_EDGES].reshape(HDK_V + z_dim, E_EDGES); i += (HDK_V + z_dim) * E_EDGES
        bf = theta[i : i + E_EDGES]
        z0 = jnp.tanh(jnp.concatenate([init_p, age_col], axis=-1) @ enc + eb)

        def warm_ltc(z, _):
            y = jnp.concatenate([init_p, z], axis=-1)
            h = jnp.tanh(y @ wh + bh)
            a_bar = jnp.exp(-(0.05 + 3.0 * jax.nn.sigmoid(h @ wt + bt)) * dt)
            return a_bar * z + (1.0 - a_bar) * jnp.tanh(h @ wa + ba), None

        z_warm, _ = jax.lax.scan(warm_ltc, z0, None, length=n_warm)

        def free_ltc(y, _):
            p, z = y[:, :HDK_V], y[:, HDK_V:]
            h = jnp.tanh(y @ wh + bh)
            a_bar = jnp.exp(-(0.05 + 3.0 * jax.nn.sigmoid(h @ wt + bt)) * dt)
            zn = a_bar * z + (1.0 - a_bar) * jnp.tanh(h @ wa + ba)
            rates = 1e-4 + 4.0 * jax.nn.sigmoid(y @ wf + bf)
            pc = _exp_euler_helpdesk_step(p, rates, dt)
            return jnp.concatenate([pc, zn], axis=-1), pc

        _, traj = jax.lax.scan(free_ltc, jnp.concatenate([init_p, z_warm], axis=-1), None, length=n_steps)
        return np.asarray(jnp.swapaxes(traj[h_idx], 0, 1))

    if kind == "s4d_ode":
        z_dim, m_dim = 10, 12
        half = z_dim // 2
        i = 0
        enc = theta[i : i + 6 * z_dim].reshape(6, z_dim); i += 6 * z_dim
        eb = theta[i : i + z_dim]; i += z_dim
        log_r = theta[i : i + z_dim]; i += z_dim
        omega = theta[i : i + half]; i += half
        wb = theta[i : i + HDK_V * z_dim].reshape(HDK_V, z_dim); i += HDK_V * z_dim
        bb = theta[i : i + z_dim]; i += z_dim
        wm = theta[i : i + (HDK_V + z_dim) * m_dim].reshape(HDK_V + z_dim, m_dim); i += (HDK_V + z_dim) * m_dim
        bm = theta[i : i + m_dim]; i += m_dim
        wo = theta[i : i + m_dim * E_EDGES].reshape(m_dim, E_EDGES); i += m_dim * E_EDGES
        bo = theta[i : i + E_EDGES]
        decay = jnp.exp(jnp.clip(log_r, -5.0, 3.0))
        z0 = jnp.tanh(jnp.concatenate([init_p, age_col], axis=-1) @ enc + eb)

        def warm_s4d(z, _):
            z1, z2 = z[:, :half], z[:, half:]
            c_th, s_th = jnp.cos(omega * dt)[None, :], jnp.sin(omega * dt)[None, :]
            z_rot = jnp.concatenate([c_th * z1 - s_th * z2, s_th * z1 + c_th * z2], axis=-1)
            a_bar = jnp.exp(-decay[None, :] * dt)
            return a_bar * z_rot + (-jnp.expm1(-decay[None, :] * dt) / decay[None, :]) * (init_p @ wb + bb), None

        z_warm, _ = jax.lax.scan(warm_s4d, z0, None, length=n_warm)

        def free_s4d(y, _):
            p, z = y[:, :HDK_V], y[:, HDK_V:]
            z1, z2 = z[:, :half], z[:, half:]
            c_th, s_th = jnp.cos(omega * dt)[None, :], jnp.sin(omega * dt)[None, :]
            z_rot = jnp.concatenate([c_th * z1 - s_th * z2, s_th * z1 + c_th * z2], axis=-1)
            a_bar = jnp.exp(-decay[None, :] * dt)
            zn = a_bar * z_rot + (-jnp.expm1(-decay[None, :] * dt) / decay[None, :]) * (p @ wb + bb)
            rates = 1e-4 + 4.0 * jax.nn.sigmoid(jax.nn.gelu(y @ wm + bm) @ wo + bo)
            pc = _exp_euler_helpdesk_step(p, rates, dt)
            return jnp.concatenate([pc, zn], axis=-1), pc

        _, traj = jax.lax.scan(free_s4d, jnp.concatenate([init_p, z_warm], axis=-1), None, length=n_steps)
        return np.asarray(jnp.swapaxes(traj[h_idx], 0, 1))

    # latent_ode
    z_dim, w_dim = 6, 16
    i0 = 6 * z_dim
    enc = theta[:i0].reshape(6, z_dim)
    eb = theta[i0 : i0 + z_dim]
    i1 = i0 + z_dim
    w1 = theta[i1 : i1 + (HDK_V + z_dim) * w_dim].reshape(HDK_V + z_dim, w_dim)
    i2 = i1 + (HDK_V + z_dim) * w_dim
    b1 = theta[i2 : i2 + w_dim]
    i3 = i2 + w_dim
    w2 = theta[i3 : i3 + w_dim * (E_EDGES + z_dim)].reshape(w_dim, E_EDGES + z_dim)
    b2 = theta[i3 + w_dim * (E_EDGES + z_dim) :]
    z0 = jnp.tanh(jnp.concatenate([init_p, age_col], axis=-1) @ enc + eb)

    def warm_lode(z, _):
        y = jnp.concatenate([init_p, z], axis=-1)
        raw = jnp.tanh(y @ w1 + b1) @ w2 + b2
        dz1 = jnp.tanh(raw[:, E_EDGES:]) - 0.1 * z
        y_mid = jnp.concatenate([init_p, z + 0.5 * dt * dz1], axis=-1)
        raw_mid = jnp.tanh(y_mid @ w1 + b1) @ w2 + b2
        dz2 = jnp.tanh(raw_mid[:, E_EDGES:]) - 0.1 * (z + 0.5 * dt * dz1)
        return z + dt * dz2, None

    z_warm, _ = jax.lax.scan(warm_lode, z0, None, length=n_warm)

    def free_lode(y, _):
        p, z = y[:, :HDK_V], y[:, HDK_V:]
        raw = jnp.tanh(y @ w1 + b1) @ w2 + b2
        rates = 1e-4 + 4.0 * jax.nn.sigmoid(raw[:, :E_EDGES])
        pc = _exp_euler_helpdesk_step(p, rates, dt)
        dz1 = jnp.tanh(raw[:, E_EDGES:]) - 0.1 * z
        y_mid = jnp.concatenate([0.5 * (p + pc), z + 0.5 * dt * dz1], axis=-1)
        raw_mid = jnp.tanh(y_mid @ w1 + b1) @ w2 + b2
        dz2 = jnp.tanh(raw_mid[:, E_EDGES:]) - 0.1 * (z + 0.5 * dt * dz1)
        return jnp.concatenate([pc, z + dt * dz2], axis=-1), pc

    _, traj = jax.lax.scan(free_lode, jnp.concatenate([init_p, z_warm], axis=-1), None, length=n_steps)
    return np.asarray(jnp.swapaxes(traj[h_idx], 0, 1))


def run_helpdesk_warmstart_control() -> dict:
    print("\n=== Part 1A: IT Helpdesk (5-fold CV) Clamped-Stay Warm-Start & Neural-CME(t+7d) ===", flush=True)
    csv_path = ensure_helpdesk_csv(Path("/tmp/drn_r5_helpdesk"))
    trajs, _ = load_ticket_trajectories(csv_path)
    rng = np.random.default_rng(2026)
    folds = np.array_split(rng.permutation(len(trajs)), 5)
    h_jax = jnp.asarray(HORIZONS_DAYS, dtype=jnp.float64)

    # Mamba setup
    dt_m = 0.5
    n_st_m = int(round(max(HORIZONS_DAYS) / dt_m))
    s_idx_m = jnp.asarray([int(round(h / dt_m)) - 1 for h in HORIZONS_DAYS], dtype=jnp.int32)
    init_m, roll_m, _ = make_mamba_graph_model(HDK_V, HDK_EDGES, latent=10, dt_step=dt_m, n_steps=n_st_m)
    eye4 = jnp.eye(HDK_V, dtype=jnp.float64)[:4]

    specs = [
        ("mamba", init_m, lambda th, _: (roll_m(th, eye4, 0.0, s_idx_m, min_rate=1e-4, max_rate=4.0), None)),
        ("ltc_ode", init_helpdesk_ltc, predict_helpdesk_ltc),
        ("s4d_ode", init_helpdesk_s4d, predict_helpdesk_s4d),
        ("neural_cme", init_helpdesk_neural_cme, predict_helpdesk_neural_cme),
        ("latent_ode", init_helpdesk_latent_ode, predict_helpdesk_latent_ode),
    ]

    compiled_vg = {}
    for name, _, pfn in specs:
        @jax.jit
        def _vg(w, f_j, nf, _pfn=pfn):
            def lf(ww):
                pf, _ = _pfn(ww, h_jax)
                return -jnp.sum(f_j * jnp.log(jnp.clip(pf, 1e-12, 1.0))) / nf + 1e-4 * jnp.mean(ww**2)
            return jax.value_and_grad(lf)(w)
        compiled_vg[name] = _vg

    raw = {name: {"age0": [], "warmstart": []} for name, _, _ in specs}
    for fi in range(5):
        te_idx = set(folds[fi].tolist())
        tr_t = [trajs[i] for i in range(len(trajs)) if i not in te_idx]
        te_t = [trajs[i] for i in range(len(trajs)) if i in te_idx]
        f_tr, _ = extract_snapshot_tables(tr_t)
        _, a_te = extract_snapshot_tables(te_t)
        f_j = jnp.asarray(f_tr, dtype=jnp.float64)
        nf = jnp.asarray(max(float(f_tr.sum()), 1.0))

        for name, init_fn, pfn in specs:
            vg = compiled_vg[name]
            def obj(x):
                v, g = vg(jnp.asarray(x, dtype=jnp.float64), f_j, nf)
                return float(v), np.asarray(g, dtype=np.float64)
            best = None
            for st in range(3):
                sd = STARTS[st] if name == "mamba" else (500 + 20 * fi + st)
                r = minimize(obj, init_fn(sd), jac=True, method="L-BFGS-B", options={"maxiter": 140})
                if best is None or r.fun < best[0]:
                    best = (float(r.fun), r.x)
            w_star = jnp.asarray(best[1], dtype=jnp.float64)
            pf, _ = pfn(w_star, h_jax)
            kl_a0 = empirical_kl(np.asarray(pf)[1:4], a_te)
            pa_ws = _helpdesk_warmstart_eval(name, w_star, HORIZONS_DAYS, age_days=AGED_THRESHOLD_DAYS)
            kl_ws = empirical_kl(pa_ws, a_te)
            raw[name]["age0"].append(kl_a0)
            raw[name]["warmstart"].append(kl_ws)

    out = {}
    for name, d in raw.items():
        out[name] = {
            "clean_age0_mean": round(float(np.mean(d["age0"])), 4),
            "clean_age0_sd": round(float(np.std(d["age0"], ddof=1)), 4),
            "clamped_warmstart_or_shifted_mean": round(float(np.mean(d["warmstart"])), 4),
            "clamped_warmstart_or_shifted_sd": round(float(np.std(d["warmstart"], ddof=1)), 4),
            "protocol": "time_shifted_t_plus_7d" if name == "neural_cme" else "clamped_stay_7d_warmstart",
        }
        print(
            f"  [Helpdesk 5-fold {name:10s}] age=0: {out[name]['clean_age0_mean']:.4f}±{out[name]['clean_age0_sd']:.3f} | "
            f"{out[name]['protocol']}: {out[name]['clamped_warmstart_or_shifted_mean']:.4f}±{out[name]['clamped_warmstart_or_shifted_sd']:.3f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# PART 1B + PART 2: MOOC & StackOverflow Warm-Start + User-Level Bootstraps
# ---------------------------------------------------------------------------
def extract_per_user_snapshots(
    trajs: list[tuple[np.ndarray, np.ndarray]],
    n_nodes: int,
    eval_nodes_np: np.ndarray,
    horizons: np.ndarray,
    aged_thresh: float,
    absorbing_node: int | None,
):
    """Build exact per-user (U, B_ev, H, V) snapshot count arrays for exact cluster bootstrapping."""
    n_u = len(trajs)
    n_ev = len(eval_nodes_np)
    n_h = len(horizons)
    node_to_ev = {int(v): i for i, v in enumerate(eval_nodes_np)}
    fr_u = np.zeros((n_u, n_ev, n_h, n_nodes), dtype=np.float64)
    ag_u = np.zeros((n_u, n_ev, n_h, n_nodes), dtype=np.float64)
    for ui, (times, states) in enumerate(trajs):
        if len(times) < 2:
            continue
        t_end = float(times[-1])
        is_abs_end = (absorbing_node is not None) and (int(states[-1]) == absorbing_node)
        chg = np.concatenate([[0], np.where(states[1:] != states[:-1])[0] + 1])
        s_starts = times[chg]
        s_states = states[chg]
        s_ends = np.concatenate([s_starts[1:], [t_end]])
        for idx in range(len(chg)):
            u = int(s_states[idx])
            if u not in node_to_ev:
                continue
            ei = node_to_ev[u]
            t0 = float(s_starts[idx])
            dur = float(s_ends[idx] - t0)
            t_q = t0 + horizons
            valid = (t_q <= t_end) | is_abs_end
            if np.any(valid):
                pos = np.clip(np.searchsorted(times, t_q[valid], side="right") - 1, 0, len(states) - 1)
                for hi, vi in zip(np.where(valid)[0], states[pos]):
                    fr_u[ui, ei, hi, int(vi)] += 1.0
            if dur > aged_thresh:
                ta = t0 + aged_thresh
                t_qa = ta + horizons
                valid_a = (t_qa <= t_end) | is_abs_end
                if np.any(valid_a):
                    pos_a = np.clip(np.searchsorted(times, t_qa[valid_a], side="right") - 1, 0, len(states) - 1)
                    for hi, vi in zip(np.where(valid_a)[0], states[pos_a]):
                        ag_u[ui, ei, hi, int(vi)] += 1.0
    return fr_u, ag_u


def paired_user_bootstrap_kl(
    user_counts: np.ndarray,
    pred_ref: np.ndarray,
    pred_alt: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict:
    """Exact 1,000-resample user-level cluster bootstrap for KL(emp || alt) - KL(emp || ref).

    Note: for any fixed empirical snapshot count table C,
        KL(emp || alt) - KL(emp || ref) = sum(C * (log p_ref - log p_alt)) / sum(C),
    which is linear in the per-user count matrix C_u! Thus bootstrapping users resamples
    both numerator and denominator cleanly without biased per-user entropy estimation.
    """
    pr = np.clip(pred_ref, 1e-12, 1.0)
    pr = pr / pr.sum(axis=-1, keepdims=True)
    pa = np.clip(pred_alt, 1e-12, 1.0)
    pa = pa / pa.sum(axis=-1, keepdims=True)
    log_diff = np.log(pr) - np.log(pa)  # (B_ev, H, V); positive means alt has HIGHER NLL/KL (favors ref!)
    # Per-user weighted sum & observation count
    u_num = np.einsum("uehv,ehv->u", user_counts, log_diff)
    u_den = user_counts.sum(axis=(1, 2, 3))
    active = u_den > 0
    u_num, u_den = u_num[active], u_den[active]
    n_u = len(u_den)

    obs_diff = float(np.sum(u_num) / np.sum(u_den))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_u, size=(n_boot, n_u))
    boot_diffs = np.sum(u_num[draws], axis=1) / np.maximum(np.sum(u_den[draws], axis=1), 1.0)
    lo, hi = float(np.quantile(boot_diffs, 0.025)), float(np.quantile(boot_diffs, 0.975))
    p_val = float(2.0 * min(np.mean(boot_diffs <= 0.0), np.mean(boot_diffs >= 0.0)))
    return {
        "n_active_users": int(n_u),
        "obs_diff_alt_minus_ref": round(obs_diff, 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "p_value": round(p_val, 5),
    }


def _mooc_1l_warmstart_eval(
    kind: str,
    th: np.ndarray,
    n_nodes: int,
    edges: list[tuple[int, int]],
    horizons: np.ndarray,
    eval_nodes: jax.Array,
    absorbing_node: int,
    age_h: float = 6.0,
    latent: int = 12,
) -> np.ndarray:
    """Clamped-stay (6h) hidden-state warm-start (or time-shifted t+6h for Neural-CME) on MOOC 1L baselines."""
    src_idx = jnp.asarray([u for u, _ in edges], dtype=jnp.int32)
    dst_idx = jnp.asarray([v for _, v in edges], dtype=jnp.int32)
    n_edges = len(edges)
    rank_e = 6
    edge_active = jnp.asarray([0.0 if u == absorbing_node else 1.0 for u, _ in edges], dtype=jnp.float64)
    t_max = float(horizons[-1])
    h_bounds = np.concatenate([[0.0], horizons])
    seg_dts = np.diff(h_bounds)
    seg_steps = [max(3, int(np.ceil(d / (t_max / 40.0)))) for d in seg_dts]

    if kind == "mamba":
        shapes = [
            (n_nodes, latent), (1, latent), (latent,),
            (n_nodes, latent), (latent,),
            (latent,), (latent, latent), (latent,),
            (latent, latent), (latent,), (latent, latent), (latent,),
            (n_edges,), (latent, rank_e), (rank_e, n_edges),
        ]
    elif kind == "s4d":
        half = latent // 2
        shapes = [
            (n_nodes, latent), (1, latent), (latent,),
            (half,), (half,), (n_nodes, latent), (latent,),
            (n_edges,), (latent, rank_e), (rank_e, n_edges),
        ]
    elif kind == "ltc":
        shapes = [
            (n_nodes, latent), (1, latent), (latent,),
            (n_nodes + latent, latent), (latent,),
            (n_nodes + latent, latent), (latent,),
            (n_edges,), (latent, rank_e), (rank_e, n_edges),
        ]
    elif kind == "latent_ode":
        shapes = [
            (n_nodes, latent), (1, latent), (latent,),
            (n_nodes + latent, latent), (latent,),
            (latent, latent), (latent,),
            (n_edges,), (latent, rank_e), (rank_e, n_edges),
        ]
    else:
        shapes = [(6, 16), (16,), (16, rank_e), (rank_e, n_edges), (n_edges,)]

    th_j = jnp.asarray(th, dtype=jnp.float64)
    ps, i = [], 0
    for sh in shapes:
        sz = int(np.prod(sh))
        ps.append(th_j[i : i + sz].reshape(sh)); i += sz

    def exp_euler(p, rates, h_dt):
        tot_out = jax.vmap(lambda r: jax.ops.segment_sum(r, src_idx, num_segments=n_nodes))(rates)
        frac_leave = 1.0 - jnp.exp(-jnp.minimum(tot_out * h_dt, 50.0))
        scale = frac_leave / jnp.maximum(tot_out, 1e-30)
        edge_mass = p[:, src_idx] * scale[:, src_idx] * rates
        pn = p * (1.0 - frac_leave)
        pn = pn.at[:, dst_idx].add(edge_mass)
        pn = jnp.maximum(pn, 1e-12)
        return pn / jnp.sum(pn, axis=-1, keepdims=True)

    B_ev = eval_nodes.shape[0]
    p0 = jax.nn.one_hot(eval_nodes, n_nodes, dtype=jnp.float64)

    if kind == "neural_cme":
        w1, b1, w2, ve, be = ps
        t_cur = jnp.array(float(age_h), dtype=jnp.float64)
        p = p0
        preds = []
        for sd, n_st in zip(seg_dts, seg_steps):
            h_dt = float(sd) / n_st
            def step(carry, _):
                pc, tc = carry
                tm = (tc + 0.5 * h_dt) / max(t_max, 1e-6)
                tf = jnp.stack([
                    jnp.full(B_ev, tm), jnp.full(B_ev, jnp.sin(2.0 * jnp.pi * tm)),
                    jnp.full(B_ev, jnp.cos(2.0 * jnp.pi * tm)), jnp.full(B_ev, jnp.sin(4.0 * jnp.pi * tm)),
                    jnp.full(B_ev, jnp.cos(4.0 * jnp.pi * tm)), jnp.zeros(B_ev),
                ], axis=-1)
                rates = jnp.exp(jnp.clip(be[None, :] + (jax.nn.gelu(tf @ w1 + b1) @ w2) @ ve, -8.0, 5.3)) * edge_active[None, :]
                return (exp_euler(pc, rates, h_dt), tc + h_dt), None
            (p, t_cur), _ = jax.lax.scan(step, (p, t_cur), None, length=n_st)
            preds.append(p)
        return np.asarray(jnp.swapaxes(jnp.stack(preds, axis=0), 0, 1))

    def _ln(x):
        return (x - jnp.mean(x, axis=-1, keepdims=True)) / jnp.sqrt(jnp.var(x, axis=-1, keepdims=True) + 1e-5)

    enc_v, enc_a, eb = ps[0], ps[1], ps[2]
    be, ue, ve = ps[-3], ps[-2], ps[-1]
    h0 = jnp.tanh(p0 @ enc_v + eb)

    def _h_step(pc, hc, h_dt):
        if kind == "mamba":
            w_in, b_in, log_a, w_dt, b_dt, w_b, b_b, w_z, b_z = ps[3:12]
            x_n = _ln(pc @ w_in + b_in)
            neg_a = -jnp.exp(jnp.clip(log_a, -3.5, 2.5))
            delta = jax.nn.softplus(x_n @ w_dt + b_dt) * h_dt
            a_bar = jnp.exp(delta * neg_a[None, :])
            b_bar = (jnp.expm1(delta * neg_a[None, :]) / neg_a[None, :]) * jnp.tanh(x_n @ w_b + b_b)
            hn = a_bar * hc + b_bar
            return hn, _ln(hn) * jax.nn.silu(x_n @ w_z + b_z)
        if kind == "s4d":
            log_a_half, om, w_b, b_b = ps[3:7]
            decay_half = jnp.exp(jnp.clip(log_a_half, -3.5, 2.5))
            decay = jnp.concatenate([decay_half, decay_half], axis=0)
            half = latent // 2
            c_th, s_th = jnp.cos(om * h_dt)[None, :], jnp.sin(om * h_dt)[None, :]
            h1, h2 = hc[:, :half], hc[:, half:]
            h_rot = jnp.concatenate([c_th * h1 - s_th * h2, s_th * h1 + c_th * h2], axis=-1)
            a_bar = jnp.exp(-decay[None, :] * h_dt)
            hn = a_bar * h_rot + (-jnp.expm1(-decay[None, :] * h_dt) / decay[None, :]) * jnp.tanh(pc @ w_b + b_b)
            return hn, jnp.tanh(hn)
        if kind == "ltc":
            wa, ba, wt, bt = ps[3:7]
            inp = jnp.concatenate([pc, hc], axis=-1)
            a_bar = jnp.exp(-(0.05 + 3.0 * jax.nn.sigmoid(inp @ wt + bt)) * h_dt)
            hn = a_bar * hc + (1.0 - a_bar) * jnp.tanh(inp @ wa + ba)
            return hn, hn
        w1, b1, w2, b2 = ps[3:7]
        inp = jnp.concatenate([pc, hc], axis=-1)
        hn = hc + h_dt * jnp.tanh(jnp.tanh(inp @ w1 + b1) @ w2 + b2)
        return hn, jnp.tanh(hn)

    # Warm-start h over [0, age_h=6h] with clamped occupancy p = p0!
    if age_h > 0.0:
        n_warm, dt_warm = 12, float(age_h) / 12.0
        h_warm, _ = jax.lax.scan(lambda hc, _: (_h_step(p0, hc, dt_warm)[0], None), h0, None, length=n_warm)
    else:
        h_warm = h0

    p, h = p0, h_warm
    preds = []
    for sd, n_st in zip(seg_dts, seg_steps):
        h_dt = float(sd) / n_st
        def step(carry, _):
            pc, hc = carry
            hn, y_h = _h_step(pc, hc, h_dt)
            rates = jnp.exp(jnp.clip(be[None, :] + (y_h @ ue) @ ve, -8.0, 5.3)) * edge_active[None, :]
            return (exp_euler(pc, rates, h_dt), hn), None
        (p, h), _ = jax.lax.scan(step, (p, h), None, length=n_st)
        preds.append(p)
    return np.asarray(jnp.swapaxes(jnp.stack(preds, axis=0), 0, 1))


def _fit_and_eval_deep_2l_mamba_mooc_fixed_cfg(
    n_nodes: int,
    edges: list[tuple[int, int]],
    horizons: np.ndarray,
    eval_nodes: jax.Array,
    fr_tr: np.ndarray,
    ag_tr: np.ndarray,
    absorbing_node: int,
    *,
    joint: bool,
    lr_star: float,
    wd_star: float,
    steps_star: int,
    max_tune: int = 420,
    age_h: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Refit MOOC Pre-LN Deep 2L-Mamba using exact archived winning hyperparams & return
    (pred_fresh, pred_aged_age0_or_joint, pred_aged_clamped_warmstart)."""
    H = 64
    src_idx = jnp.asarray([u for u, _ in edges], dtype=jnp.int32)
    dst_idx = jnp.asarray([v for _, v in edges], dtype=jnp.int32)
    n_edges = len(edges)
    edge_active = jnp.asarray([0.0 if u == absorbing_node else 1.0 for u, _ in edges], dtype=jnp.float64)[None, :]
    eval_init = jnp.eye(n_nodes, dtype=jnp.float64)[eval_nodes]
    t_pts = [0.0]
    sample_pos = []
    for h in horizons:
        t0 = t_pts[-1]
        n_sub = max(2, int(np.ceil((float(h) - t0) / 1.5)))
        for s in range(1, n_sub + 1):
            t_pts.append(t0 + (float(h) - t0) * s / n_sub)
        sample_pos.append(len(t_pts) - 1)
    step_dts_j = jnp.asarray(np.diff(t_pts), dtype=jnp.float64)
    sample_idx = jnp.asarray(sample_pos, dtype=jnp.int32)

    def init_params(seed: int):
        r = np.random.default_rng(seed)
        s_in, s_h = 1.0 / np.sqrt(n_nodes), 1.0 / np.sqrt(H)
        return {
            "enc_w": jnp.asarray(r.normal(0, s_in, (n_nodes + 1, H))), "enc_b": jnp.zeros(H),
            "in_w": jnp.asarray(r.normal(0, s_in, (n_nodes, H))), "in_b": jnp.zeros(H),
            "log_a1": jnp.asarray(np.linspace(np.log(0.05), np.log(5.0), H)),
            "w_dt1": jnp.asarray(r.normal(0, s_h, (H, H))), "b_dt1": jnp.full(H, -0.5),
            "w_b1": jnp.asarray(r.normal(0, s_h, (H, H))), "b_b1": jnp.zeros(H),
            "w_z1": jnp.asarray(r.normal(0, s_h, (H, H))), "b_z1": jnp.full(H, 1.0),
            "w_o1": jnp.asarray(r.normal(0, s_h * 0.5, (H, H))),
            "log_a2": jnp.asarray(np.linspace(np.log(0.05), np.log(5.0), H)),
            "w_dt2": jnp.asarray(r.normal(0, s_h, (H, H))), "b_dt2": jnp.full(H, -0.5),
            "w_b2": jnp.asarray(r.normal(0, s_h, (H, H))), "b_b2": jnp.zeros(H),
            "w_z2": jnp.asarray(r.normal(0, s_h, (H, H))), "b_z2": jnp.full(H, 1.0),
            "w_o2": jnp.asarray(r.normal(0, s_h * 0.5, (H, H))),
            "w_o": jnp.asarray(r.normal(0, 0.05, (H, n_edges))), "b_o": jnp.full(n_edges, -3.0),
        }

    p0_ex = init_params(17)
    wd_mask = {k: (0.0 if (k.startswith("b_") or k.endswith("_b") or k.startswith("log_")) else 1.0) for k in p0_ex}

    def _ln(x):
        return (x - jnp.mean(x, axis=-1, keepdims=True)) / jnp.sqrt(jnp.var(x, axis=-1, keepdims=True) + 1e-5)

    def _mamba_block(prob, h1, h2, p, dt_step, na1, na2):
        u0 = prob @ p["in_w"] + p["in_b"]
        x1 = _ln(u0)
        d1 = jax.nn.softplus(x1 @ p["w_dt1"] + p["b_dt1"]) * dt_step
        ab1 = jnp.exp(d1 * na1[None, :])
        bb1 = (jnp.expm1(d1 * na1[None, :]) / na1[None, :]) * jnp.tanh(x1 @ p["w_b1"] + p["b_b1"])
        h1_n = ab1 * h1 + bb1
        y1 = u0 + (h1_n * jax.nn.silu(x1 @ p["w_z1"] + p["b_z1"])) @ p["w_o1"]
        x2 = _ln(y1)
        d2 = jax.nn.softplus(x2 @ p["w_dt2"] + p["b_dt2"]) * dt_step
        ab2 = jnp.exp(d2 * na2[None, :])
        bb2 = (jnp.expm1(d2 * na2[None, :]) / na2[None, :]) * jnp.tanh(x2 @ p["w_b2"] + p["b_b2"])
        h2_n = ab2 * h2 + bb2
        y2 = y1 + (h2_n * jax.nn.silu(x2 @ p["w_z2"] + p["b_z2"])) @ p["w_o2"]
        return h1_n, h2_n, y2

    def rollout(p, age_val: float, warm_stay_h: float = 0.0):
        a_col = jnp.full((eval_init.shape[0], 1), age_val, dtype=jnp.float64)
        h1_0 = jnp.tanh(jnp.concatenate([eval_init, a_col], axis=-1) @ p["enc_w"] + p["enc_b"])
        h2_0 = jnp.zeros_like(h1_0)
        na1 = -jnp.exp(jnp.clip(p["log_a1"], -4.0, 3.0))
        na2 = -jnp.exp(jnp.clip(p["log_a2"], -4.0, 3.0))

        if warm_stay_h > 0.0:
            warm_dts = jnp.full(8, warm_stay_h / 8.0, dtype=jnp.float64)
            def wstep(carry, dt_s):
                h1, h2 = carry
                h1_n, h2_n, _ = _mamba_block(eval_init, h1, h2, p, dt_s, na1, na2)
                return (h1_n, h2_n), None
            (h1_0, h2_0), _ = jax.lax.scan(wstep, (h1_0, h2_0), warm_dts)

        def step(carry, dt_step):
            prob, h1, h2 = carry
            h1_n, h2_n, y2 = _mamba_block(prob, h1, h2, p, dt_step, na1, na2)
            rates = jnp.exp(jnp.clip(p["b_o"] + _ln(y2) @ p["w_o"], -8.0, 5.3)) * edge_active
            tot_out = jax.vmap(lambda r: jax.ops.segment_sum(r, src_idx, num_segments=n_nodes))(rates)
            frac_leave = 1.0 - jnp.exp(-jnp.minimum(tot_out * dt_step, 50.0))
            scale = frac_leave / jnp.maximum(tot_out, 1e-30)
            edge_mass = prob[:, src_idx] * scale[:, src_idx] * rates
            p_new = prob * (1.0 - frac_leave)
            p_new = p_new.at[:, dst_idx].add(edge_mass)
            p_new = jnp.maximum(p_new, 1e-12)
            p_new = p_new / jnp.sum(p_new, axis=-1, keepdims=True)
            return (p_new, h1_n, h2_n), p_new

        _, traj = jax.lax.scan(step, (eval_init, h1_0, h2_0), step_dts_j)
        full = jnp.concatenate([eval_init[None], traj], axis=0)
        return jnp.swapaxes(full[sample_idx], 0, 1)

    fr_j, ag_j = jnp.asarray(fr_tr), jnp.asarray(ag_tr)
    nf, na = float(max(fr_tr.sum(), 1.0)), float(max(ag_tr.sum(), 1.0))

    @jax.jit
    def step_adamw(params, m_st, v_st, step_i, lr):
        def loss(p):
            pf = rollout(p, 0.0, 0.0)
            lf = -jnp.sum(fr_j * jnp.log(jnp.clip(pf, 1e-12, 1.0))) / nf
            if joint:
                pa = rollout(p, 1.0, 0.0)
                return 0.5 * (lf - jnp.sum(ag_j * jnp.log(jnp.clip(pa, 1e-12, 1.0))) / na)
            return lf
        val, grads = jax.value_and_grad(loss)(params)
        gnorm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree.leaves(grads)) + 1e-12)
        gscale = jnp.minimum(1.0, 1.0 / gnorm)
        grads = jax.tree.map(lambda g: g * gscale, grads)
        b1, b2, eps = 0.9, 0.999, 1e-8
        mn = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m_st, grads)
        vn = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * (g * g), v_st, grads)
        bc1, bc2 = 1.0 - b1 ** (step_i + 1), 1.0 - b2 ** (step_i + 1)
        pn = {k: params[k] * (1.0 - lr * wd_star * wd_mask[k]) - lr * (mn[k] / bc1) / (jnp.sqrt(vn[k] / bc2) + eps) for k in params}
        return pn, mn, vn, val

    best = None
    for sd in STARTS:
        p = init_params(sd)
        ms = jax.tree.map(jnp.zeros_like, p)
        vs = jax.tree.map(jnp.zeros_like, p)
        last_v = 1e9
        for it in range(steps_star):
            lr_t = (0.05 * lr_star) + 0.5 * (lr_star - 0.05 * lr_star) * (1.0 + np.cos(np.pi * it / max_tune))
            p, ms, vs, val = step_adamw(p, ms, vs, it, lr_t)
            last_v = float(val)
        if best is None or last_v < best[0]:
            best = (last_v, p)

    p_best = best[1]
    pf = np.asarray(jax.jit(lambda pp: rollout(pp, 0.0, 0.0))(p_best))
    pa = np.asarray(jax.jit(lambda pp: rollout(pp, 1.0 if joint else 0.0, 0.0))(p_best))
    pws = np.asarray(jax.jit(lambda pp: rollout(pp, 0.0, age_h))(p_best)) if not joint else pa
    return pf, pa, pws


def run_mooc_and_so_controls_and_bootstraps() -> dict:
    psi_univ, _ = calibrate_universal_pos_clock(stages_red=8, stages_full=16, maxiter=200, k_min=1.4, k_max=7.8)
    out = {}

    # === 1. MOOC (V=98, 1,410 held-out test users) ===
    print("\n=== Part 1B + 2A: MOOC (V=98) Clamped-Stay Warm-Start & 1,410-User Bootstraps ===", flush=True)
    mo_tr, mo_te, _, mo_abs = load_mooc()
    mo_h = np.array([0.25, 1.0, 4.0, 12.0, 24.0, 48.0])
    mo_ev, mo_edges, mo_el, mo_ftr, mo_atr, mo_fte, mo_ate = _prep_dataset(mo_tr, mo_te, 98, mo_h, 6.0, mo_abs, 10)
    mo_ev_j = jnp.asarray(mo_ev, dtype=jnp.int32)
    _, mo_ag_u = extract_per_user_snapshots(mo_te, 98, mo_ev, mo_h, 6.0, mo_abs)
    # Sanity check user count tensor sums identically to mo_ate!
    assert np.allclose(mo_ag_u.sum(axis=0), mo_ate)

    # Fit Talbot-DRN & Univ. Hyper-Pos-Sens (fresh_only + joint)
    r_hyp, _ = make_talbot_hyper_drn(98, mo_edges, 4, mo_h, absorbing_node=mo_abs, max_log_fast=5.3, n_talbot=12)
    th0_hyp = np.concatenate([np.full(98, 1.5), np.full(98, -2.0), np.zeros(98), np.full(98, 0.5), mo_el])
    _, x_hyp_fr = fit_talbot_model(r_hyp, th0_hyp, mo_ev_j, 6.0, mo_ftr, mo_atr, mo_fte, mo_ate, joint=False, maxiter=80, reg=1e-4)
    _, x_hyp_jt = fit_talbot_model(r_hyp, x_hyp_fr, mo_ev_j, 6.0, mo_ftr, mo_atr, mo_fte, mo_ate, joint=True, maxiter=80, reg=1e-4)
    _, mo_p_talb_0s = map(np.asarray, r_hyp(jnp.asarray(x_hyp_fr), mo_ev_j, 6.0))
    _, mo_p_talb_jt = map(np.asarray, r_hyp(jnp.asarray(x_hyp_jt), mo_ev_j, 6.0))

    r_uh, _ = make_universal_hyper_pos_talbot(98, mo_edges, mo_h, psi_univ, stages_red=8, absorbing_node=mo_abs, n_talbot=12)
    th0_uh = np.concatenate([np.full(98, 1.2), np.full(98, 1.5), np.zeros(98), np.full(98, 0.4), mo_el])
    _, x_uh_fr = fit_talbot_model(r_uh, th0_uh, mo_ev_j, 6.0, mo_ftr, mo_atr, mo_fte, mo_ate, joint=False, maxiter=80, reg=1e-4)
    _, x_uh_jt = fit_talbot_model(r_uh, x_uh_fr, mo_ev_j, 6.0, mo_ftr, mo_atr, mo_fte, mo_ate, joint=True, maxiter=80, reg=1e-4)
    _, mo_p_uh_0s = map(np.asarray, r_uh(jnp.asarray(x_uh_fr), mo_ev_j, 6.0))
    _, mo_p_uh_jt = map(np.asarray, r_uh(jnp.asarray(x_uh_jt), mo_ev_j, 6.0))

    # Fit CTMC (fresh_only + joint)
    fr_all_mo, _, ec_mo = extract_general_snapshots(mo_tr, 98, mo_h, 6.0, mo_abs)
    row_s = np.maximum(ec_mo.sum(axis=1), 1.0)
    node_ex = np.array([-np.log(np.clip(fr_all_mo[u, 0, u] / max(fr_all_mo[u, 0].sum(), 1.0), 0.05, 0.99)) / float(mo_h[0]) for u in range(98)])
    e_prior = np.log(np.array([np.clip(node_ex[u] * (ec_mo[u, v] / row_s[u]), 1e-3, 10.0) for u, v in mo_edges]))
    r_ct, _ = make_exact_ctmc(98, mo_edges, mo_h, absorbing_node=mo_abs)
    fj_m, aj_m = jnp.asarray(mo_ftr), jnp.asarray(mo_atr)
    nfm, nam = float(max(mo_ftr.sum(), 1.0)), float(max(mo_atr.sum(), 1.0))

    def _wrap_vg(vg_fn):
        def _obj(z):
            v, g = vg_fn(jnp.asarray(z, dtype=jnp.float64))
            return float(v), np.asarray(g, dtype=np.float64)
        return _obj

    def _fit_ct(joint_f):
        @jax.jit
        def vg(w):
            def lf(ww):
                p = jnp.clip(r_ct(ww, mo_ev_j), 1e-12, 1.0)
                if joint_f:
                    return -0.5 * (jnp.sum(fj_m * jnp.log(p)) / nfm + jnp.sum(aj_m * jnp.log(p)) / nam) + 1e-5 * jnp.mean(ww**2)
                return -jnp.sum(fj_m * jnp.log(p)) / nfm + 1e-5 * jnp.mean(ww**2)
            return jax.value_and_grad(lf)(w)
        r = minimize(_wrap_vg(vg), e_prior.copy(), jac=True, method="L-BFGS-B", options={"maxiter": 80})
        return np.asarray(r_ct(jnp.asarray(r.x), mo_ev_j))

    mo_p_ct_0s = _fit_ct(False)
    mo_p_ct_jt = _fit_ct(True)

    # Fit 1L neural baselines on MOOC (fresh_only for warm-start + bootstrap; joint for S4D & 1L-Mamba)
    mo_ws_out = {}
    mo_preds_0s = {"talbot_drn": mo_p_talb_0s, "univ_hyper_pos": mo_p_uh_0s, "ctmc": mo_p_ct_0s}
    mo_preds_jt = {"talbot_drn": mo_p_talb_jt, "univ_hyper_pos": mo_p_uh_jt, "ctmc": mo_p_ct_jt}

    for kind in ("mamba", "s4d", "ltc", "latent_ode", "neural_cme"):
        init_n, roll_n, _ = make_scalable_neural_baseline(kind, 98, mo_edges, mo_h, absorbing_node=mo_abs, latent=12)
        @jax.jit
        def vg_fr(w, _r=roll_n):
            return jax.value_and_grad(lambda ww: -jnp.sum(fj_m * jnp.log(jnp.clip(_r(ww, mo_ev_j, 0.0), 1e-12, 1.0))) / nfm + 1e-4 * jnp.mean(ww**2))(w)
        def obj_fr(z, _vg=vg_fr):
            v, g = _vg(jnp.asarray(z, dtype=jnp.float64))
            return float(v), np.asarray(g, dtype=np.float64)
        rf = minimize(obj_fr, init_n(17, e_prior), jac=True, method="L-BFGS-B", options={"maxiter": 90})
        p_a0 = np.asarray(roll_n(jnp.asarray(rf.x), mo_ev_j, 0.0))
        p_a0_chk = _mooc_1l_warmstart_eval(kind, rf.x, 98, mo_edges, mo_h, mo_ev_j, mo_abs, age_h=0.0)
        assert np.allclose(p_a0, p_a0_chk, atol=1e-10), f"Warm-start age=0 parity failed for {kind}"
        p_ws = _mooc_1l_warmstart_eval(kind, rf.x, 98, mo_edges, mo_h, mo_ev_j, mo_abs, age_h=6.0)
        mo_preds_0s[kind] = p_a0
        mo_ws_out[kind] = {
            "clean_age0_aged_kl": round(weighted_kl(p_a0, mo_ate), 4),
            "clamped_warmstart_or_shifted_aged_kl": round(weighted_kl(p_ws, mo_ate), 4),
            "protocol": "time_shifted_t_plus_6h" if kind == "neural_cme" else "clamped_stay_6h_warmstart",
        }
        print(f"  [MOOC 1L {kind:10s}] age=0: {mo_ws_out[kind]['clean_age0_aged_kl']:.4f} | {mo_ws_out[kind]['protocol']}: {mo_ws_out[kind]['clamped_warmstart_or_shifted_aged_kl']:.4f}", flush=True)
        if kind in ("mamba", "s4d"):
            @jax.jit
            def vg_jt(w, _r=roll_n):
                return jax.value_and_grad(lambda ww: -0.5 * (jnp.sum(fj_m * jnp.log(jnp.clip(_r(ww, mo_ev_j, 0.0), 1e-12, 1.0))) / nfm + jnp.sum(aj_m * jnp.log(jnp.clip(_r(ww, mo_ev_j, 1.0), 1e-12, 1.0))) / nam) + 1e-4 * jnp.mean(ww**2))(w)
            def obj_jt(z, _vg=vg_jt):
                v, g = _vg(jnp.asarray(z, dtype=jnp.float64))
                return float(v), np.asarray(g, dtype=np.float64)
            rj = minimize(obj_jt, init_n(17, e_prior), jac=True, method="L-BFGS-B", options={"maxiter": 90})
            mo_preds_jt[kind] = np.asarray(roll_n(jnp.asarray(rj.x), mo_ev_j, 1.0))

    # Deep 2L-Mamba (134k params) on MOOC using exact archived winning hyperparams
    pf_m2, pa0_m2, pws_m2 = _fit_and_eval_deep_2l_mamba_mooc_fixed_cfg(
        98, mo_edges, mo_h, mo_ev_j, mo_ftr, mo_atr, mo_abs,
        joint=False, lr_star=0.01, wd_star=1e-4, steps_star=210, age_h=6.0,
    )
    _, pjt_m2, _ = _fit_and_eval_deep_2l_mamba_mooc_fixed_cfg(
        98, mo_edges, mo_h, mo_ev_j, mo_ftr, mo_atr, mo_abs,
        joint=True, lr_star=0.01, wd_star=1e-5, steps_star=120, age_h=6.0,
    )
    mo_preds_0s["deep_2layer_mamba"] = pa0_m2
    mo_preds_jt["deep_2layer_mamba"] = pjt_m2
    mo_ws_out["deep_2layer_mamba"] = {
        "fresh_kl": round(weighted_kl(pf_m2, mo_fte), 4),
        "clean_age0_aged_kl": round(weighted_kl(pa0_m2, mo_ate), 4),
        "clamped_warmstart_or_shifted_aged_kl": round(weighted_kl(pws_m2, mo_ate), 4),
        "protocol": "clamped_stay_6h_warmstart",
    }
    print(f"  [MOOC 2L-Mamba  ] fresh={mo_ws_out['deep_2layer_mamba']['fresh_kl']:.4f} | age=0: {mo_ws_out['deep_2layer_mamba']['clean_age0_aged_kl']:.4f} | clamped_6h: {mo_ws_out['deep_2layer_mamba']['clamped_warmstart_or_shifted_aged_kl']:.4f} | joint: {weighted_kl(pjt_m2, mo_ate):.4f}", flush=True)

    # Paired user-level bootstraps on MOOC
    mo_boot = {"zeroshot_aged_vs_talbot": {}, "joint_aged_vs_talbot": {}}
    for alt in ("univ_hyper_pos", "deep_2layer_mamba", "s4d", "mamba", "ctmc"):
        mo_boot["zeroshot_aged_vs_talbot"][f"{alt}_minus_talbot"] = paired_user_bootstrap_kl(mo_ag_u, mo_preds_0s["talbot_drn"], mo_preds_0s[alt])
        mo_boot["joint_aged_vs_talbot"][f"{alt}_minus_talbot"] = paired_user_bootstrap_kl(mo_ag_u, mo_preds_jt["talbot_drn"], mo_preds_jt[alt])
        b0 = mo_boot["zeroshot_aged_vs_talbot"][f"{alt}_minus_talbot"]
        bj = mo_boot["joint_aged_vs_talbot"][f"{alt}_minus_talbot"]
        print(
            f"  [MOOC Boot {alt:18s} - Talbot] 0-sh={b0['obs_diff_alt_minus_ref']:+.4f} {b0['ci95']} p={b0['p_value']:.4f} | "
            f"joint={bj['obs_diff_alt_minus_ref']:+.4f} {bj['ci95']} p={bj['p_value']:.4f}",
            flush=True,
        )
    out["mooc_warmstart_control"] = mo_ws_out
    out["mooc_user_bootstrap"] = mo_boot

    # === 2. StackOverflow (V=22, 401 held-out test users) ===
    print("\n=== Part 2B: StackOverflow (V=22, 401 test users) Paired User-Level Bootstraps ===", flush=True)
    so_tr, so_te, _ = load_stackoverflow()
    so_h = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
    so_ev, so_edges, so_el, so_ftr, so_atr, so_fte, so_ate = _prep_dataset(so_tr, so_te, 22, so_h, 2.0, None, 5)
    so_ev_j = jnp.asarray(so_ev, dtype=jnp.int32)
    so_fr_u, so_ag_u = extract_per_user_snapshots(so_te, 22, so_ev, so_h, 2.0, None)
    assert np.allclose(so_fr_u.sum(axis=0), so_fte) and np.allclose(so_ag_u.sum(axis=0), so_ate)

    r_so_h, _ = make_talbot_hyper_drn(22, so_edges, 4, so_h, absorbing_node=None, max_log_fast=5.3, n_talbot=16)
    th0_sh = np.concatenate([np.full(22, 1.5), np.full(22, -2.0), np.zeros(22), np.full(22, 0.5), so_el])
    _, x_sh_f = fit_talbot_model(r_so_h, th0_sh, so_ev_j, 2.0, so_ftr, so_atr, so_fte, so_ate, joint=False, maxiter=120, reg=1e-4)
    _, x_sh_j = fit_talbot_model(r_so_h, x_sh_f, so_ev_j, 2.0, so_ftr, so_atr, so_fte, so_ate, joint=True, maxiter=120, reg=1e-4)
    so_p_talb_fr, so_p_talb_0s = map(np.asarray, r_so_h(jnp.asarray(x_sh_f), so_ev_j, 2.0))
    _, so_p_talb_jt = map(np.asarray, r_so_h(jnp.asarray(x_sh_j), so_ev_j, 2.0))

    r_g3, _, _ = make_talbot_frailty_drn(22, so_edges, 4, so_h, n_classes=3, pure_frailty=True, absorbing_node=None, max_log_fast=5.3, n_talbot=16)
    th0_g3 = np.concatenate([np.full(22, -0.5), np.zeros(22), so_el, np.full(2, 1.2), np.zeros(22 * 3)])
    _, x_g3_f = fit_talbot_model(r_g3, th0_g3, so_ev_j, 2.0, so_ftr, so_atr, so_fte, so_ate, joint=False, maxiter=120, reg=1e-4)
    _, x_g3_j = fit_talbot_model(r_g3, x_g3_f, so_ev_j, 2.0, so_ftr, so_atr, so_fte, so_ate, joint=True, maxiter=120, reg=1e-4)
    so_p_g3_fr, so_p_g3_0s = map(np.asarray, r_g3(jnp.asarray(x_g3_f), so_ev_j, 2.0))
    _, so_p_g3_jt = map(np.asarray, r_g3(jnp.asarray(x_g3_j), so_ev_j, 2.0))

    r_g1, _, _ = make_talbot_frailty_drn(22, so_edges, 4, so_h, n_classes=1, pure_frailty=True, absorbing_node=None, max_log_fast=5.3, n_talbot=16)
    th0_g1 = np.concatenate([np.full(22, -0.5), np.zeros(22), so_el])
    _, x_g1_f = fit_talbot_model(r_g1, th0_g1, so_ev_j, 2.0, so_ftr, so_atr, so_fte, so_ate, joint=False, maxiter=120, reg=1e-4)
    so_p_g1_fr, so_p_g1_0s = map(np.asarray, r_g1(jnp.asarray(x_g1_f), so_ev_j, 2.0))

    fr_all_so, _, ec_so = extract_general_snapshots(so_tr, 22, so_h, 2.0, None)
    rs_so = np.maximum(ec_so.sum(axis=1), 1.0)
    ne_so = np.array([-np.log(np.clip(fr_all_so[u, 0, u] / max(fr_all_so[u, 0].sum(), 1.0), 0.05, 0.99)) / float(so_h[0]) for u in range(22)])
    ep_so = np.log(np.array([np.clip(ne_so[u] * (ec_so[u, v] / rs_so[u]), 1e-3, 10.0) for u, v in so_edges]))
    fj_s, aj_s = jnp.asarray(so_ftr), jnp.asarray(so_atr)
    nfs, nas = float(max(so_ftr.sum(), 1.0)), float(max(so_atr.sum(), 1.0))

    r_ct_s, _ = make_exact_ctmc(22, so_edges, so_h, absorbing_node=None)
    @jax.jit
    def vg_cts_f(w):
        return jax.value_and_grad(lambda ww: -jnp.sum(fj_s * jnp.log(jnp.clip(r_ct_s(ww, so_ev_j), 1e-12, 1.0))) / nfs + 1e-5 * jnp.mean(ww**2))(w)
    @jax.jit
    def vg_cts_j(w):
        return jax.value_and_grad(lambda ww: -0.5 * (jnp.sum(fj_s * jnp.log(jnp.clip(r_ct_s(ww, so_ev_j), 1e-12, 1.0))) / nfs + jnp.sum(aj_s * jnp.log(jnp.clip(r_ct_s(ww, so_ev_j), 1e-12, 1.0))) / nas) + 1e-5 * jnp.mean(ww**2))(w)
    rc_f = minimize(_wrap_vg(vg_cts_f), ep_so.copy(), jac=True, method="L-BFGS-B", options={"maxiter": 80})
    rc_j = minimize(_wrap_vg(vg_cts_j), ep_so.copy(), jac=True, method="L-BFGS-B", options={"maxiter": 80})
    so_p_ct_0s = np.asarray(r_ct_s(jnp.asarray(rc_f.x), so_ev_j))
    so_p_ct_jt = np.asarray(r_ct_s(jnp.asarray(rc_j.x), so_ev_j))

    in_sm, r_sm, _ = make_scalable_neural_baseline("mamba", 22, so_edges, so_h, absorbing_node=None, latent=12)
    @jax.jit
    def vg_sm_f(w):
        return jax.value_and_grad(lambda ww: -jnp.sum(fj_s * jnp.log(jnp.clip(r_sm(ww, so_ev_j, 0.0), 1e-12, 1.0))) / nfs + 1e-4 * jnp.mean(ww**2))(w)
    @jax.jit
    def vg_sm_j(w):
        return jax.value_and_grad(lambda ww: -0.5 * (jnp.sum(fj_s * jnp.log(jnp.clip(r_sm(ww, so_ev_j, 0.0), 1e-12, 1.0))) / nfs + jnp.sum(aj_s * jnp.log(jnp.clip(r_sm(ww, so_ev_j, 1.0), 1e-12, 1.0))) / nas) + 1e-4 * jnp.mean(ww**2))(w)
    rsm_f = minimize(_wrap_vg(vg_sm_f), in_sm(17, ep_so), jac=True, method="L-BFGS-B", options={"maxiter": 100})
    rsm_j = minimize(_wrap_vg(vg_sm_j), in_sm(17, ep_so), jac=True, method="L-BFGS-B", options={"maxiter": 100})
    so_p_mmb_0s = np.asarray(r_sm(jnp.asarray(rsm_f.x), so_ev_j, 0.0))
    so_p_mmb_jt = np.asarray(r_sm(jnp.asarray(rsm_j.x), so_ev_j, 1.0))

    so_boot = {
        "fresh_talbot_minus_frailty_g3": paired_user_bootstrap_kl(so_fr_u, so_p_g3_fr, so_p_talb_fr),
        "fresh_g1_minus_frailty_g3": paired_user_bootstrap_kl(so_fr_u, so_p_g3_fr, so_p_g1_fr),
        "zeroshot_aged_talbot_minus_g1": paired_user_bootstrap_kl(so_ag_u, so_p_g1_0s, so_p_talb_0s),
        "zeroshot_aged_g3_minus_mamba1l": paired_user_bootstrap_kl(so_ag_u, so_p_mmb_0s, so_p_g3_0s),
        "joint_aged_ctmc_minus_frailty_g3": paired_user_bootstrap_kl(so_ag_u, so_p_g3_jt, so_p_ct_jt),
        "joint_aged_g3_minus_mamba1l": paired_user_bootstrap_kl(so_ag_u, so_p_mmb_jt, so_p_g3_jt),
    }
    for k, b in so_boot.items():
        print(f"  [SO Boot {k:34s}] diff={b['obs_diff_alt_minus_ref']:+.4f} {b['ci95']} p={b['p_value']:.4f}", flush=True)
    out["stackoverflow_user_bootstrap"] = so_boot
    return out


def main() -> None:
    t0 = perf_counter()
    hdk_ws = run_helpdesk_warmstart_control()
    mo_so = run_mooc_and_so_controls_and_bootstraps()
    out = {
        "helpdesk_5fold_warmstart_control": hdk_ws,
        **mo_so,
        "total_seconds": round(perf_counter() - t0, 2),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_PATH} in {out['total_seconds']}s.", flush=True)


if __name__ == "__main__":
    main()

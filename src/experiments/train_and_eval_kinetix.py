from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Iterable, Union, Literal, Tuple

import tqdm
import os
import equinox as eqx
import jax
from jax import random as jr, numpy as jnp
from jax import lax
import numpy as np
import optax
import wandb
import matplotlib.pyplot as plt

from tools.log import LOG
from lib.jax.clifford.clifford import CliffordModelConfig, inner_product
from lib.jax.clifford.gatr import CliffordTransformerModel
from lib.jax.clifford.mlp_jax import MLPConfig
from experiments.env_utils import State, extract_state_and_masks_from_obs
from experiments.kinetix_entities_dataset import (
    DataKinetixEntities,
    DataKinetixEntitiesConfig,
)
from experiments.utils import (
    SpatialKind,
    DualVariant,
    VelConst,
    AngVelMode,
)
from lib.jax.models.transformer import TransformerModel

from experiments.plot import plot_rollout


@dataclass
class KinetixConfig:
    kin_include_position: bool = True
    kin_include_velocity: bool = True
    kin_include_roles: bool = True
    kin_include_scalars: bool = True
    kin_include_triangle_flag: bool = True

    # For the 'kinetix' encoder
    kin_pos_kind: SpatialKind = SpatialKind.DUAL
    kin_vel_kind: SpatialKind = SpatialKind.DUAL
    kin_dual_variant: DualVariant = DualVariant.CORRECT
    kin_vel_const: VelConst = VelConst.E12
    kin_add_rotor_mv: bool = True
    kin_include_polygon_vertices: bool = True
    kin_angvel_mode: AngVelMode = AngVelMode.BIVECTOR


@dataclass
class Config:
    model: Union[CliffordModelConfig, MLPConfig]
    data: DataKinetixEntitiesConfig

    epochs: int = 10_000
    log_every: int = 100
    log_embed_roundtrip_video: bool = False
    log_dataset_videos: bool = False
    eval_rollout_len: int = 20
    loss: str = 'l2'  # "l1" or "l2"
    loss_space: Literal['raw', 'mv'] = 'raw'
    mv_metric: Literal['l1', 'l2', 'clifford'] = 'l2'
    mv_compare: Literal['plain', 'compose'] = 'plain'
    mv_blade_weights: Tuple[float, ...] | None = None
    learning_rate: float = 5e-4
    weight_decay: float = 3e-6
    seed: int = 0
    project: str = 'geometric_core_priors_kinetix'
    log_pixel_rollouts: bool = False
    num_pixel_rollouts: int = 1
    pixel_rollout_mode: Literal['episodes', 'subsequences'] = 'episodes'
    pixel_rollout_stride: int = 16
    group: str = None
    sequence_len: int = 1
    val_sequence_len: int | None = None
    extra: object = None


def _masked_l1(pred, targ, mask):
    num = jnp.sum(jnp.abs(pred - targ) * mask)
    den = jnp.maximum(1.0, jnp.sum(mask))
    return num / den


def _masked_l2(pred, targ, mask):
    num = jnp.sum(((pred - targ) ** 2) * mask)
    den = jnp.maximum(1.0, jnp.sum(mask))
    return num / den


def _mv_loss(pred_mv, targ_mv, *, metric: str, blade_weights: jnp.ndarray | None):
    """
    pred_mv, targ_mv: (B, M, 8)
    metric: 'l2' | 'l1' | 'clifford'
    blade_weights: (8,) or None
    Returns scalar (mean over batch & MV slots).
    """
    diff = pred_mv - targ_mv  # (B, M, 8)
    if blade_weights is None:
        w = 1.0
        dw = diff
    else:
        # broadcast weights to (..., 8)
        w = blade_weights.reshape((1, 1, 8))
        dw = diff * w

    if metric == 'l2':
        # sum over blades -> (B, M), then mean
        per = jnp.sum(dw * dw, axis=-1)
        return jnp.mean(per)
    elif metric == 'l1':
        per = jnp.sum(jnp.abs(dw), axis=-1)
        return jnp.mean(per)
    elif metric == 'clifford':
        # Clifford inner product on diff (optionally blade-weighted)
        # inner_product returns (..., 1); squeeze and mean over (B, M)
        ip = inner_product(dw, dw)[..., 0]  # (B, M)
        return jnp.mean(ip)
    else:
        raise ValueError(f'Unknown mv metric: {metric}')


def _flatten_mv_array(arr: jnp.ndarray) -> tuple[jnp.ndarray, int, int]:
    """Collapse any leading dimensions into batch; keep (tokens, blades) axes."""
    arr = jnp.asarray(arr)
    if arr.ndim < 3:
        raise ValueError(f'MV array must have rank >= 3; got {arr.shape}')
    mv_tokens = arr.shape[-2]
    mv_width = arr.shape[-1]
    flat = arr.reshape(-1, mv_tokens, mv_width)
    return flat, int(mv_tokens), int(mv_width)


def rollout_many(
    ds,
    model,
    config: Config,
    n_frames: int = 100,
    n_seq: int = 4,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Vectorized closed-loop rollouts on validation split.
    with a moving context window of length L.

    Returns:
        frames:  (n_seq, n_frames, D) predicted sequences (normalized units)
        targets: (n_seq, n_frames, D) ground-truth next frames (normalized units)
        masks:   (n_seq, n_frames, D) validation masks aligned with targets

    Notes:
        - Assumes validation dataset is ordered (no shuffle)
        - Uses the first n_seq*(n_frames+1) validation rows and reshapes them
          into n_seq contiguous windows of length (n_frames+1).
        - Works for both pos/vel and entities datasets because it operates in the
          flat feature space (D).
    """
    L = int(max(1, (config.val_sequence_len or config.sequence_len)))
    assert (n_frames + L) <= config.data.val_chunk_len, (
        f'n_frames+L={n_frames + L} must be <= val_chunk_len={config.data.val_chunk_len}'
    )

    Xva, _, Mva = ds.val_ds.arrays  # (N_val, D) each
    D = Xva.shape[1]
    need = n_seq * (n_frames + L)
    if Xva.shape[0] < need:
        raise ValueError(
            f'Not enough validation samples ({Xva.shape[0]}) to build '
            f'{n_seq} windows of length {n_frames + L}.'
        )

    # Build contiguous windows (n_seq, n_frames+L, D)
    Xw = Xva[:need].reshape(n_seq, n_frames + L, D)
    Mw = Mva[:need].reshape(n_seq, n_frames + L, D)

    # Initial history (B, L, D) and a constant active-token mask for the window
    x0 = Xw[:, :L, :]
    m_hist = Mw[:, :L, :]  # (B, L, D)
    active = ds.mask_to_entity_tokens(m_hist).reshape(n_seq, -1)  # (B, L*tokens)

    def step(x_hist, t_idx):
        # logits for all L timesteps; use the last one
        logits = _model_logits_seq(model, x_hist, active)  # (B, L, D)
        d_last = logits[:, -1, :]  # (B, D)
        x_last = x_hist[:, -1, :]  # (B, D)
        x_next = (x_last + d_last) if ds.cfg.delta else d_last  # (B, D)
        x_hist_next = jnp.concatenate([x_hist[:, 1:, :], x_next[:, None, :]], axis=1)
        return x_hist_next, x_next

    # Scan over time (vectorized over the batch dimension n_seq)
    _, frames_TBD = lax.scan(step, x0, jnp.arange(n_frames))  # (n_frames, n_seq, D)
    frames = jnp.swapaxes(frames_TBD, 0, 1)  # -> (n_seq, n_frames, D)

    # Align GT and masks to the starts of each prediction step
    targets = Xw[:, L:, :]  # (n_seq, n_frames, D)
    masks = Mw[:, L:, :]  # (n_seq, n_frames, D)
    return frames, targets, masks


def rollout(ds, model, config: Config, n_frames: int = 100):
    """Backwards-compatible wrapper: single sequence rollout."""
    frames, targets, masks = rollout_many(ds, model, config, n_frames=n_frames, n_seq=1)
    return frames[0], targets[0], masks[0]


def rollout_rmse(frames, targets, mask, clamp_frames=None):
    if clamp_frames is not None:
        frames = frames[:clamp_frames]
        targets = targets[:clamp_frames]
    return jnp.sqrt(jnp.sum((targets - frames) ** 2 * mask))


def compute_batch_rollout_rmse(
    frames: jnp.ndarray,  # (n_seq, n_frames, D)
    targets: jnp.ndarray,  # (n_seq, n_frames, D)
    masks: jnp.ndarray,  # (n_seq, n_frames, D)
    *,
    clamp_frames: int | None = None,
    normalize: bool = True,
    mask_vec: jnp.ndarray | None = None,  # optional (D,) broadcast mask
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Returns:
        rmse_per_seq: (n_seq,) RMSE for each sequence
        rmse_mean:    scalar average across sequences

    normalize=True  -> RMSE = sqrt( sum(err^2 * mask) / max(1, sum(mask)) )
    normalize=False -> RMSE = sqrt( sum(err^2 * mask) ), matching legacy behavior.
    """
    if clamp_frames is not None:
        frames = frames[:, :clamp_frames, :]
        targets = targets[:, :clamp_frames, :]
        masks = masks[:, :clamp_frames, :]

    if mask_vec is not None:
        masks = masks * mask_vec[None, None, :]

    err2 = (targets - frames) ** 2
    num = jnp.sum(err2 * masks, axis=(1, 2))  # (n_seq,)
    if normalize:
        den = jnp.maximum(1.0, jnp.sum(masks, axis=(1, 2)))  # (n_seq,)
    else:
        den = 1.0
    rmse_per_seq = jnp.sqrt(num / den)  # (n_seq,)
    rmse_mean = jnp.mean(rmse_per_seq)
    return rmse_per_seq, rmse_mean


def batch_rmse_metrics(
    frames: jnp.ndarray,
    targets: jnp.ndarray,
    masks: jnp.ndarray,
    *,
    clamp_list: Iterable[int | None] = (10, 20, 50, None),
    normalize: bool = True,
    mask_vec: jnp.ndarray | None = None,
    prefix: str = 'rollout_rmse',
) -> Dict[str, float]:
    """
    Builds a flat dict of metrics:
      { f"{prefix}_{K}_frames/mean": float, f"{prefix}_{K}_frames/seq_i": float, ... }
    where K ∈ clamp_list (use None to denote “all” frames; the key will include 'None').
    """
    metrics: Dict[str, float] = {}
    for cf in clamp_list:
        rmse_seq, rmse_mean = compute_batch_rollout_rmse(
            frames,
            targets,
            masks,
            clamp_frames=cf,
            normalize=normalize,
            mask_vec=mask_vec,
        )
        metrics[f'{prefix}/{cf}_frames_mean'] = float(rmse_mean)
        # Per-sequence values (optional)
    return metrics


def batch_euler_defect_metrics(
    ds,
    key,
    seqs_norm: jnp.ndarray,  # (n_seq, T_plus_1, D)  normalized; includes the initial x̂0
    *,
    clamp_list: Iterable[int | None] = (10, 20, 50, None),
    prefix: str = 'euler_defect_val',
    feature_masks: jnp.ndarray | None = None,  # optional (n_seq, T_pred, D) masks
) -> Dict[str, float]:
    """
    Compute strong Euler-defect per sequence and mean, for several clamp horizons.

    seqs_norm must be the model's predicted rollouts (normalized) with the *initial*
    starting state prepended: shape (n_seq, T+1, D).
    """
    n_seq, T1, _ = seqs_norm.shape  # T1 = T_pred + 1
    out: Dict[str, float] = {}

    for cf in clamp_list:
        # use first K predicted steps; need K+1 states (including x̂0)
        K = (T1 - 1) if cf is None else int(min(cf, T1 - 1))
        vals_global = []
        vals_per_var = []
        key, *keys_seq = jr.split(key, n_seq + 1)
        for i in range(n_seq):
            ki = keys_seq[i]
            seq_i = seqs_norm[i, : K + 1, :]  # (K+1, D)
            mask_i = None
            if feature_masks is not None:
                mask_i = jnp.asarray(feature_masks[i, :K, :], jnp.float32)
            res = compute_euler_defect(ki, seq_i, ds, normalized=True, feature_mask=mask_i)
            vals_global.append(res.rmse_global)
            vals_per_var.append(res.rmse_per_var)
        vals_global = jnp.asarray(vals_global, jnp.float32)
        vals_per_var = jnp.asarray(vals_per_var, jnp.float32)

        out[f'{prefix}/{cf}_frames_mean'] = float(jnp.mean(vals_global))
        for var_idx, var_label in enumerate(res.labels_per_var):
            out[f'{prefix}/{var_label}/{cf}_frames_mean'] = float(
                jnp.mean(vals_per_var[:, var_idx])
            )
        # If you want per-sequence values, you can also log them here.

    return out


# ------------------------- Pixel rollout helpers -------------------------


def _compute_dynamic_indices(env_params, static_env_params, kin: KinetixConfig | None = None):
    """Return dynamic column indices for each entity block, parameterized by roles/bindings."""
    Bm = int(static_env_params.num_motor_bindings)
    Bt = int(static_env_params.num_thruster_bindings)

    # Shapes (polygons, circles) share a base layout.
    # x,y,vx,vy,tanh(ω/10), sinθ(12), cosθ(13)
    keep = []
    if kin is None or kin.kin_include_position:
        keep += [0, 1]
    if kin is None or kin.kin_include_velocity:
        keep += [2, 3]
    # ω column only if not dropped
    if kin is None or kin.kin_angvel_mode != AngVelMode.DROP:
        keep += [7]
    # sinθ, cosθ only if we include a rotor mv
    if kin is None or kin.kin_add_rotor_mv:
        keep += [12, 13]
    shape_dyn = jnp.array(keep, dtype=jnp.int32)

    # Joints: indices depend on #motor bindings (Bm)
    j_srot, j_crot, j_mon = 6, 7, 10
    after_bind = 12 + Bm  # min_s starts here
    j_dmin, j_dmax = after_bind + 4, after_bind + 5
    joints_dyn = jnp.array([j_srot, j_crot, j_mon, j_dmin, j_dmax], dtype=jnp.int32)

    # Thrusters: indices depend on thruster bindings (Bt)
    th_srot = 3 + Bt
    th_crot = th_srot + 1
    th_power = th_crot + 1
    thr_dyn = jnp.array([th_srot, th_crot, th_power], dtype=jnp.int32)

    return {
        'polygons': shape_dyn,
        'circles': shape_dyn,
        'joints': joints_dyn,
        'thrusters': thr_dyn,
    }


def _build_flat_dynamic_mask(shape_info, env_params, static_env_params):
    """Return a (D,) float32 mask of 1s only at dynamic columns in the flat entities vector."""
    dyn = _compute_dynamic_indices(env_params, static_env_params)
    nP, Dp = int(shape_info['nP']), int(shape_info['Dp'])
    nC, Dc = int(shape_info['nC']), int(shape_info['Dc'])
    nJ, Dj = int(shape_info['nJ']), int(shape_info['Dj'])
    nT, Dt = int(shape_info['nT']), int(shape_info['Dt'])
    D_total = nP * Dp + nC * Dc + nJ * Dj + nT * Dt
    mask = jnp.zeros((D_total,), dtype=jnp.float32)
    a = 0
    # polygons
    for _ in range(nP):
        mask = mask.at[a + dyn['polygons']].set(1.0)
        a += Dp
    # circles
    for _ in range(nC):
        mask = mask.at[a + dyn['circles']].set(1.0)
        a += Dc
    # joints
    for _ in range(nJ):
        mask = mask.at[a + dyn['joints']].set(1.0)
        a += Dj
    # thrusters
    for _ in range(nT):
        mask = mask.at[a + dyn['thrusters']].set(1.0)
        a += Dt
    return mask


def _flatten_entities_state(S: State, shape_info):
    """Flatten (T, …) entity tensors to (T, D) matching DataKinetixEntities' layout."""
    T = S.polygons.shape[0]
    nP, Dp = int(shape_info['nP']), int(shape_info['Dp'])
    nC, Dc = int(shape_info['nC']), int(shape_info['Dc'])
    nJ, Dj = int(shape_info['nJ']), int(shape_info['Dj'])
    nT, Dt = int(shape_info['nT']), int(shape_info['Dt'])

    def _maybe_block(arr, n, d):
        if n == 0:
            return jnp.zeros((T, 0), dtype=jnp.float32)
        return arr[:, :n, :d].reshape(T, -1)

    P = _maybe_block(S.polygons, nP, Dp)
    C = _maybe_block(S.circles, nC, Dc)
    J = _maybe_block(S.joints, nJ, Dj)
    Th = _maybe_block(S.thrusters, nT, Dt)
    return jnp.concatenate([P, C, J, Th], axis=1)


def _flatten_mask_state(M: State, shape_info) -> jnp.ndarray:
    """Expand episodic State masks to flat (T, D) by repeating per-object masks along feature dims."""
    T = int(M.polygons.shape[0])
    nP, Dp = int(shape_info['nP']), int(shape_info['Dp'])
    nC, Dc = int(shape_info['nC']), int(shape_info['Dc'])
    nJ, Dj = int(shape_info['nJ']), int(shape_info['Dj'])
    nT, Dt = int(shape_info['nT']), int(shape_info['Dt'])

    def block(mask_block, n, d):
        if n == 0 or d == 0:
            return jnp.zeros((T, 0), jnp.float32)
        mb = mask_block[:, :n]  # (T, n)
        rep = jnp.repeat(mb[..., None], d, axis=-1)  # (T, n, d)
        return rep.reshape(T, -1).astype(jnp.float32)

    P = block(M.polygons, nP, Dp)
    C = block(M.circles, nC, Dc)
    J = block(M.joints, nJ, Dj)
    Th = block(M.thrusters, nT, Dt)
    return jnp.concatenate([P, C, J, Th], axis=1)


def _select_alive_dynamic_indices_and_labels(ds, t0: int = 1):
    """
    Build a flat index vector over the (P,C,J,T) layout selecting only
    the dynamic columns of objects that are alive at timestep t0.
    Also return semantic labels for each selected column.
    """
    dyn = _compute_dynamic_indices(ds.env_params, ds.static_env_params)

    def names_for(head: str):
        if head in ('polygons', 'circles'):
            return ['x', 'y', 'vx', 'vy', 'tanhw', 'sθ', 'cθ']
        if head == 'joints':
            return ['srot', 'crot', 'mon', 'dmin', 'dmax']
        if head == 'thrusters':
            return ['srot', 'crot', 'power']
        return []

    nP, Dp = int(ds.shape_info['nP']), int(ds.shape_info['Dp'])
    nC, Dc = int(ds.shape_info['nC']), int(ds.shape_info['Dc'])
    nJ, Dj = int(ds.shape_info['nJ']), int(ds.shape_info['Dj'])
    nT, Dt = int(ds.shape_info['nT']), int(ds.shape_info['Dt'])

    idxs = []
    labels = []

    a = 0  # running offset in the flattened (P,C,J,T) layout

    # Polygons block
    if nP:
        aliveP = ds.M_full.polygons[t0][:nP]
        cols = list(map(int, dyn['polygons'].tolist()))
        names = names_for('polygons')
        for p in range(nP):
            if bool(aliveP[p]):
                row_off = a + p * Dp
                for k, c in enumerate(cols):
                    idxs.append(row_off + c)
                    labels.append(f'P{p + 1}:{names[k]}')
        a += nP * Dp
    else:
        a += nP * Dp

    # Circles block
    if nC:
        aliveC = ds.M_full.circles[t0][:nC]
        cols = list(map(int, dyn['circles'].tolist()))
        names = names_for('circles')
        for c in range(nC):
            if bool(aliveC[c]):
                row_off = a + c * Dc
                for k, col in enumerate(cols):
                    idxs.append(row_off + col)
                    labels.append(f'C{c + 1}:{names[k]}')
        a += nC * Dc
    else:
        a += nC * Dc

    # Joints block
    if nJ:
        aliveJ = ds.M_full.joints[t0][:nJ]
        cols = list(map(int, dyn['joints'].tolist()))
        names = names_for('joints')
        for j in range(nJ):
            if bool(aliveJ[j]):
                row_off = a + j * Dj
                for k, col in enumerate(cols):
                    idxs.append(row_off + col)
                    labels.append(f'J{j + 1}:{names[k]}')
        a += nJ * Dj
    else:
        a += nJ * Dj

    # Thrusters block
    if nT:
        aliveT = ds.M_full.thrusters[t0][:nT]
        cols = list(map(int, dyn['thrusters'].tolist()))
        names = names_for('thrusters')
        for t in range(nT):
            if bool(aliveT[t]):
                row_off = a + t * Dt
                for k, col in enumerate(cols):
                    idxs.append(row_off + col)
                    labels.append(f'Th{t + 1}:{names[k]}')
        a += nT * Dt
    else:
        a += nT * Dt

    if len(idxs) == 0:
        return jnp.zeros((0,), dtype=jnp.int32), []

    return jnp.array(idxs, dtype=jnp.int32), labels


def _replace_entities_dynamic(
    S_base: State,
    X_flat: jnp.ndarray,  # (T, D) unnormalized predictions
    shape_info,
    env_params,
    static_env_params,
    alive: State | None = None,
) -> State:
    """Replace only dynamic columns of each entity block from X_flat into S_base,
    and only for objects that are alive (if 'alive' is provided)."""
    T = X_flat.shape[0]
    nP, Dp = int(shape_info['nP']), int(shape_info['Dp'])
    nC, Dc = int(shape_info['nC']), int(shape_info['Dc'])
    nJ, Dj = int(shape_info['nJ']), int(shape_info['Dj'])
    nT, Dt = int(shape_info['nT']), int(shape_info['Dt'])

    dyn = _compute_dynamic_indices(env_params, static_env_params)

    # Slice flat predictions into (T, n, d) blocks
    a = 0

    def _take_block(n, d):
        nonlocal a
        if n == 0:
            return jnp.zeros((T, 0, 0), dtype=jnp.float32)
        blk = X_flat[:, a : a + n * d].reshape(T, n, d)
        a += n * d
        return blk

    P_pred = _take_block(nP, Dp)
    C_pred = _take_block(nC, Dc)
    J_pred = _take_block(nJ, Dj)
    Th_pred = _take_block(nT, Dt)

    # Alive masks (T, n) -> broadcast to (T, n, d_dyn)
    if alive is None:
        aliveP = jnp.ones((T, nP), dtype=bool)
        aliveC = jnp.ones((T, nC), dtype=bool)
        aliveJ = jnp.ones((T, nJ), dtype=bool)
        aliveT = jnp.ones((T, nT), dtype=bool)
    else:
        aliveP = alive.polygons[:, :nP] if nP else jnp.zeros((T, 0), bool)
        aliveC = alive.circles[:, :nC] if nC else jnp.zeros((T, 0), bool)
        aliveJ = alive.joints[:, :nJ] if nJ else jnp.zeros((T, 0), bool)
        aliveT = alive.thrusters[:, :nT] if nT else jnp.zeros((T, 0), bool)

    # Start from base GT window
    P_out = S_base.polygons[:T]
    C_out = S_base.circles[:T]
    J_out = S_base.joints[:T]
    Th_out = S_base.thrusters[:T]

    def _apply(head_out, pred, alive_head, d_total, dyn_cols):
        if pred.shape[1] == 0:
            return head_out
        # mask over last dim selecting *only* dynamic columns
        col_mask = jnp.zeros((d_total,), dtype=bool).at[dyn_cols].set(True)  # (d_total,)
        col_mask = col_mask[None, None, :].astype(bool)  # (1,1,d_total)
        # alive broadcast to (T, n, d_total) but only affects dyn columns
        alive3 = alive_head[..., None]  # (T, n, 1)
        write_mask = alive3 & col_mask  # (T, n, d_total)
        # Base sub-block (first n rows; keep non-dynamic cols + inactive rows)
        base_sub = head_out[:, : pred.shape[1], :]
        updated = jnp.where(write_mask, pred, base_sub)
        return head_out.at[:, : pred.shape[1], :].set(updated)

    P_out = _apply(P_out, P_pred, aliveP, Dp, dyn['polygons']) if nP else P_out
    C_out = _apply(C_out, C_pred, aliveC, Dc, dyn['circles']) if nC else C_out
    J_out = _apply(J_out, J_pred, aliveJ, Dj, dyn['joints']) if nJ else J_out
    Th_out = _apply(Th_out, Th_pred, aliveT, Dt, dyn['thrusters']) if nT else Th_out

    return State(polygons=P_out, circles=C_out, joints=J_out, thrusters=Th_out)


@dataclass
class EulerDefectResults:
    rmse_global: object
    rmse_per_var: object
    labels_per_var: object


def compute_euler_defect(
    key,
    rollout_sequence: jnp.ndarray,  # (T, D); must include initial x̂0 at index 0
    ds,
    *,
    normalized: bool = False,
    action_index: int = 0,
    include_blocks: tuple[str, ...] = ('polygons', 'circles'),  # minimal strong metric on shapes
    actions_per_t: jnp.ndarray | None = None,  # (T-1,), int32
    step_keys_per_t: jnp.ndarray | None = None,  # (T-1, 2)
    S_base_override: State | None = None,  # shapes (T, …) matching rollout_sequence
    M_base_override: State | None = None,  # shapes (T, …)
    feature_mask: jnp.ndarray | None = None,  # optional (T-1, D) mask to apply
) -> EulerDefectResults:
    """
    Strong Euler-defect:  || x̂_{t+1}  -  Φ( x̂_t ) ||  over dynamic columns of alive entities.

    Args:
        key: jr.PRNGKey
        rollout_sequence: (T, D) flat entities, normalized or raw (set normalized=True if normalized).
        ds: DataKinetixEntities with ds.env, ds.env_params, ds.static_env_params, ds.shape_info.
        normalized: if True, denormalize internally.
        action_index: default action index to use if actions_per_t is not provided.
        include_blocks: which entity blocks participate in the mask.
        actions_per_t: optional (T-1,) int32 array of actions to use at each step.
        step_keys_per_t: optional (T-1, 2) array of PRNGKeys to use at each step.
        S_base_override: optional State to use as base GT window instead of ds.S_full.
        M_base_override: optional State to use as alive mask instead of ds.M_full.
    Returns:
        Scalar jnp.float32 RMSE.
    """

    X = rollout_sequence
    if normalized:
        X = ds.denormalize(X)  # -> raw (T, D)

    T = int(X.shape[0])

    # We compare pairs for t=0..T-2: next_flat_raw vs engine_next_flat
    next_flat = X[1:, :]  # (T-1, D)

    # ---- Base GT window for static columns;
    # Allow override for tests to match the exact window ---
    if S_base_override is not None and M_base_override is not None:
        S_base = S_base_override
        M_base = M_base_override
        assert int(S_base.polygons.shape[0]) >= T and int(M_base.polygons.shape[0]) >= T, (
            'Override windows must be at least length T.'
        )
    else:
        S_base = State(
            polygons=ds.S_full.polygons[:T],
            circles=ds.S_full.circles[:T],
            joints=ds.S_full.joints[:T],
            thrusters=ds.S_full.thrusters[:T],
        )
        M_base = State(
            polygons=ds.M_full.polygons[:T],
            circles=ds.M_full.circles[:T],
            joints=ds.M_full.joints[:T],
            thrusters=ds.M_full.thrusters[:T],
        )

    # Overwrite only dynamic cols for alive objects from predicted flat sequence
    S_pred_all = _replace_entities_dynamic(
        S_base=S_base,
        X_flat=X,  # raw
        shape_info=ds.shape_info,
        env_params=ds.env_params,
        static_env_params=ds.static_env_params,
        alive=M_base,  # write only for alive entities
    )

    # States we will step from (t = 0..T-2)
    S_pred_t = State(
        polygons=S_pred_all.polygons[:-1],
        circles=S_pred_all.circles[:-1],
        joints=S_pred_all.joints[:-1],
        thrusters=S_pred_all.thrusters[:-1],
    )

    M_pred_t = State(
        polygons=M_base.polygons[:-1],
        circles=M_base.circles[:-1],
        joints=M_base.joints[:-1],
        thrusters=M_base.thrusters[:-1],
    )

    S_pred_t_full, M_pred_t_full = ds.expand_states_with_static_polygons(S_pred_t, M_pred_t)

    # ---- Build a template EnvState once; convert each S_pred_t[t] -> EnvState
    key, k0 = jr.split(key)
    _, template_env_state = ds.env.reset(k0, ds.env_params)

    nP = int(ds.shape_info['nP'])
    Dp = int(ds.shape_info['Dp'])
    nC, Dc = int(ds.shape_info['nC']), int(ds.shape_info['Dc'])
    nJ, Dj = int(ds.shape_info['nJ']), int(ds.shape_info['Dj'])
    nT, Dt = int(ds.shape_info['nT']), int(ds.shape_info['Dt'])

    def _state_to_envstate_one(S_one: State, M_one: State):
        st = template_env_state

        # --- Polygons ---
        nP_total = int(S_one.polygons.shape[0])
        if nP_total:
            P = S_one.polygons[:, :Dp]  # (nP, Dp)
            pos = P[:, 0:2]
            vel = P[:, 2:4]
            w = jnp.arctanh(jnp.clip(P[:, 7], -0.999, 0.999)) * 10.0
            th = jnp.arctan2(P[:, 12], P[:, 13])
            st = st.replace(
                polygon=st.polygon.replace(
                    position=pos[:nP_total],
                    velocity=vel[:nP_total],
                    rotation=th[:nP_total],
                    angular_velocity=w[:nP_total],
                    active=(
                        M_one.polygons[:nP_total] if M_one.polygons.shape[0] else st.polygon.active
                    ),
                )
            )

        # --- Circles ---
        if nC:
            C = S_one.circles[:, :Dc]
            pos = C[:, 0:2]
            vel = C[:, 2:4]
            w = jnp.arctanh(jnp.clip(C[:, 7], -0.999, 0.999)) * 10.0
            th = jnp.arctan2(C[:, 12], C[:, 13])
            st = st.replace(
                circle=st.circle.replace(
                    position=pos[:nC],
                    velocity=vel[:nC],
                    rotation=th[:nC],
                    angular_velocity=w[:nC],
                    active=(M_one.circles[:nC] if M_one.circles.shape[0] else st.circle.active),
                )
            )

        # Joints/thrusters omitted in minimal metric (can extend later).
        return st

    # Build EnvState for every t in parallel
    def _build_envstate_t(t_idx):
        return _state_to_envstate_one(
            State(
                polygons=S_pred_t_full.polygons[t_idx],
                circles=S_pred_t_full.circles[t_idx][:nC],
                joints=S_pred_t_full.joints[t_idx][:nJ],
                thrusters=S_pred_t_full.thrusters[t_idx][:nT],
            ),
            State(
                polygons=M_pred_t_full.polygons[t_idx],
                circles=M_pred_t_full.circles[t_idx][:nC],
                joints=M_pred_t_full.joints[t_idx][:nJ],
                thrusters=M_pred_t_full.thrusters[t_idx][:nT],
            ),
        )

    env_states_t = jax.vmap(_build_envstate_t)(jnp.arange(T - 1))

    # ---- Step env from each predicted state; use obs for decoding (exactly like dataset)
    # Use provided actions/keys if present
    if actions_per_t is None:
        actions = jnp.full((T - 1,), jnp.int32(action_index))
    else:
        actions = jnp.asarray(actions_per_t, jnp.int32)

    if step_keys_per_t is None:
        step_keys = jr.split(key, T - 1)
    else:
        step_keys = jnp.asarray(step_keys_per_t)

    obs_next, _env_next, _reward, _done, _info = jax.vmap(ds.env.step, in_axes=(0, 0, 0, None))(
        step_keys, env_states_t, actions, ds.env_params
    )

    # Extract symbolic states & masks from observations (time-batched)
    S_dict, M_dict = extract_state_and_masks_from_obs(obs_next)
    S_next = State(
        polygons=jnp.asarray(S_dict['polygons'], jnp.float32),
        circles=jnp.asarray(S_dict['circles'], jnp.float32),
        joints=jnp.asarray(S_dict['joints'], jnp.float32),
        thrusters=jnp.asarray(S_dict['thrusters'], jnp.float32),
    )
    M_next = State(
        polygons=jnp.asarray(M_dict['polygon_mask'], bool),
        circles=jnp.asarray(M_dict['circle_mask'], bool),
        joints=jnp.asarray(M_dict['joint_mask'], bool),
        thrusters=jnp.asarray(M_dict['thruster_mask'], bool),
    )

    # Flatten engine's next states to the same (T-1, D) layout
    engine_next_flat = _flatten_entities_state(S_next, ds.shape_info)  # (T-1, D)

    # ---- Build per-timestep mask over dynamic cols of alive entities (shapes only by default)
    dyn = _compute_dynamic_indices(ds.env_params, ds.static_env_params)
    dyn_indices, dyn_labels = _select_alive_dynamic_indices_and_labels(ds)

    def _alive_dyn_mask_time(M_one: State):
        # Build (D,) mask for one timestep.
        parts = []
        # polygons
        if nP:
            col_mask = jnp.zeros((Dp,), bool).at[dyn['polygons']].set(True)  # (Dp,)
            mask3 = M_one.polygons[:nP][..., None] & col_mask[None, :]  # (nP, Dp)
            parts.append(mask3.reshape(-1))
        else:
            parts.append(jnp.zeros((0,), bool))
        # circles
        if nC:
            col_mask = jnp.zeros((Dc,), bool).at[dyn['circles']].set(True)
            mask3 = M_one.circles[:nC][..., None] & col_mask[None, :]
            parts.append(mask3.reshape(-1))
        else:
            parts.append(jnp.zeros((0,), bool))
        # joints (omitted)
        parts.append(jnp.zeros((nJ * Dj,), bool))
        # thrusters (omitted)
        parts.append(jnp.zeros((nT * Dt,), bool))
        return jnp.concatenate(parts, axis=0).astype(jnp.float32)

    masks_next = jax.vmap(_alive_dyn_mask_time)(
        State(
            polygons=M_next.polygons,
            circles=M_next.circles,
            joints=M_next.joints,
            thrusters=M_next.thrusters,
        )
    )  # (T-1, D)

    # If you want to exclude any block, zero its segment here (not needed: we only filled shapes).
    if feature_mask is not None:
        masks_next = masks_next * jnp.asarray(feature_mask, dtype=jnp.float32)

    # ---- RMSE over masked dims
    err2 = (next_flat - engine_next_flat) ** 2
    num = jnp.sum(err2 * masks_next)
    den = jnp.maximum(1.0, jnp.sum(masks_next))
    rmse_global = jnp.sqrt(num / den).astype(jnp.float32)

    err_per_var = err2 * masks_next
    err_per_var = err_per_var[:, dyn_indices]
    masks_next_per_var = masks_next[:, dyn_indices]
    rmse_per_var = jnp.sqrt(
        err_per_var.sum(axis=0) / jnp.maximum(1.0, jnp.sum(masks_next_per_var, axis=0))
    )
    return EulerDefectResults(
        rmse_global=rmse_global, rmse_per_var=rmse_per_var, labels_per_var=dyn_labels
    )


def _side_by_side_video(frames_left_f01, frames_right_f01, fps=10):
    """(T,H,W,C) float32 in [0,1] -> wandb.Video (T,C,H,W) uint8 side-by-side."""
    L = jnp.clip(frames_left_f01 * 255.0, 0, 255).astype(jnp.uint8)
    R = jnp.clip(frames_right_f01 * 255.0, 0, 255).astype(jnp.uint8)
    side = jnp.concatenate([L, R], axis=2)  # width concat
    chw = jnp.transpose(side, (0, 3, 1, 2))  # (T,C,H,W)
    return wandb.Video(np.asarray(chw), format='mp4', fps=fps)


def _euclid_logits(out, model):
    """Return Euclidean predictions from model output.

    If the model was built with skip_extract=True (MV-only), compute Euclidean
    predictions/logits on the fly for viz/eval by applying config.extract to mv_logits.
    """
    if 'logits' in out:
        return out['logits']
    if 'mv_logits' in out:
        return model.config.extract(out['mv_logits'], model.basis)
    raise KeyError("Model produced neither 'logits' nor 'mv_logits'.")


def _is_transformer_backbone(model) -> bool:
    return isinstance(model, (CliffordTransformerModel, TransformerModel))


def _ensure_sequence_batch(model, inputs: jnp.ndarray):
    arr = jnp.asarray(inputs)
    transformer_like = _is_transformer_backbone(model)
    squeezed = False
    if transformer_like and arr.ndim == 2:
        arr = arr[:, None, :]
        squeezed = True
    return arr, squeezed, transformer_like


def _model_logits_seq(model, inputs: jnp.ndarray, active_flat: jnp.ndarray | None):
    """
    Forward with a full context window.
      inputs: (B, L, D)
      active_flat: (B, L*tokens_per_step) or None
    Returns:
      logits: (B, L, D)
    """
    arr = jnp.asarray(inputs)
    if _is_transformer_backbone(model):
        kwargs = {'input': arr}
        if active_flat is not None:
            kwargs['active'] = active_flat
        out = model(kwargs)
        logits = _euclid_logits(out, model)
        return logits.reshape(arr.shape[0], arr.shape[1], -1)
    else:
        # Non-transformer backbones: fall back to "last step" behavior.
        out = model({'input': arr[:, -1, :]})
        logits = _euclid_logits(out, model)
        return logits[:, None, :]


@dataclass
class DatasetVideos:
    train_video: wandb.Video
    val_video: wandb.Video


def ds_to_video(ds):
    """
    Generate wandb.Video for all training frames and all validation frames.

    Args:
        ds (DataKinetixEntities): Kinetix dataset

    Returns:
        DatasetVideos
    """
    LOG.info('[ds_to_video] Generating dataset videos...')
    all_frames = []
    for episode in tqdm.tqdm(range(ds.cfg.n_episodes)):
        state, mask = ds.get_episode(episode)
        frames = ds.state_to_pixels(state, mask)
        frames = jnp.clip(frames * 255.0, 0, 255).astype(jnp.uint8)
        chw = jnp.transpose(frames, (0, 3, 1, 2))  # (T,C,H,W)
        all_frames.append(chw)

    # rotate 90 degrees so floor is on the bottom
    all_frames = jnp.rot90(jnp.array(all_frames), k=1, axes=(-2, -1))

    # Use filter masks to obtain valid t, t+1 frames and train/val splits
    # see constructor of DataKinetixEntities.

    valid_frames = all_frames[ds.episode_idxs, ds.time_idxs]
    train_frames = valid_frames[ds.train_mask]
    val_frames = valid_frames[ds.val_mask]

    def to_video(frames):
        video = wandb.Video(np.asarray(frames), format='mp4', fps=30)
        video.encode(30)
        return video, video._path

    train_video, train_video_path = to_video(train_frames)
    val_video, val_video_path = to_video(val_frames)
    LOG.info(f'Train dataset video: {train_video_path}')
    LOG.info(f'Validation dataset video: {val_video_path}')
    return DatasetVideos(train_video=train_video, val_video=val_video)


def log_pixel_rollout_video(ds, model, cfg: Config, T_video: int = 60):
    """
    Closed-loop rollout from t=0 for T steps using a moving window of length L; compare predicted (left/right) to ground-truth.
    Only dynamic columns are replaced for entities that are alive.
    """
    T_total = int(ds.S_full.polygons.shape[0])
    L = int(max(1, (cfg.val_sequence_len or cfg.sequence_len)))
    T = int(min(T_video, max(1, T_total - L)))  # need GT up to t=L+T

    X_all = _flatten_entities_state(ds.S_full, ds.shape_info)
    Xn_all = ds.normalize(X_all)
    Mn_all = _flatten_mask_state(ds.M_full, ds.shape_info)  # (T_total, D)

    # Initial history window and constant active mask
    x_hist = Xn_all[:L][None, :, :]  # (1, L, D)
    m_hist = Mn_all[:L][None, :, :]  # (1, L, D)
    active = ds.mask_to_entity_tokens(m_hist).reshape(1, -1)

    def step(xh, _):
        logits = _model_logits_seq(model, xh, active)  # (1, L, D)
        d_last = logits[:, -1, :]
        x_last = xh[:, -1, :]
        x_next = (x_last + d_last) if ds.cfg.delta else d_last
        xh_next = jnp.concatenate([xh[:, 1:, :], x_next[:, None, :]], axis=1)
        return xh_next, x_next[0]

    _, preds_n = jax.lax.scan(step, x_hist, jnp.arange(T))
    preds = ds.denormalize(preds_n)

    S_gt = State(
        polygons=ds.S_full.polygons[L : L + T],
        circles=ds.S_full.circles[L : L + T],
        joints=ds.S_full.joints[L : L + T],
        thrusters=ds.S_full.thrusters[L : L + T],
    )
    M_gt = State(
        polygons=ds.M_full.polygons[L : L + T],
        circles=ds.M_full.circles[L : L + T],
        joints=ds.M_full.joints[L : L + T],
        thrusters=ds.M_full.thrusters[L : L + T],
    )

    # Overwrite only dynamic columns of alive objects
    alive_window = State(
        polygons=M_gt.polygons,
        circles=M_gt.circles,
        joints=M_gt.joints,
        thrusters=M_gt.thrusters,
    )
    S_pred = _replace_entities_dynamic(
        S_base=S_gt,
        X_flat=preds,
        shape_info=ds.shape_info,
        env_params=ds.env_params,
        static_env_params=ds.static_env_params,
        alive=alive_window,
    )

    frames_gt = ds.state_to_pixels(S_gt, M_gt)
    frames_pred = ds.state_to_pixels(S_pred, M_gt)
    vid = _side_by_side_video(frames_gt, frames_pred, fps=10)
    wandb.log({'pixel_rollout/video': vid, 'pixel_rollout/len': T}, commit=False)


def log_batched_rollout_plots(
    ds,
    model,
    config: Config,
    *,
    frames_b: jnp.ndarray,  # (n_seq, T, D) predicted (normalized)
    targets_b: jnp.ndarray,  # (n_seq, T, D) GT next frames (normalized)
    masks_b: jnp.ndarray,  # (n_seq, T, D)
    max_plots: int = 3,
    use_dynamic_columns: bool = True,
    wandb_prefix: str = 'rollout_val',
):
    """
    Create and log up to `max_plots` rollout plots from a batched rollout.
    - If use_dynamic_columns, selects dynamic columns with semantic labels.
    - Otherwise, plots the full D dimensions.
    """

    n_seq, T, D = frames_b.shape

    # Select dynamic columns + labels once (apply same selection to all sequences)
    labels = None
    idxs = None
    if use_dynamic_columns:
        idxs, labels = _select_alive_dynamic_indices_and_labels(ds, t0=1)
        if idxs.size == 0:
            idxs = None  # fall back to full D

    # Plot up to `max_plots` sequences
    n_plot = int(min(max_plots, n_seq))
    for s in range(n_plot):
        frames = frames_b[s]  # (T, D)
        targets = targets_b[s]  # (T, D)
        mask = masks_b[s]  # (T, D)

        if idxs is not None:
            frames = frames[:, idxs]
            targets = targets[:, idxs]
            # For clarity in plots, use an all-ones mask over selected columns
            mask = jnp.ones_like(targets, dtype=jnp.float32)

        # Build plot
        fig, _ = plot_rollout(frames, targets, mask, labels=labels)
        wandb.log({f'{wandb_prefix}/plot_seq_{s}': wandb.Image(fig)}, commit=False)
        plt.close(fig)


def log_pixel_rollout_videos(
    ds,
    model,
    cfg: Config,
    *,
    T_video: int = 60,
    num_rollouts: int = 1,
    mode: Literal['episodes', 'subsequences'] = 'episodes',
    stride: int = 16,
):
    """
    Multi-video variant. Logs up to `num_rollouts` videos, one per selected
    (episode, t0) window. Falls back to the single-video helper if episodes
    aren't available on the dataset.
    """

    if not hasattr(ds, 'get_episode'):
        return log_pixel_rollout_video(ds, model, cfg, T_video=T_video)

    N = (
        int(ds.episode_count())
        if hasattr(ds, 'episode_count')
        else int(getattr(ds.cfg, 'n_episodes', 1))
    )
    if num_rollouts <= 0:
        return

    windows: list[tuple[int, int, int]] = []
    for i in range(num_rollouts):
        e = i % max(1, N)
        S_e, _ = ds.get_episode(e)
        T_total = int(S_e.polygons.shape[0])
        L = int(max(1, (cfg.val_sequence_len or cfg.sequence_len)))
        if T_total <= L:
            continue
        if mode == 'subsequences':
            t0 = min(max(0, i * max(1, stride)), max(0, T_total - L - 1))
        else:
            t0 = 0
        T = int(min(T_video, max(1, T_total - L - t0)))
        windows.append((e, t0, T))

    if not windows:
        return

    for j, (e, t0, T) in enumerate(windows):
        S_e, M_e = ds.get_episode(e)

        X_all = _flatten_entities_state(S_e, ds.shape_info)
        Xn_all = ds.normalize(X_all)
        M_all = _flatten_mask_state(M_e, ds.shape_info)
        # Initial history window (1, L, D) and constant active mask
        x_hist = Xn_all[t0 : t0 + L][None, :, :]
        m_hist = M_all[t0 : t0 + L][None, :, :]
        active = ds.mask_to_entity_tokens(m_hist).reshape(1, -1)

        def step(xh, _):
            logits = _model_logits_seq(model, xh, active)
            d_last = logits[:, -1, :]
            x_last = xh[:, -1, :]
            x_next = (x_last + d_last) if ds.cfg.delta else d_last
            xh_next = jnp.concatenate([xh[:, 1:, :], x_next[:, None, :]], axis=1)
            return xh_next, x_next[0]

        _, preds_n = jax.lax.scan(step, x_hist, jnp.arange(T))
        preds = ds.denormalize(preds_n)

        S_gt = State(
            polygons=S_e.polygons[t0 + L : t0 + L + T],
            circles=S_e.circles[t0 + L : t0 + L + T],
            joints=S_e.joints[t0 + L : t0 + L + T],
            thrusters=S_e.thrusters[t0 + L : t0 + L + T],
        )
        M_gt = State(
            polygons=M_e.polygons[t0 + L : t0 + L + T],
            circles=M_e.circles[t0 + L : t0 + L + T],
            joints=M_e.joints[t0 + L : t0 + L + T],
            thrusters=M_e.thrusters[t0 + L : t0 + L + T],
        )
        alive_window = State(
            polygons=M_gt.polygons,
            circles=M_gt.circles,
            joints=M_gt.joints,
            thrusters=M_gt.thrusters,
        )
        S_pred = _replace_entities_dynamic(
            S_base=S_gt,
            X_flat=preds,
            shape_info=ds.shape_info,
            env_params=ds.env_params,
            static_env_params=ds.static_env_params,
            alive=alive_window,
        )

        frames_gt = ds.state_to_pixels(S_gt, M_gt)
        frames_pred = ds.state_to_pixels(S_pred, M_gt)
        vid = _side_by_side_video(frames_gt, frames_pred, fps=10)
        wandb.log(
            {
                f'pixel_rollout/video_seq_{j}__ep{e}_t{t0}': vid,
                f'pixel_rollout/len_seq_{j}__ep{e}_t{t0}': T,
                'pixel_rollout/mode': mode,
            },
            commit=False,
        )


# ------------------------- Training loop -------------------------


def train(model, config: Config, ds: DataKinetixEntities, uid=None, group=None):
    jax.config.update('jax_compilation_cache_dir', f'/shared/jax_cache/user_{os.getuid()}')
    jax.config.update('jax_persistent_cache_min_entry_size_bytes', -1)
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 0)
    jax.config.update(
        'jax_persistent_cache_enable_xla_caches', 'xla_gpu_per_fusion_autotune_cache_dir'
    )
    train_seq_len = max(1, int(config.sequence_len))
    val_seq_len = (
        max(1, int(config.val_sequence_len))
        if config.val_sequence_len is not None
        else train_seq_len
    )
    dl = ds.get_dataloader(
        sequence_len=train_seq_len,
        batch_size=config.data.batch_size,
        shuffle=config.data.shuffle,
        validation=False,
    )

    LOG.info(f'{config}')
    run = wandb.init(
        reinit=True,
        project=config.project,
        id=uid if uid else wandb.util.generate_id(),
        group=config.group,
        config=config,
        resume='allow',
    )
    run.config['slurm'] = {key: value for key, value in os.environ.items() if 'SLURM' in key}

    Xtr, _, _ = ds.train_ds.arrays
    array_tree, _ = eqx.partition(model, eqx.is_array)

    log_payload = {
        'data/n_train_pairs': int(Xtr.shape[0]),
        'data/n_val_pairs': int(ds.val_ds.arrays[0].shape[0]),
        'data/n_episodes': int(config.data.n_episodes),
        'data/max_timesteps': int(config.data.max_timesteps),
        'model/num_parameters': sum(
            x.size for x in jax.tree_util.tree_leaves(array_tree) if x is not None
        ),
    }

    # Optional (slow) dataset videos
    if config.log_dataset_videos:
        ds_videos = ds_to_video(ds)
        log_payload.update(
            {
                'data/training_frames': ds_videos.train_video,
                'data/val_frames': ds_videos.val_video,
            }
        )

    wandb.log(log_payload, commit=False)

    def _build_call_kwargs(inputs, mask, seq_len):
        inputs_arr, _, transformer_like = _ensure_sequence_batch(model, inputs)
        call_kwargs = {'input': inputs_arr}
        if mask is not None:
            active_tokens = ds.mask_to_entity_tokens(mask)
            call_kwargs['active'] = active_tokens.reshape(inputs_arr.shape[0], -1)
        return call_kwargs

    # optimizer
    optim = optax.adamw(learning_rate=config.learning_rate, weight_decay=config.weight_decay)
    opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))

    masked_loss = _masked_l2 if config.loss == 'l2' else _masked_l1

    # Prepare loss settings
    use_mv_loss = config.loss_space == 'mv'

    if not use_mv_loss:
        # Build a static loss mask that focuses on dynamic entity columns.
        loss_dyn_mask_vec = _build_flat_dynamic_mask(
            ds.shape_info, ds.env_params, ds.static_env_params
        )
        wandb.log(
            {
                'loss/num_dims_total': int(loss_dyn_mask_vec.shape[0]),
                'loss/num_dims_used': float(jnp.sum(loss_dyn_mask_vec)),
            },
            commit=False,
        )
    else:
        # For MV loss we don't use a raw-D mask by default.
        loss_dyn_mask_vec = None
        # Resolve MV blade weights once (defaults to ones)
        mv_blade_weights = (
            jnp.ones((8,), jnp.float32)
            if config.mv_blade_weights is None
            else jnp.asarray(config.mv_blade_weights, jnp.float32)
        )

        # Prepare the embedding function used for loss
        if hasattr(model, 'basis') and hasattr(model, 'config') and hasattr(model.config, 'embed'):

            def _embed_for_loss(arr):
                # arr: (B, D) -> (B, M, 8)
                return model.config.embed(arr, model.basis)
        else:
            raise ValueError(
                'MV loss requires a Clifford-based model carrying config.embed and basis.'
            )

    def _raw_inputs_and_preds(current_model, inputs_norm, mask, seq_len):
        call_kwargs = _build_call_kwargs(inputs_norm, mask, seq_len)
        out = current_model(call_kwargs)
        logits = _euclid_logits(out, current_model)
        inputs_raw = ds.denormalize(inputs_norm)
        if ds.cfg.delta:
            # transform delta back to raw coordinate space (cannot use ds.denormalize() since that applies only to full state/coordinates, not the deltas)
            delta_raw = logits * ds.norm_scale if ds.norm_scale is not None else logits
            pred_raw = inputs_raw + delta_raw
        else:
            pred_raw = ds.denormalize(logits)
        return inputs_raw, pred_raw

    def _loss_fn(m, x, y, msk):
        out = m(_build_call_kwargs(x, msk, train_seq_len))
        if not use_mv_loss:
            preds = out['logits']  # (B, T, D) or (B, D)
            dyn = loss_dyn_mask_vec.reshape((1,) * (preds.ndim - 1) + (loss_dyn_mask_vec.shape[0],))
            loss_mask = msk * dyn
            preds_f = preds.reshape(-1, preds.shape[-1])
            y_f = y.reshape(-1, y.shape[-1])
            mask_f = loss_mask.reshape(-1, loss_mask.shape[-1])
            return masked_loss(preds_f, y_f, mask_f)
        else:
            # Directly consume MV logits from the network
            if 'mv_logits' not in out:
                raise ValueError("MV loss requested but model did not return 'mv_logits'.")
            pred_mv_flat, mv_tokens, mv_width = _flatten_mv_array(out['mv_logits'])
            # Target side (no gradients through this path w.r.t. model params)
            if config.mv_compare == 'compose' and ds.cfg.delta:
                targ_mv_raw = _embed_for_loss((x + y).reshape(-1, y.shape[-1]))
            else:
                targ_mv_raw = _embed_for_loss(y.reshape(-1, y.shape[-1]))
            targ_mv_flat, targ_tokens, targ_width = _flatten_mv_array(targ_mv_raw)
            if (targ_tokens != mv_tokens) or (targ_width != mv_width):
                raise ValueError(
                    'Target MV layout does not match predictions: '
                    f'pred tokens={mv_tokens}, target tokens={targ_tokens}; '
                    f'pred width={mv_width}, target width={targ_width}'
                )
            return _mv_loss(
                pred_mv_flat,
                targ_mv_flat,
                metric=config.mv_metric,
                blade_weights=mv_blade_weights,
            )

    @eqx.filter_jit
    def step(m, opt_state, x, y, msk):
        loss, grads = eqx.filter_value_and_grad(_loss_fn)(m, x, y, msk)
        updates, opt_state = optim.update(grads, opt_state, m)
        m = eqx.apply_updates(m, updates)
        return m, opt_state, loss

    samples = 0
    for epoch in range(config.epochs):
        LOG.debug('Started epoch')
        losses = []
        for x, y, msk in dl:
            model, opt_state, loss = step(model, opt_state, x, y, msk)
            samples += int(x.shape[0])
            losses.append(float(loss))

        wandb.log({'loss': np.array(losses).mean(), 'samples': samples}, commit=False)

        if epoch % config.log_every == 0:
            # val pass
            vdl = ds.get_dataloader(
                sequence_len=val_seq_len,
                batch_size=config.data.batch_size,
                shuffle=False,
                validation=True,
            )
            vloss, n = 0.0, 0
            for vx, vy, vmsk in vdl:
                out = model(_build_call_kwargs(vx, vmsk, val_seq_len))
                if not use_mv_loss:
                    preds = out['logits']
                    dyn = loss_dyn_mask_vec.reshape(
                        (1,) * (preds.ndim - 1) + (loss_dyn_mask_vec.shape[0],)
                    )
                    loss_mask = vmsk * dyn
                    preds_f = preds.reshape(-1, preds.shape[-1])
                    vy_f = vy.reshape(-1, vy.shape[-1])
                    mask_f = loss_mask.reshape(-1, loss_mask.shape[-1])
                    vloss += float(masked_loss(preds_f, vy_f, mask_f))
                else:
                    if 'mv_logits' not in out:
                        raise ValueError("MV loss requested but model did not return 'mv_logits'.")
                    pred_mv_flat, mv_tokens, mv_width = _flatten_mv_array(out['mv_logits'])
                    if config.mv_compare == 'compose' and ds.cfg.delta:
                        targ_mv_raw = _embed_for_loss((vx + vy).reshape(-1, vy.shape[-1]))
                    else:
                        targ_mv_raw = _embed_for_loss(vy.reshape(-1, vy.shape[-1]))
                    targ_mv_flat, targ_tokens, targ_width = _flatten_mv_array(targ_mv_raw)
                    if (targ_tokens != mv_tokens) or (targ_width != mv_width):
                        raise ValueError(
                            'Target MV layout does not match predictions: '
                            f'pred tokens={mv_tokens}, target tokens={targ_tokens}; '
                            f'pred width={mv_width}, target width={targ_width}'
                        )
                    vloss += float(
                        _mv_loss(
                            pred_mv_flat,
                            targ_mv_flat,
                            metric=config.mv_metric,
                            blade_weights=mv_blade_weights,
                        )
                    )
                n += 1
            vloss /= max(1, n)

            wandb.log(
                {
                    'val_loss': vloss,
                },
                commit=False,
            )

            # Vectorized validation rollouts (moving-window, full context)
            frames_b, targets_b, masks_b = rollout_many(
                ds, model, config, n_frames=config.eval_rollout_len, n_seq=4
            )

            # --- Strong Euler-defect (physics-consistency) ---
            # Rebuild the exact initial states x0 used by rollout_many (normalized).
            n_seq, T_pred, D = frames_b.shape
            L_eval = int(max(1, (config.val_sequence_len or config.sequence_len)))
            Xva, _, _ = ds.val_ds.arrays
            need = n_seq * (T_pred + L_eval)
            Xw = Xva[:need].reshape(n_seq, T_pred + L_eval, D)  # (n_seq, T+L_eval, D)
            x0_b = Xw[:, L_eval - 1, :]  # (n_seq, D),  last frame of the initial context

            # Build normalized sequences with x̂0 prepended to predicted frames:
            seqs_norm = jnp.concatenate([x0_b[:, None, :], frames_b], axis=1)  # (n_seq, T+1, D)

            # define the clamp list as the tuple (10, 20, 35, 50, None) and then intersected with config.eval_rollout_len
            clamp_list = tuple(
                c for c in (10, 20, 35, 50, None) if c is None or c <= config.eval_rollout_len
            )

            eval_mask_vec = _build_flat_dynamic_mask(
                ds.shape_info, ds.env_params, ds.static_env_params
            )
            event_feature_masks_val = ds.get_event_feature_masks(validation=True)
            event_rollout_masks: dict[str, jnp.ndarray] = {}
            for evt_name, evt_mask_flat in event_feature_masks_val.items():
                mask_needed = jnp.asarray(evt_mask_flat[:need]).reshape(n_seq, T_pred + L_eval, D)
                event_rollout_masks[evt_name] = mask_needed[:, L_eval:, :]

            euler_dict = batch_euler_defect_metrics(
                ds,
                jr.PRNGKey(config.seed ^ epoch),  # deterministic per epoch
                seqs_norm,
                clamp_list=clamp_list,
                prefix='euler_defect_val',
            )
            wandb.log(euler_dict, commit=False)

            for idx, (evt_name, evt_mask_rollout) in enumerate(event_rollout_masks.items()):
                mask_evt = evt_mask_rollout.astype(jnp.float32) * eval_mask_vec.reshape(1, 1, -1)
                if jnp.sum(mask_evt) <= 0:
                    continue
                euler_evt = batch_euler_defect_metrics(
                    ds,
                    jr.PRNGKey(config.seed ^ epoch ^ (idx + 1)),
                    seqs_norm,
                    clamp_list=clamp_list,
                    prefix=f'euler_defect_val/{evt_name}',
                    feature_masks=mask_evt,
                )
                wandb.log(euler_evt, commit=False)

            # Per-sequence & mean RMSE (normalized)
            rmse_dict = batch_rmse_metrics(
                frames_b,
                targets_b,
                masks_b,
                clamp_list=clamp_list,
                normalize=True,
                mask_vec=eval_mask_vec,
                prefix='rollout_rmse_val',
            )
            wandb.log(rmse_dict, commit=False)
            for evt_name, evt_mask_rollout in event_rollout_masks.items():
                combined_mask = masks_b * evt_mask_rollout.astype(jnp.float32)
                combined_mask = combined_mask * eval_mask_vec.reshape(1, 1, -1)
                if jnp.sum(combined_mask) <= 0:
                    continue
                rmse_evt = batch_rmse_metrics(
                    frames_b,
                    targets_b,
                    combined_mask,
                    clamp_list=clamp_list,
                    normalize=True,
                    mask_vec=None,
                    prefix=f'rollout_rmse_val/{evt_name}',
                )
                wandb.log(rmse_evt, commit=False)

            # Plot a few of the sequences (reuses dynamic-column labels)
            log_batched_rollout_plots(
                ds,
                model,
                config,
                frames_b=frames_b,
                targets_b=targets_b,
                masks_b=masks_b,
                max_plots=3,
                use_dynamic_columns=True,  # set False to plot full D
                wandb_prefix='rollout_val',
            )

            # --- pixel rollout video (predicted vs ground truth) ---
            if config.log_pixel_rollouts:
                log_pixel_rollout_videos(
                    ds,
                    model,
                    config,
                    T_video=config.eval_rollout_len,
                    num_rollouts=config.num_pixel_rollouts,
                    mode=config.pixel_rollout_mode,
                    stride=config.pixel_rollout_stride,
                )

        wandb.log(
            {
                'epoch': epoch,
            },
            commit=True,
        )
        LOG.debug('Finished epoch')


def train_from_config(config: Config):
    ds = DataKinetixEntities(config.data)
    spec = ds.data_spec()
    model = config.model.instantiate(spec, key=jr.PRNGKey(config.seed))
    train(model, config, ds=ds)

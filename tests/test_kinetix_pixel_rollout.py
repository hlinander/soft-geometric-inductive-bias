# tests/test_kinetix_pixel_rollout.py
import numpy as np
import jax.numpy as jnp

from experiments.kinetix_entities_dataset import (
    DataKinetixEntities,
    DataKinetixEntitiesConfig,
)
from experiments.train_and_eval_kinetix import (
    _flatten_entities_state,
    _replace_entities_dynamic,
)
from experiments.env_utils import State


def _env_cfg_list():
    # Deterministic level that compiles quickly
    return {'train_level_mode': 'list', 'train_levels_list': ['m/arm_left']}


def _tiny_entities_cfg():
    # Keep the test fast: one short episode, drop joints/thrusters to reduce size
    return DataKinetixEntitiesConfig(
        env_cfg=_env_cfg_list(),
        n_episodes=1,
        max_timesteps=16,
        rollout_unroll=4,
        batch_size=4,
        normalize='standardize',
        delta=True,
        seed=123,
        use_polygons=True,
        use_circles=True,
        use_joints=False,
        use_thrusters=False,
    )


def test_pixel_renderer_roundtrip_dynamic_equal():
    """
    If we take the ground‑truth window [1..T], flatten it to X_flat and
    call _replace_entities_dynamic(S_base=GT, X_flat=GT, alive=GT_mask),
    the rendered pixels must be (almost) identical.
    """
    ds = DataKinetixEntities(_tiny_entities_cfg())

    # Short clip to keep rendering cheap
    T = min(8, ds.S_full.polygons.shape[0] - 1)

    # Ground-truth window and masks [1..T]
    S_gt = State(
        polygons=ds.S_full.polygons[1 : 1 + T],
        circles=ds.S_full.circles[1 : 1 + T],
        joints=ds.S_full.joints[1 : 1 + T],
        thrusters=ds.S_full.thrusters[1 : 1 + T],
    )
    M_gt = State(
        polygons=ds.M_full.polygons[1 : 1 + T],
        circles=ds.M_full.circles[1 : 1 + T],
        joints=ds.M_full.joints[1 : 1 + T],
        thrusters=ds.M_full.thrusters[1 : 1 + T],
    )

    # Flatten GT window exactly as the entities encoder/dataset layout expects
    X_flat = _flatten_entities_state(S_gt, ds.shape_info)  # (T, D)

    # Replace only dynamic columns for alive objects (should be a no-op here)
    S_pred = _replace_entities_dynamic(
        S_base=S_gt,
        X_flat=X_flat,
        shape_info=ds.shape_info,
        env_params=ds.env_params,
        static_env_params=ds.static_env_params,
        alive=M_gt,
    )

    # Render both to pixels; must match up to small numeric noise
    frames_gt = ds.state_to_pixels(S_gt, M_gt)  # (T,H,W,C) float32 in [0,1]
    frames_pr = ds.state_to_pixels(S_pred, M_gt)

    assert frames_gt.shape == frames_pr.shape
    assert frames_gt.dtype == frames_pr.dtype == jnp.float32
    # Range sanity
    assert float(jnp.min(frames_gt)) >= 0.0 and float(jnp.max(frames_gt)) <= 1.0
    assert float(jnp.min(frames_pr)) >= 0.0 and float(jnp.max(frames_pr)) <= 1.0

    max_abs_err = float(jnp.max(jnp.abs(frames_gt - frames_pr)))
    assert max_abs_err < 1e-6, f'Pixel roundtrip error too large: {max_abs_err}'


def test_pixel_replace_respects_alive_mask():
    """
    If all objects are marked inactive in the 'alive' mask, then even large
    changes in X_flat must not affect the rendered pixels.
    """
    ds = DataKinetixEntities(_tiny_entities_cfg())
    T = min(8, ds.S_full.polygons.shape[0] - 1)

    S_gt = State(
        polygons=ds.S_full.polygons[1 : 1 + T],
        circles=ds.S_full.circles[1 : 1 + T],
        joints=ds.S_full.joints[1 : 1 + T],
        thrusters=ds.S_full.thrusters[1 : 1 + T],
    )
    M_gt = State(
        polygons=ds.M_full.polygons[1 : 1 + T],
        circles=ds.M_full.circles[1 : 1 + T],
        joints=ds.M_full.joints[1 : 1 + T],
        thrusters=ds.M_full.thrusters[1 : 1 + T],
    )

    # Flatten and then perturb the dynamic part heavily
    X_flat = _flatten_entities_state(S_gt, ds.shape_info)  # (T, D)
    X_bad = X_flat + 100.0  # absurdly large perturbation

    # Build an "all-dead" alive mask for the window
    zeros_bool = lambda arr: jnp.zeros_like(arr, dtype=bool)
    alive_none = State(
        polygons=zeros_bool(M_gt.polygons),
        circles=zeros_bool(M_gt.circles),
        joints=zeros_bool(M_gt.joints),
        thrusters=zeros_bool(M_gt.thrusters),
    )

    S_pred = _replace_entities_dynamic(
        S_base=S_gt,
        X_flat=X_bad,
        shape_info=ds.shape_info,
        env_params=ds.env_params,
        static_env_params=ds.static_env_params,
        alive=alive_none,  # nothing should be overwritten
    )

    frames_gt = ds.state_to_pixels(S_gt, M_gt)
    frames_pr = ds.state_to_pixels(S_pred, M_gt)

    max_abs_err = float(jnp.max(jnp.abs(frames_gt - frames_pr)))
    # With all-dead mask, rendering must be unchanged despite huge X_bad
    assert max_abs_err < 1e-6, f'Alive-mask gating failed; frames diff={max_abs_err}'

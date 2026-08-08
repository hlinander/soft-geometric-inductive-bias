# tests/test_euler_defect.py
from pathlib import Path
from types import SimpleNamespace

import pytest

import jax
from jax import numpy as jnp, random as jr, lax

from experiments.env_utils import (
    build_env_for_dataset,
    extract_state_and_masks_from_obs,  # public helper
    State,
)
from experiments.train_and_eval_kinetix import (
    compute_euler_defect,
    _flatten_entities_state,  # reusing the internal helper for convenience in tests
)


@pytest.mark.parametrize(
    'level_relpath',
    [
        'src/experiments/envs/4balls.json',
        'src/experiments/envs/4rectangles.json',
    ],
)
def test_euler_defect_matches_engine_one_step(level_relpath):
    # ---------------------------
    # Build env from a JSON level
    # ---------------------------
    level_path = Path(level_relpath).resolve().as_posix()
    env, env_params, static_env_params, n_actions, _level_for_pixels, _reset_fn = (
        build_env_for_dataset(
            env_cfg=None, level_path=level_path, reset_func=None, max_timesteps_override=32
        )
    )

    # ---------------------------
    # Generate a short GT rollout
    # ---------------------------
    key = jr.PRNGKey(0)
    key, k_reset, k_act, k_step = jr.split(key, 4)
    T_steps = 8  # produces T_steps next states; with s0 we will have T_steps+1 states

    obs0, state0 = env.reset(k_reset, env_params)
    S0_dict, M0_dict = extract_state_and_masks_from_obs(obs0)

    actions = jr.randint(k_act, (T_steps,), 0, n_actions, dtype=jnp.int32)
    step_keys = jr.split(k_step, T_steps)

    def step_once(carry, inputs):
        st = carry
        k_t, a_t = inputs
        obs, st1, r, done, info = env.step(k_t, st, a_t, env_params)
        Sd, Md = extract_state_and_masks_from_obs(obs)
        return st1, (Sd, Md)

    _, (S_seq_dict, M_seq_dict) = lax.scan(step_once, state0, (step_keys, actions), length=T_steps)

    # ---------------------------
    # Pack into State tuples with time axis first, and prepend s0
    # ---------------------------
    def dict_to_state(Sd):
        return State(
            polygons=jnp.asarray(Sd['polygons'], jnp.float32),
            circles=jnp.asarray(Sd['circles'], jnp.float32),
            joints=jnp.asarray(Sd['joints'], jnp.float32),
            thrusters=jnp.asarray(Sd['thrusters'], jnp.float32),
        )

    def dict_to_mask(Md):
        return State(
            polygons=jnp.asarray(Md['polygon_mask'], bool),
            circles=jnp.asarray(Md['circle_mask'], bool),
            joints=jnp.asarray(Md['joint_mask'], bool),
            thrusters=jnp.asarray(Md['thruster_mask'], bool),
        )

    S_seq = dict_to_state(S_seq_dict)  # (T, n, d) per head
    M_seq = dict_to_mask(M_seq_dict)

    S0 = State(
        polygons=jnp.asarray(S0_dict['polygons'], jnp.float32)[None, ...],
        circles=jnp.asarray(S0_dict['circles'], jnp.float32)[None, ...],
        joints=jnp.asarray(S0_dict['joints'], jnp.float32)[None, ...],
        thrusters=jnp.asarray(S0_dict['thrusters'], jnp.float32)[None, ...],
    )
    M0 = State(
        polygons=jnp.asarray(M0_dict['polygon_mask'], bool)[None, ...],
        circles=jnp.asarray(M0_dict['circle_mask'], bool)[None, ...],
        joints=jnp.asarray(M0_dict['joint_mask'], bool)[None, ...],
        thrusters=jnp.asarray(M0_dict['thruster_mask'], bool)[None, ...],
    )

    S_window = State(
        polygons=jnp.concatenate([S0.polygons, S_seq.polygons], axis=0),
        circles=jnp.concatenate([S0.circles, S_seq.circles], axis=0),
        joints=jnp.concatenate([S0.joints, S_seq.joints], axis=0),
        thrusters=jnp.concatenate([S0.thrusters, S_seq.thrusters], axis=0),
    )
    M_window = State(
        polygons=jnp.concatenate([M0.polygons, M_seq.polygons], axis=0),
        circles=jnp.concatenate([M0.circles, M_seq.circles], axis=0),
        joints=jnp.concatenate([M0.joints, M_seq.joints], axis=0),
        thrusters=jnp.concatenate([M0.thrusters, M_seq.thrusters], axis=0),
    )

    # ---------------------------
    # Flatten to (T+1, D) using the same layout helpers as the training code
    # ---------------------------
    shape_info = {
        'nP': int(S_window.polygons.shape[1]),
        'Dp': int(S_window.polygons.shape[2]) if S_window.polygons.shape[1] else 0,
        'nC': int(S_window.circles.shape[1]),
        'Dc': int(S_window.circles.shape[2]) if S_window.circles.shape[1] else 0,
        'nJ': int(S_window.joints.shape[1]),
        'Dj': int(S_window.joints.shape[2]) if S_window.joints.shape[1] else 0,
        'nT': int(S_window.thrusters.shape[1]),
        'Dt': int(S_window.thrusters.shape[2]) if S_window.thrusters.shape[1] else 0,
    }

    rollout_flat = _flatten_entities_state(S_window, shape_info)  # (T+1, D)

    # Minimal ds-like carrier for the metric
    ds_lite = SimpleNamespace(
        env=env,
        env_params=env_params,
        static_env_params=static_env_params,
        shape_info=shape_info,
        S_full=S_window,  # not used because we pass overrides
        M_full=M_window,  # not used because we pass overrides
    )
    ds_lite.expand_states_with_static_polygons = lambda states, masks: (states, masks)

    # ---------------------------
    # 1) Expect ~0 defect for GT rollout + same (keys, actions)
    # ---------------------------
    defect = compute_euler_defect(
        jr.PRNGKey(123),
        rollout_flat,
        ds_lite,
        normalized=False,
        actions_per_t=actions,
        step_keys_per_t=step_keys,
        S_base_override=S_window,
        M_base_override=M_window,
    )
    assert float(defect.rmse_global) < 1e-6, (
        f'Expected ~0 Euler defect, got {float(defect.rmse_global)}'
    )

    # ---------------------------
    # 2) Perturb a dynamic coordinate -> defect should increase
    #    Choose vx of the first available shape (polygon if present else circle).
    # ---------------------------
    if shape_info['nP'] > 0:
        # polygon block: [x, y, vx, vy, ...]
        idx_vx = 2
    else:
        # offset by polygon block (possibly zero), then circle:vx at +2
        idx_vx = shape_info['nP'] * shape_info['Dp'] + 2

    rollout_pert = rollout_flat.at[2, idx_vx].add(1e-2)

    defect_pert = compute_euler_defect(
        jr.PRNGKey(456),
        rollout_pert,
        ds_lite,
        normalized=False,
        actions_per_t=actions,
        step_keys_per_t=step_keys,
        S_base_override=S_window,
        M_base_override=M_window,
    )
    assert float(defect_pert.rmse_global) > 1e-9, (
        'Perturbation should produce a positive Euler defect'
    )

from __future__ import annotations
from typing import NamedTuple
from pathlib import Path

import imageio
import jax
import numpy as np
from jax import numpy as jnp, random as jr
from jaxtyping import Array, Float
from jax import tree_util as jtu

from jax2d.engine import get_pairwise_interaction_indices
from kinetix.environment import make_kinetix_env, make_reset_fn_from_config
from kinetix.environment.utils import ActionType, ObservationType
from kinetix.util import generate_params_from_config, load_from_json_file
from kinetix.render import make_render_pixels


def _normalize_level_path_maybe(local_or_kinetix: str) -> str:
    """
    If the argument points to a real file (absolute, or relative to CWD),
    return an absolute POSIX path. Otherwise return the string unchanged
    so Kinetix's loader can resolve shorthands like 'm/arm_left'.
    """
    p = Path(local_or_kinetix).expanduser()
    if p.is_absolute() and p.exists():
        return p.resolve().as_posix()
    # try relative to current working directory
    p2 = (Path.cwd() / p).resolve()
    if p2.exists():
        return p2.as_posix()
    # not a local file -> let kinetix resolve it (e.g., 'm/arm_left')
    return local_or_kinetix


# --------------------------- state & masks --------------------------- #
class State(NamedTuple):
    """State representation for multi-entity environments."""

    polygons: Float[Array, 'T P Dp']
    circles: Float[Array, 'T C Dc']
    joints: Float[Array, 'T J2 Dj']
    thrusters: Float[Array, 'T Tt Dt']


class ObjectEventMask(NamedTuple):
    """Per-entity interaction indicators."""

    object_object: jnp.ndarray
    object_wall: jnp.ndarray
    free_motion: jnp.ndarray


class EventFlags(NamedTuple):
    """Boolean interaction modes recorded for each timestep."""

    object_object: jnp.ndarray
    object_wall: jnp.ndarray
    free_motion: jnp.ndarray
    polygons: ObjectEventMask
    circles: ObjectEventMask


# ------------------------- rendering helper ------------------------- #


def write_video(frames: np.ndarray, path: Path, fps: int) -> None:
    """Write float32 frames in [0, 1] to an MP4 file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frames_uint8 = np.clip(frames * 255.0, 0, 255).astype(np.uint8)
    h, w = frames_uint8.shape[1:3]
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        frames_uint8 = np.pad(
            frames_uint8,
            ((0, 0), (0, pad_h), (0, pad_w), (0, 0)),
            mode='edge',
        )
    with imageio.get_writer(path, fps=fps, codec='libx264', macro_block_size=None) as writer:
        for frame in frames_uint8:
            writer.append_data(np.ascontiguousarray(frame))


def make_state_to_pixels(level, env_params, static_env_params, *, key: Array):
    """Create function to render states as pixel observations.

    Returns a function (states, masks) -> (T, H, W, C) float32 in [0,1]
    """
    # Create pixel environment for rendering
    env_pixels = make_kinetix_env(
        action_type=ActionType.DISCRETE,
        observation_type=ObservationType.PIXELS,
        reset_fn=lambda rng: level,
        env_params=env_params,
        static_env_params=static_env_params,
    )

    # Get template environment state for structure
    key, k0 = jax.random.split(key)
    _, template_env_state = env_pixels.reset(k0, env_params)
    render_pixels_fn = make_render_pixels(env_params, static_env_params)

    def state_to_pixels(states: State, masks: State) -> Array:
        """Convert symbolic states to pixel observations."""
        T = states[0].shape[0]
        poly, circ, joint, thr = states
        m_poly, m_circ, m_joint, m_thr = masks

        def render_frame(t):
            """Render a single frame at timestep t."""
            st = template_env_state

            # Extract polygon state
            poly_pos = poly[t, :, :2]
            poly_vel = poly[t, :, 2:4]
            poly_inv_mass = poly[t, :, 4]
            poly_inv_inertia = poly[t, :, 5]
            # Decode angular velocity (it's encoded with tanh)
            poly_angv = jnp.arctanh(jnp.clip(poly[t, :, 7], -0.999, 0.999)) * 10.0
            poly_sin = poly[t, :, 12]
            poly_cos = poly[t, :, 13]
            poly_rot = jnp.arctan2(poly_sin, poly_cos)

            # Extract circle state
            circ_pos = circ[t, :, :2]
            circ_vel = circ[t, :, 2:4]
            circ_inv_mass = circ[t, :, 4]
            circ_inv_inertia = circ[t, :, 5]
            circ_angv = jnp.arctanh(jnp.clip(circ[t, :, 7], -0.999, 0.999)) * 10.0
            circ_sin = circ[t, :, 12]
            circ_cos = circ[t, :, 13]
            circ_rot = jnp.arctan2(circ_sin, circ_cos)
            circ_rad = circ[t, :, 16]

            # Extract thruster state
            thr_active = thr[t, :, 0] > 0.5
            thr_rel_pos = thr[t, :, 1:3]
            thr_sin = thr[t, :, -3]
            thr_cos = thr[t, :, -2]
            thr_rot = jnp.arctan2(thr_sin, thr_cos)

            # Calculate thruster global positions
            thr_obj_idx = template_env_state.thruster.object_index
            all_positions = jnp.concatenate([poly_pos, circ_pos], axis=0)
            all_rotations = jnp.concatenate([poly_rot, circ_rot], axis=0)

            parent_pos = all_positions[thr_obj_idx]
            parent_rot = all_rotations[thr_obj_idx]

            # Transform relative to global coordinates
            cos_r = jnp.cos(parent_rot)
            sin_r = jnp.sin(parent_rot)

            thr_global_pos = parent_pos + jnp.stack(
                [
                    cos_r * thr_rel_pos[:, 0] - sin_r * thr_rel_pos[:, 1],
                    sin_r * thr_rel_pos[:, 0] + cos_r * thr_rel_pos[:, 1],
                ],
                axis=1,
            )

            # Update environment state with decoded values
            st = st.replace(
                polygon=st.polygon.replace(
                    position=poly_pos[: static_env_params.num_polygons],
                    velocity=poly_vel[: static_env_params.num_polygons],
                    rotation=poly_rot[: static_env_params.num_polygons],
                    angular_velocity=poly_angv[: static_env_params.num_polygons],
                    inverse_mass=poly_inv_mass[: static_env_params.num_polygons],
                    inverse_inertia=poly_inv_inertia[: static_env_params.num_polygons],
                    active=m_poly[t, : static_env_params.num_polygons],
                ),
                circle=st.circle.replace(
                    position=circ_pos[: static_env_params.num_circles],
                    velocity=circ_vel[: static_env_params.num_circles],
                    rotation=circ_rot[: static_env_params.num_circles],
                    angular_velocity=circ_angv[: static_env_params.num_circles],
                    inverse_mass=circ_inv_mass[: static_env_params.num_circles],
                    inverse_inertia=circ_inv_inertia[: static_env_params.num_circles],
                    radius=circ_rad[: static_env_params.num_circles],
                    active=m_circ[t, : static_env_params.num_circles],
                ),
                thruster=st.thruster.replace(
                    global_position=thr_global_pos[: static_env_params.num_thrusters],
                    rotation=thr_rot[: static_env_params.num_thrusters],
                    relative_position=thr_rel_pos[: static_env_params.num_thrusters],
                    active=thr_active[: static_env_params.num_thrusters],
                ),
                joint=st.joint.replace(
                    active=(
                        m_joint[t, : static_env_params.num_joints]
                        if m_joint.shape[1] > 0
                        else st.joint.active
                    )
                ),
            )

            # Render to pixels and normalize to [0, 1]
            img = render_pixels_fn(st) / 255.0
            return img

        # Render all frames
        frames = jax.vmap(render_frame)(jnp.arange(T))
        return frames  # (T, H, W, C) float32 in [0,1]

    return state_to_pixels


def _extract_states(obs):
    return dict(
        polygons=jnp.asarray(obs.polygons, jnp.float32),
        circles=jnp.asarray(obs.circles, jnp.float32),
        joints=jnp.asarray(obs.joints, jnp.float32),
        thrusters=jnp.asarray(obs.thrusters, jnp.float32),
    )


def _extract_masks(obs):
    return dict(
        polygon_mask=jnp.asarray(obs.polygon_mask, bool),
        circle_mask=jnp.asarray(obs.circle_mask, bool),
        joint_mask=jnp.asarray(obs.joint_mask, bool),
        thruster_mask=jnp.asarray(obs.thruster_mask, bool),
    )


def extract_state_and_masks_from_obs(obs):
    # States (float32)
    S = _extract_states(obs)
    # Masks (bool)
    M = _extract_masks(obs)
    return S, M


def compute_event_flags(state, entity_pairs):
    poly_poly_pairs = entity_pairs['poly_poly_pairs']
    circle_poly_pairs = entity_pairs['circle_poly_pairs']
    circle_circle_pairs = entity_pairs['circle_circle_pairs']
    tol = 1e-8
    poly_active = jnp.asarray(state.polygon.active, dtype=bool)
    poly_dyn = jnp.logical_and(poly_active, jnp.asarray(state.polygon.inverse_mass) > tol)
    poly_static = jnp.logical_and(poly_active, jnp.logical_not(poly_dyn))

    circle_active = jnp.asarray(state.circle.active, dtype=bool)
    circle_dyn = jnp.logical_and(circle_active, jnp.asarray(state.circle.inverse_mass) > tol)
    circle_static = jnp.logical_and(circle_active, jnp.logical_not(circle_dyn))

    poly_obj_obj_acc = jnp.zeros(poly_active.shape, dtype=jnp.int32)
    poly_obj_wall_acc = jnp.zeros(poly_active.shape, dtype=jnp.int32)
    circle_obj_obj_acc = jnp.zeros(circle_active.shape, dtype=jnp.int32)
    circle_obj_wall_acc = jnp.zeros(circle_active.shape, dtype=jnp.int32)

    rr_active = jnp.any(jnp.asarray(state.acc_rr_manifolds.active, dtype=bool), axis=-1)
    rr_dyn_a = poly_dyn[:, poly_poly_pairs[:, 0]]
    rr_dyn_b = poly_dyn[:, poly_poly_pairs[:, 1]]
    rr_static_a = poly_static[:, poly_poly_pairs[:, 0]]
    rr_static_b = poly_static[:, poly_poly_pairs[:, 1]]
    rr_obj_obj = rr_active & rr_dyn_a & rr_dyn_b
    rr_obj_wall = rr_active & ((rr_dyn_a & rr_static_b) | (rr_static_a & rr_dyn_b))

    rr_obj_obj_int = rr_obj_obj.astype(jnp.int32)
    if poly_poly_pairs.shape[0]:
        poly_obj_obj_acc = poly_obj_obj_acc.at[:, poly_poly_pairs[:, 0]].add(rr_obj_obj_int)
        poly_obj_obj_acc = poly_obj_obj_acc.at[:, poly_poly_pairs[:, 1]].add(rr_obj_obj_int)

        rr_obj_wall_dyn_a = rr_obj_wall & rr_dyn_a
        rr_obj_wall_dyn_b = rr_obj_wall & rr_dyn_b
        poly_obj_wall_acc = poly_obj_wall_acc.at[:, poly_poly_pairs[:, 0]].add(
            rr_obj_wall_dyn_a.astype(jnp.int32)
        )
        poly_obj_wall_acc = poly_obj_wall_acc.at[:, poly_poly_pairs[:, 1]].add(
            rr_obj_wall_dyn_b.astype(jnp.int32)
        )

    cr_active = jnp.asarray(state.acc_cr_manifolds.active, dtype=bool)
    cr_circle_dyn = circle_dyn[:, circle_poly_pairs[:, 0]]
    cr_circle_static = circle_static[:, circle_poly_pairs[:, 0]]
    cr_poly_dyn = poly_dyn[:, circle_poly_pairs[:, 1]]
    cr_poly_static = poly_static[:, circle_poly_pairs[:, 1]]
    cr_obj_obj = cr_active & cr_circle_dyn & cr_poly_dyn
    cr_obj_wall = cr_active & ((cr_circle_dyn & cr_poly_static) | (cr_circle_static & cr_poly_dyn))

    cr_obj_obj_int = cr_obj_obj.astype(jnp.int32)
    if circle_poly_pairs.shape[0]:
        circle_obj_obj_acc = circle_obj_obj_acc.at[:, circle_poly_pairs[:, 0]].add(cr_obj_obj_int)
        poly_obj_obj_acc = poly_obj_obj_acc.at[:, circle_poly_pairs[:, 1]].add(cr_obj_obj_int)

        cr_obj_wall_circle = cr_obj_wall & cr_circle_dyn
        cr_obj_wall_poly = cr_obj_wall & cr_poly_dyn
        circle_obj_wall_acc = circle_obj_wall_acc.at[:, circle_poly_pairs[:, 0]].add(
            cr_obj_wall_circle.astype(jnp.int32)
        )
        poly_obj_wall_acc = poly_obj_wall_acc.at[:, circle_poly_pairs[:, 1]].add(
            cr_obj_wall_poly.astype(jnp.int32)
        )

    cc_active = jnp.asarray(state.acc_cc_manifolds.active, dtype=bool)
    cc_dyn_a = circle_dyn[:, circle_circle_pairs[:, 0]]
    cc_dyn_b = circle_dyn[:, circle_circle_pairs[:, 1]]
    cc_static_a = circle_static[:, circle_circle_pairs[:, 0]]
    cc_static_b = circle_static[:, circle_circle_pairs[:, 1]]
    cc_obj_obj = cc_active & cc_dyn_a & cc_dyn_b
    cc_obj_wall = cc_active & ((cc_dyn_a & cc_static_b) | (cc_static_a & cc_dyn_b))

    cc_obj_obj_int = cc_obj_obj.astype(jnp.int32)
    if circle_circle_pairs.shape[0]:
        circle_obj_obj_acc = circle_obj_obj_acc.at[:, circle_circle_pairs[:, 0]].add(cc_obj_obj_int)
        circle_obj_obj_acc = circle_obj_obj_acc.at[:, circle_circle_pairs[:, 1]].add(cc_obj_obj_int)

        cc_obj_wall_dyn_a = cc_obj_wall & cc_dyn_a
        cc_obj_wall_dyn_b = cc_obj_wall & cc_dyn_b
        circle_obj_wall_acc = circle_obj_wall_acc.at[:, circle_circle_pairs[:, 0]].add(
            cc_obj_wall_dyn_a.astype(jnp.int32)
        )
        circle_obj_wall_acc = circle_obj_wall_acc.at[:, circle_circle_pairs[:, 1]].add(
            cc_obj_wall_dyn_b.astype(jnp.int32)
        )

    poly_obj_obj_mask = poly_obj_obj_acc > 0
    poly_obj_wall_mask = poly_obj_wall_acc > 0
    circle_obj_obj_mask = circle_obj_obj_acc > 0
    circle_obj_wall_mask = circle_obj_wall_acc > 0

    poly_free = jnp.logical_and(
        poly_dyn, jnp.logical_not(jnp.logical_or(poly_obj_obj_mask, poly_obj_wall_mask))
    )
    circle_free = jnp.logical_and(
        circle_dyn, jnp.logical_not(jnp.logical_or(circle_obj_obj_mask, circle_obj_wall_mask))
    )

    object_object = jnp.logical_or(
        jnp.logical_or(jnp.any(rr_obj_obj, axis=-1), jnp.any(cr_obj_obj, axis=-1)),
        jnp.any(cc_obj_obj, axis=-1),
    )
    object_wall = jnp.logical_or(
        jnp.logical_or(jnp.any(rr_obj_wall, axis=-1), jnp.any(cr_obj_wall, axis=-1)),
        jnp.any(cc_obj_wall, axis=-1),
    )
    has_collision = jnp.logical_or(object_object, object_wall)
    free_motion = jnp.logical_not(has_collision)
    return EventFlags(
        object_object=object_object,
        object_wall=object_wall,
        free_motion=free_motion,
        polygons=ObjectEventMask(
            object_object=poly_obj_obj_mask,
            object_wall=poly_obj_wall_mask,
            free_motion=poly_free,
        ),
        circles=ObjectEventMask(
            object_object=circle_obj_obj_mask,
            object_wall=circle_obj_wall_mask,
            free_motion=circle_free,
        ),
    )


def make_batched_rollout(
    env,
    env_params,
    static_env_params,
    n_actions: int,
    n_envs: int,
    T: int,
    *,
    unroll: int = 8,
):
    """
    Returns a compiled function: rollout(key) -> (S_list, M_list, A_list, R_list, time_mask, events)
      S_list[k] -> (n_envs, T, ...)
      M_list[k] -> (n_envs, T, ...)
      A_list    -> (n_envs, T)   int32
      R_list    -> (n_envs, T)   float32
      time_mask -> (n_envs, T)   bool  (True while episode is alive at that step)
      events    -> EventFlags (n_envs, T) boolean masks for interaction classes
    The env/env_params/n_actions are captured in the closure (not dynamic args).
    """

    (
        _ncc,
        _ncr,
        _nrr,
        circle_circle_pairs,
        circle_poly_pairs,
        poly_poly_pairs,
    ) = get_pairwise_interaction_indices(static_env_params)

    entity_pairs = dict(
        circle_circle_pairs=circle_circle_pairs,
        circle_poly_pairs=circle_poly_pairs,
        poly_poly_pairs=poly_poly_pairs,
    )

    compute_event_flags_given_pairs = lambda state: compute_event_flags(state, entity_pairs)

    @jax.jit
    def rollout(key):
        key, k_reset, k_act, k_step = jr.split(key, 4)
        reset_keys = jr.split(k_reset, n_envs)

        # Reset all envs in parallel
        obs0, state0 = jax.vmap(env.reset, in_axes=(0, None))(reset_keys, env_params)
        running0 = jnp.ones((n_envs,), dtype=bool)

        # Pre-sample actions and per-step rngs (avoids splitting inside the loop)
        act_mat = jr.randint(k_act, (T, n_envs), 0, n_actions, dtype=jnp.int32)  # (T, N)
        step_rng = jr.split(k_step, T * n_envs).reshape(T, n_envs, 2)  # (T, N, 2)

        # Pull dtypes/shapes from initial observation
        S0, M0 = extract_state_and_masks_from_obs(obs0)

        def _mask_like(x, alive):
            # alive: (N,) -> broadcast over x’s leading N dimension
            return jnp.where(alive.reshape(-1, *([1] * (x.ndim - 1))), x, jnp.zeros_like(x))

        def step_fn(carry, inputs):
            state, running = carry
            a_t, k_t = inputs  # a_t: (N,), k_t: (N, 2)

            # Step all envs in parallel
            obs, state1, reward, done, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
                k_t, state, a_t, env_params
            )

            # Extract symbolic states + masks
            S_t, M_t = extract_state_and_masks_from_obs(obs)

            # We record validity for THIS step as "running" (alive before stepping)
            # then update running for the next step.
            running_next = running & (~done)

            # Zero-out outputs for envs that were already dead at this step
            S_t = jtu.tree_map(lambda x: _mask_like(x, running), S_t)
            M_t = jtu.tree_map(lambda x: _mask_like(x, running), M_t)
            r_t = jnp.where(running, reward, 0.0)

            ev = compute_event_flags_given_pairs(state1)
            ev_masked = jtu.tree_map(lambda arr: _mask_like(arr, running), ev)

            outputs = (S_t, M_t, a_t, r_t, running, ev_masked)  # running = alive this step
            return (state1, running_next), outputs

        (_, _), (S_seq, M_seq, A_seq, R_seq, alive_seq, E_seq) = jax.lax.scan(
            step_fn, (state0, running0), (act_mat, step_rng), length=T, unroll=unroll
        )
        # time-major -> env-major
        S_list = jtu.tree_map(lambda x: jnp.swapaxes(x, 0, 1), S_seq)  # (N, T, ...)
        M_list = jtu.tree_map(lambda x: jnp.swapaxes(x, 0, 1), M_seq)  # (N, T, ...)
        A_list = jnp.swapaxes(A_seq, 0, 1)  # (N, T)
        R_list = jnp.swapaxes(R_seq, 0, 1)  # (N, T)
        time_mask = jnp.swapaxes(alive_seq, 0, 1).astype(bool)  # (N, T) True when alive
        E_list = jtu.tree_map(lambda arr: jnp.swapaxes(arr, 0, 1), E_seq)

        return S_list, M_list, A_list, R_list, time_mask, E_list

    return rollout


def build_env_for_dataset(
    env_cfg: dict | None,
    level_path: str | None,
    reset_func: object | None = None,
    *,
    max_timesteps_override: int | None = None,
):
    """
    Returns: env, env_params, static_env_params, n_actions, level_for_pixels, reset_fn
    - level_for_pixels is a single 'level' object you can render for viz
    - reset_fn is what the env uses internally; used here to get level_for_pixels if needed
    """
    if env_cfg is not None:
        mode = env_cfg.get('train_level_mode', 'random')
        if mode == 'list':
            # Use the first level in the list; shapes are taken from the level
            levels = env_cfg.get('train_levels_list', [])
            assert len(levels) > 0, 'train_levels_list must be non-empty in list mode'
            level_name = levels[0]
            level, static_env_params, env_params = load_from_json_file(level_name)
            if max_timesteps_override is not None:
                env_params = env_params.replace(max_timesteps=int(max_timesteps_override))

            if reset_func is None:
                env_reset = lambda rng: level
            else:
                try:
                    candidate = reset_func(level)
                except TypeError:
                    env_reset = lambda rng: reset_func(level, rng)
                else:
                    env_reset = candidate if callable(candidate) else (lambda rng: candidate)

            env = make_kinetix_env(
                action_type=ActionType.DISCRETE,
                observation_type=ObservationType.SYMBOLIC_ENTITY,
                reset_fn=env_reset,
                env_params=env_params,
                static_env_params=static_env_params,
            )
            n_actions = int(
                2 * static_env_params.num_motor_bindings
                + static_env_params.num_thruster_bindings
                + 1
            )
            reset_fn = env_reset
            level_for_pixels = level

        else:
            # UED/random mode; shapes determined by max counts in env_cfg
            env_params, static_env_params = generate_params_from_config(env_cfg)
            if max_timesteps_override is not None:
                env_params = env_params.replace(max_timesteps=int(max_timesteps_override))
            base_reset_fn = make_reset_fn_from_config(env_cfg, env_params, static_env_params)

            if reset_func is None:
                reset_fn = base_reset_fn
            else:

                def reset_fn(rng):
                    rng_base, rng_rand = jr.split(rng)
                    base_level = base_reset_fn(rng_base)
                    try:
                        candidate = reset_func(base_level)
                    except TypeError:
                        return reset_func(base_level, rng_rand)
                    else:
                        return candidate(rng_rand) if callable(candidate) else candidate

            env = make_kinetix_env(
                action_type=ActionType.DISCRETE,
                observation_type=ObservationType.SYMBOLIC_ENTITY,
                reset_fn=reset_fn,
                env_params=env_params,
                static_env_params=static_env_params,
            )
            n_actions = int(
                2 * static_env_params.num_motor_bindings
                + static_env_params.num_thruster_bindings
                + 1
            )
            # sample one level (deterministic key) for viz/pixel renderer
            level_for_pixels = reset_fn(jr.PRNGKey(0))

    else:
        assert level_path is not None, 'Either env_cfg or level_path must be set'
        level_path_str = _normalize_level_path_maybe(level_path)
        level, static_env_params, env_params = load_from_json_file(level_path_str)

        if max_timesteps_override is not None:
            env_params = env_params.replace(max_timesteps=int(max_timesteps_override))

        if reset_func is None:
            env_reset = lambda rng: level
        else:
            try:
                candidate = reset_func(level)
            except TypeError:
                env_reset = lambda rng: reset_func(level, rng)
            else:
                env_reset = candidate if callable(candidate) else (lambda rng: candidate)

        env = make_kinetix_env(
            action_type=ActionType.DISCRETE,
            observation_type=ObservationType.SYMBOLIC_ENTITY,
            reset_fn=env_reset,
            env_params=env_params,
            static_env_params=static_env_params,
        )
        n_actions = int(
            2 * static_env_params.num_motor_bindings + static_env_params.num_thruster_bindings + 1
        )
        reset_fn = (env_reset,)
        level_for_pixels = level

    return env, env_params, static_env_params, n_actions, level_for_pixels, reset_fn

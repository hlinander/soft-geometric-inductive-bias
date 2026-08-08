from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, Literal, NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
from jax import random as jr
import jax_dataloader as jdl
from jax.experimental import checkify

from lib.jax.clifford.clifford import DataSpec
from experiments.env_utils import (
    build_env_for_dataset,
    make_batched_rollout,
    State,
    EventFlags,
    ObjectEventMask,
    make_state_to_pixels,
)


@dataclass
class DataKinetixEntitiesConfig:
    level_path: str | None = 'm/arm_left'
    env_cfg: Dict[str, Any] | None = None

    n_episodes: int = 100
    batch_size: int = 256
    shuffle: bool = True
    validation: bool = False
    validation_split_fraction: float = 0.2
    val_chunk_len: int = 128
    normalize: Literal['none', 'standardize', 'minmax'] = 'standardize'
    delta: bool = True
    seed: int = 0

    use_polygons: bool = True
    use_circles: bool = True
    use_joints: bool = True
    use_thrusters: bool = True
    filter_static_polygons: bool = False

    NAME: str = 'DataKinetixEntities'
    max_timesteps: int = 256
    rollout_unroll: int = 8
    reset_func: object | None = None


class DataKinetixEntities:
    r"""
    Flat "entity mode" dataset.

    Each frame is flattened to x_t \in R^D by concatenating the *raw* symbolic-entity
    observation arrays for polygons, circles, joints, and thrusters (in that order),
    optionally dropping some blocks per config flags.

    We build one-step pairs (x_t -> x_{t+1}) for all valid contiguous alive steps.
    """

    def __init__(self, cfg: DataKinetixEntitiesConfig):
        self.cfg = cfg
        key = jr.PRNGKey(cfg.seed)
        dataloader_key, data_sampling_key, pixel_env_key, validation_mask_key = jr.split(key, 4)
        self.dataloader_key = dataloader_key

        # --- Env (same helper you already use)
        env, env_params, static_env_params, n_actions, level_for_pixels, reset_fn = (
            build_env_for_dataset(
                cfg.env_cfg,
                cfg.level_path,
                cfg.reset_func,
                max_timesteps_override=cfg.max_timesteps,
            )
        )
        self.env = env
        self.env_params = env_params
        self.static_env_params = static_env_params
        self.level = level_for_pixels

        # Add pixel renderer
        state_to_pixels_fn = make_state_to_pixels(
            level_for_pixels, env_params, static_env_params, key=pixel_env_key
        )

        # --- Episodic rollout
        rollout = make_batched_rollout(
            env,
            env_params,
            static_env_params,
            n_actions,
            cfg.n_episodes,
            cfg.max_timesteps,
            unroll=cfg.rollout_unroll,
        )
        S_list, M_list, A_list, R_list, time_mask, event_flags = rollout(data_sampling_key)

        # Optionally drop static polygons from the flat representation (keep template for re-expansion).
        total_polygons = int(S_list['polygons'].shape[2])
        polygon_dim = int(S_list['polygons'].shape[3]) if total_polygons else 0
        if cfg.filter_static_polygons and total_polygons:
            inv_mass = level_for_pixels.polygon.inverse_mass[:total_polygons]
            active = level_for_pixels.polygon.active[:total_polygons]
            dyn_mask = jnp.logical_and(active, inv_mass > 1e-8)
            keep_indices = jnp.where(dyn_mask)[0]
        else:
            keep_indices = jnp.arange(total_polygons, dtype=np.int32)

        if total_polygons:
            poly_template_src = S_list['polygons'][0, 0]
            poly_mask_template_src = M_list['polygon_mask'][0, 0]
        else:
            poly_template_src = None
            poly_mask_template_src = None

        self._total_polygons = total_polygons
        self._polygon_keep_indices = keep_indices
        self._polygon_template = poly_template_src if poly_template_src is not None else None
        self._polygon_mask_template = (
            poly_mask_template_src if poly_mask_template_src is not None else None
        )
        if total_polygons:
            S_list['polygons'] = S_list['polygons'][:, :, keep_indices, :]
            M_list['polygon_mask'] = M_list['polygon_mask'][:, :, keep_indices]
            event_flags = self._slice_polygon_event_flags(event_flags, keep_indices)
        self._needs_polygon_expansion = bool(
            cfg.filter_static_polygons and total_polygons and len(keep_indices) < total_polygons
        )

        # Shapes per entity head (from obs0-like tensors inside S_list/M_list) after filtering
        P = S_list['polygons'].shape[2:] if total_polygons else (0, polygon_dim)
        C = S_list['circles'].shape[2:]
        J = S_list['joints'].shape[2:]
        Tt = S_list['thrusters'].shape[2:]
        nP = int(P[0]) if len(P) else 0
        Dp = int(P[1]) if len(P) > 1 else polygon_dim
        nC, Dc = int(C[0]), int(C[1])
        nJ, Dj = int(J[0]), int(J[1])
        nT, Dt = int(Tt[0]), int(Tt[1])

        # Keep episode 0's tensors for viz/pixels
        self.S_full = State(
            S_list['polygons'][0],
            S_list['circles'][0],
            S_list['joints'][0],
            S_list['thrusters'][0],
        )
        self.M_full = State(
            M_list['polygon_mask'][0],
            M_list['circle_mask'][0],
            M_list['joint_mask'][0],
            M_list['thruster_mask'][0],
        )

        # --- Store all episodes for multi-episode pixel rollouts
        self.S_episodes = State(
            polygons=S_list['polygons'],  # (N, T, P, Dp)
            circles=S_list['circles'],  # (N, T, C, Dc)
            joints=S_list['joints'],  # (N, T, J, Dj)
            thrusters=S_list['thrusters'],  # (N, T, Tt, Dt)
        )
        self.M_episodes = State(
            polygons=M_list['polygon_mask'],  # (N, T, P)
            circles=M_list['circle_mask'],  # (N, T, C)
            joints=M_list['joint_mask'],  # (N, T, J)
            thrusters=M_list['thruster_mask'],  # (N, T, Tt)
        )
        self.event_flags = EventFlags(
            object_object=event_flags.object_object,
            object_wall=event_flags.object_wall,
            free_motion=event_flags.free_motion,
            polygons=ObjectEventMask(
                object_object=event_flags.polygons.object_object[:, :, :nP],
                object_wall=event_flags.polygons.object_wall[:, :, :nP],
                free_motion=event_flags.polygons.free_motion[:, :, :nP],
            ),
            circles=ObjectEventMask(
                object_object=event_flags.circles.object_object[:, :, :nC],
                object_wall=event_flags.circles.object_wall[:, :, :nC],
                free_motion=event_flags.circles.free_motion[:, :, :nC],
            ),
        )

        if self._needs_polygon_expansion:

            def _state_to_pixels_wrapped(states: State, masks: State):
                expanded_states, expanded_masks = self.expand_states_with_static_polygons(
                    states, masks
                )
                return state_to_pixels_fn(expanded_states, expanded_masks)

            self.state_to_pixels = _state_to_pixels_wrapped
        else:
            self.state_to_pixels = state_to_pixels_fn

        # Allow dropping entity blocks by flags (affects D)
        _keepP = cfg.use_polygons
        _keepC = cfg.use_circles
        _keepJ = cfg.use_joints
        _keepT = cfg.use_thrusters

        def flat_one_episode(e):
            # Each returns (T, d_block)
            checkify.check(
                S_list['polygons'][e].shape[0] == cfg.max_timesteps,
                'reshapes will make wrong assumption',
            )
            # print('flatten')
            # assert S_list['polygons'][e].shape[0] == cfg.max_timesteps

            P_e = (
                S_list['polygons'][e].reshape(cfg.max_timesteps, -1)
                if _keepP
                else jnp.zeros((cfg.max_timesteps, 0), jnp.float32)
            )
            C_e = (
                S_list['circles'][e].reshape(cfg.max_timesteps, -1)
                if _keepC
                else jnp.zeros((cfg.max_timesteps, 0), jnp.float32)
            )
            J_e = (
                S_list['joints'][e].reshape(cfg.max_timesteps, -1)
                if _keepJ
                else jnp.zeros((cfg.max_timesteps, 0), jnp.float32)
            )
            T_e = (
                S_list['thrusters'][e].reshape(cfg.max_timesteps, -1)
                if _keepT
                else jnp.zeros((cfg.max_timesteps, 0), jnp.float32)
            )
            X_e = jnp.concatenate([P_e, C_e, J_e, T_e], axis=1)

            # masks expanded to field-length
            def expand_mask(mask_vec, d_per_obj):
                if d_per_obj == 0:
                    return jnp.zeros((cfg.max_timesteps, 0), jnp.float32)
                # mask_vec: (T, N) -> repeat each mask across its object's field-length d_per_obj
                m = mask_vec[..., None].repeat(d_per_obj, axis=-1)  # (T, N, d_per_obj)
                return m.reshape(cfg.max_timesteps, -1).astype(jnp.float32)

            MP_e = (
                expand_mask(M_list['polygon_mask'][e], Dp)
                if _keepP
                else jnp.zeros((cfg.max_timesteps, 0), jnp.float32)
            )
            MC_e = (
                expand_mask(M_list['circle_mask'][e], Dc)
                if _keepC
                else jnp.zeros((cfg.max_timesteps, 0), jnp.float32)
            )
            MJ_e = (
                expand_mask(M_list['joint_mask'][e], Dj)
                if _keepJ
                else jnp.zeros((cfg.max_timesteps, 0), jnp.float32)
            )
            MT_e = (
                expand_mask(M_list['thruster_mask'][e], Dt)
                if _keepT
                else jnp.zeros((cfg.max_timesteps, 0), jnp.float32)
            )
            M_e = jnp.concatenate([MP_e, MC_e, MJ_e, MT_e], axis=1)
            return X_e, M_e

        errs, (X_all, M_all) = jax.vmap(checkify.checkify(flat_one_episode))(
            jnp.arange(cfg.n_episodes)
        )
        errs.throw()
        # valid 1-step pairs (alive/alive)
        valid_pairs = time_mask[:, :-1] & time_mask[:, 1:]
        idx_e, idx_t = jnp.where(valid_pairs)
        self.episode_idxs = idx_e
        self.time_idxs = idx_t
        event_pairs = EventFlags(
            object_object=event_flags.object_object[idx_e, idx_t + 1],
            object_wall=event_flags.object_wall[idx_e, idx_t + 1],
            free_motion=event_flags.free_motion[idx_e, idx_t + 1],
            polygons=ObjectEventMask(
                object_object=event_flags.polygons.object_object[idx_e, idx_t + 1, :nP],
                object_wall=event_flags.polygons.object_wall[idx_e, idx_t + 1, :nP],
                free_motion=event_flags.polygons.free_motion[idx_e, idx_t + 1, :nP],
            ),
            circles=ObjectEventMask(
                object_object=event_flags.circles.object_object[idx_e, idx_t + 1, :nC],
                object_wall=event_flags.circles.object_wall[idx_e, idx_t + 1, :nC],
                free_motion=event_flags.circles.free_motion[idx_e, idx_t + 1, :nC],
            ),
        )
        self.event_flags_pairs = event_pairs

        X_in = X_all[idx_e, idx_t, :]
        X_out = X_all[idx_e, idx_t + 1, :]
        M_in = M_all[idx_e, idx_t, :]
        Y = (X_out - X_in) if cfg.delta else X_out

        # ---------- Normalization ----------
        self.norm_mean, self.norm_scale = None, None

        def _stats_standardize(x):
            mu = jnp.mean(x, axis=0, keepdims=True)
            sd = jnp.std(x, axis=0, keepdims=True) + 1e-8
            return mu, sd

        def _stats_minmax(x):
            lo = jnp.min(x, axis=0, keepdims=True)
            hi = jnp.max(x, axis=0, keepdims=True)
            mid = (hi + lo) / 2.0
            sc = (hi - lo) / 2.0 + 1e-8
            return mid, sc

        if cfg.normalize == 'standardize':
            mu, sc = _stats_standardize(X_in)
            self.norm_mean, self.norm_scale = mu, sc
        elif cfg.normalize == 'minmax':
            mu, sc = _stats_minmax(X_in)
            self.norm_mean, self.norm_scale = mu, sc

        def _norm_inputs(x):
            return x if self.norm_mean is None else (x - self.norm_mean) / self.norm_scale

        def _norm_abs(y):
            return y if self.norm_mean is None else (y - self.norm_mean) / self.norm_scale

        def _norm_delta(dy):
            return dy if self.norm_mean is None else dy / self.norm_scale

        X_in = _norm_inputs(X_in)
        if cfg.delta:
            Y = _norm_delta(Y)
        else:
            Y = _norm_abs(Y)

        # ---------- contiguous-chunk val split ----------
        def _nonoverlapping_val_mask(key, T: int, frac: float, chunk: int):
            T = int(max(0, T))
            if T == 0:
                return jnp.zeros((0,), dtype=bool)
            chunk = max(1, min(int(chunk), max(1, T // 2)))
            budget = int(np.ceil(frac * T))
            starts = jr.permutation(key, max(1, T - chunk + 1))
            mask = jnp.zeros(T, dtype=bool)
            covered = 0
            for s in starts:
                if not mask[s : s + chunk].any():
                    mask = mask.at[s : s + chunk].set(True)
                    covered += chunk
                    if covered >= budget:
                        break
            return mask[:T]

        def _gather_event_flags(source: EventFlags, indices: jnp.ndarray) -> EventFlags:
            return EventFlags(
                object_object=jnp.take(source.object_object, indices, axis=0),
                object_wall=jnp.take(source.object_wall, indices, axis=0),
                free_motion=jnp.take(source.free_motion, indices, axis=0),
                polygons=ObjectEventMask(
                    object_object=jnp.take(source.polygons.object_object, indices, axis=0),
                    object_wall=jnp.take(source.polygons.object_wall, indices, axis=0),
                    free_motion=jnp.take(source.polygons.free_motion, indices, axis=0),
                ),
                circles=ObjectEventMask(
                    object_object=jnp.take(source.circles.object_object, indices, axis=0),
                    object_wall=jnp.take(source.circles.object_wall, indices, axis=0),
                    free_motion=jnp.take(source.circles.free_motion, indices, axis=0),
                ),
            )

        val_mask = _nonoverlapping_val_mask(
            validation_mask_key, Y.shape[0], cfg.validation_split_fraction, cfg.val_chunk_len
        )
        train_mask = ~val_mask
        train_indices = jnp.asarray(np.nonzero(np.asarray(train_mask))[0], dtype=jnp.int32)
        val_indices = jnp.asarray(np.nonzero(np.asarray(val_mask))[0], dtype=jnp.int32)
        self._train_event_flags_flat = _gather_event_flags(event_pairs, train_indices)
        self._val_event_flags_flat = _gather_event_flags(event_pairs, val_indices)
        self.train_mask = train_mask
        self.val_mask = val_mask

        train_i, val_i = X_in[train_mask], X_in[val_mask]
        train_t, val_t = Y[train_mask], Y[val_mask]
        train_m, val_m = M_in[train_mask], M_in[val_mask]

        self.train_ds = jdl.ArrayDataset(train_i, train_t, train_m)
        self.val_ds = jdl.ArrayDataset(val_i, val_t, val_m)
        self._train_arrays = (train_i, train_t, train_m)
        self._val_arrays = (val_i, val_t, val_m)
        self._train_episode_idxs = self.episode_idxs[train_mask]
        self._train_time_idxs = self.time_idxs[train_mask]
        self._val_episode_idxs = self.episode_idxs[val_mask]
        self._val_time_idxs = self.time_idxs[val_mask]
        self._train_sequence_cache: dict[int, jdl.ArrayDataset] = {}
        self._val_sequence_cache: dict[int, jdl.ArrayDataset] = {}

        # Persist shapes for encoder construction
        self.shape_info = dict(
            nP=nP if cfg.use_polygons else 0,
            Dp=Dp,
            nC=nC if cfg.use_circles else 0,
            Dc=Dc,
            nJ=nJ if cfg.use_joints else 0,
            Dj=Dj,
            nT=nT if cfg.use_thrusters else 0,
            Dt=Dt,
        )

    def data_spec(self) -> DataSpec:
        dim = self.train_ds.arrays[0].shape[-1]
        return DataSpec(input_shape=(dim,), output_shape=(dim,), target_shape=(dim,))

    def get_dataloader(
        self,
        *,
        sequence_len: int = 1,
        batch_size: int | None = None,
        shuffle: bool | None = None,
        validation: bool | None = None,
    ):
        use_val = self.cfg.validation if validation is None else bool(validation)
        ds = self._select_dataset(sequence_len=sequence_len, validation=use_val)
        batch = self.cfg.batch_size if batch_size is None else batch_size
        do_shuffle = self.cfg.shuffle if shuffle is None else shuffle
        return jdl.DataLoader(
            ds,
            backend='jax',
            batch_size=batch,
            shuffle=do_shuffle,
            generator=self.dataloader_key,
        )

    @property
    def train_dataloader(self):
        self.cfg.validation = False
        return self.get_dataloader(validation=False)

    @property
    def val_dataloader(self):
        self.cfg.validation = True
        return self.get_dataloader(validation=True)

    def get_val_dataloader_with_batch_size(self, batch_size=None, *, sequence_len: int = 1):
        return jdl.DataLoader(
            self._select_dataset(sequence_len=sequence_len, validation=True),
            backend='jax',
            batch_size=batch_size,
            shuffle=False,
            generator=self.dataloader_key,
        )

    def get_event_flags(self, *, validation: bool = False) -> EventFlags:
        """Return per-sample event flags aligned with the flat (X_in -> Y) pairs."""
        return self._val_event_flags_flat if validation else self._train_event_flags_flat

    def _slice_polygon_event_flags(self, flags: EventFlags, keep: jnp.ndarray) -> EventFlags:
        """Restrict polygon event tensors to the kept dynamic indices."""
        if flags.polygons.object_object.shape[-1] == keep.size:
            return flags

        return EventFlags(
            object_object=flags.object_object,
            object_wall=flags.object_wall,
            free_motion=flags.free_motion,
            polygons=ObjectEventMask(
                object_object=flags.polygons.object_object[:, :, keep],
                object_wall=flags.polygons.object_wall[:, :, keep],
                free_motion=flags.polygons.free_motion[:, :, keep],
            ),
            circles=flags.circles,
        )

    def _event_flags_to_flat_masks(self, flags: EventFlags) -> dict[str, jax.Array]:
        n_samples = int(flags.object_object.shape[0])
        shapes = self.shape_info
        nP, Dp = int(shapes['nP']), int(shapes['Dp'])
        nC, Dc = int(shapes['nC']), int(shapes['Dc'])
        nJ, Dj = int(shapes['nJ']), int(shapes['Dj'])
        nT, Dt = int(shapes['nT']), int(shapes['Dt'])

        def expand(mask_block, count, dim):
            if count == 0 or dim == 0:
                return jnp.zeros((n_samples, 0), dtype=jnp.float32)
            arr = jnp.asarray(mask_block, dtype=jnp.float32)
            arr = arr[:, :count]
            repeated = jnp.repeat(arr[..., None], dim, axis=-1)
            return repeated.reshape(n_samples, count * dim)

        zeros_j = (
            jnp.zeros((n_samples, nJ * Dj), dtype=jnp.float32)
            if (nJ and Dj)
            else jnp.zeros((n_samples, 0), dtype=jnp.float32)
        )
        zeros_t = (
            jnp.zeros((n_samples, nT * Dt), dtype=jnp.float32)
            if (nT and Dt)
            else jnp.zeros((n_samples, 0), dtype=jnp.float32)
        )

        out: dict[str, jax.Array] = {}
        for key in ('object_object', 'object_wall', 'free_motion'):
            poly_mask = expand(getattr(flags.polygons, key), nP, Dp)
            circ_mask = expand(getattr(flags.circles, key), nC, Dc)
            parts = [poly_mask, circ_mask, zeros_j, zeros_t]
            out[key] = (
                jnp.concatenate(parts, axis=1)
                if parts
                else jnp.zeros((n_samples, 0), dtype=jnp.float32)
            )
        return out

    def get_event_feature_masks(self, *, validation: bool = False) -> dict[str, jax.Array]:
        flags = self.get_event_flags(validation=validation)
        return self._event_flags_to_flat_masks(flags)

    def get_event_sequence_masks(
        self, *, sequence_len: int, validation: bool = False
    ) -> dict[str, jax.Array]:
        flat_masks = self.get_event_feature_masks(validation=validation)
        meta = self.get_sequence_metadata(sequence_len=sequence_len, validation=validation)
        indices = np.asarray(meta.indices)
        seq_masks = {
            key: jnp.asarray(np.asarray(mask)[indices]) for key, mask in flat_masks.items()
        }
        return seq_masks

    def denormalize(self, x):
        if self.norm_mean is None:
            return x
        return x * self.norm_scale + self.norm_mean

    def normalize(self, x):
        if self.norm_mean is None:
            return x
        return (x - self.norm_mean) / self.norm_scale

    def episode_count(self) -> int:
        return int(self.cfg.n_episodes)

    def get_episode(self, e: int) -> tuple[State, State]:
        """Return (S_e, M_e) for episode e with shapes (T, ...)."""
        return (
            State(
                polygons=self.S_episodes.polygons[e],
                circles=self.S_episodes.circles[e],
                joints=self.S_episodes.joints[e],
                thrusters=self.S_episodes.thrusters[e],
            ),
            State(
                polygons=self.M_episodes.polygons[e],
                circles=self.M_episodes.circles[e],
                joints=self.M_episodes.joints[e],
                thrusters=self.M_episodes.thrusters[e],
            ),
        )

    def _select_dataset(self, *, sequence_len: int, validation: bool):
        if sequence_len <= 1:
            return self.val_ds if validation else self.train_ds
        cache = self._val_sequence_cache if validation else self._train_sequence_cache
        if sequence_len in cache:
            return cache[sequence_len]
        arrays = self._val_arrays if validation else self._train_arrays
        episodes = self._val_episode_idxs if validation else self._train_episode_idxs
        times = self._val_time_idxs if validation else self._train_time_idxs
        seq_arrays = self._build_sequence_arrays(arrays, episodes, times, sequence_len)
        dataset = jdl.ArrayDataset(*seq_arrays)
        cache[sequence_len] = dataset
        return dataset

    def _build_sequence_arrays(
        self,
        arrays: tuple[jax.Array, jax.Array, jax.Array],
        episodes: jax.Array,
        times: jax.Array,
        sequence_len: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        inputs, targets, masks = (np.asarray(arr) for arr in arrays)
        indices, _, _ = self._compute_sequence_windows(arrays, episodes, times, sequence_len)
        seq_inputs = inputs[indices]
        seq_targets = targets[indices]
        seq_masks = masks[indices]

        return tuple(jnp.asarray(arr) for arr in (seq_inputs, seq_targets, seq_masks))

    class SequenceWindowMetadata(NamedTuple):
        indices: jnp.ndarray
        episode_ids: jnp.ndarray
        time_ids: jnp.ndarray

    def _compute_sequence_windows(
        self,
        arrays: tuple[jax.Array, jax.Array, jax.Array],
        episodes: jax.Array,
        times: jax.Array,
        sequence_len: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        inputs = np.asarray(arrays[0])
        episodes_np = np.asarray(episodes)
        times_np = np.asarray(times)

        if inputs.shape[0] < sequence_len:
            raise ValueError(
                f'sequence_len {sequence_len} exceeds available trajectory length {inputs.shape[0]}'
            )

        stride = max(1, sequence_len // 2)
        base_indices = np.arange(0, inputs.shape[0] - sequence_len + 1, stride)
        window_indices = base_indices[:, None] + np.arange(sequence_len)

        ep_windows = episodes_np[window_indices]
        time_windows = times_np[window_indices]

        same_episode = np.all(ep_windows == ep_windows[:, :1], axis=1)
        contiguous = np.all(
            time_windows
            == (time_windows[:, :1] + np.arange(sequence_len, dtype=time_windows.dtype)[None, :]),
            axis=1,
        )

        valid_windows = same_episode & contiguous

        if not np.any(valid_windows):
            raise ValueError(f'No contiguous sequences of length {sequence_len} found in dataset')

        indices = window_indices[valid_windows]
        return indices, ep_windows[valid_windows], time_windows[valid_windows]

    def get_sequence_metadata(
        self,
        *,
        sequence_len: int,
        validation: bool = False,
    ) -> SequenceWindowMetadata:
        arrays = self._val_arrays if validation else self._train_arrays
        episodes = self._val_episode_idxs if validation else self._train_episode_idxs
        times = self._val_time_idxs if validation else self._train_time_idxs
        indices, ep_windows, time_windows = self._compute_sequence_windows(
            arrays, episodes, times, sequence_len
        )
        return self.SequenceWindowMetadata(
            indices=jnp.asarray(indices),
            episode_ids=jnp.asarray(ep_windows),
            time_ids=jnp.asarray(time_windows),
        )

    def mask_to_entity_tokens(self, mask: jax.Array) -> jax.Array:
        mask = jnp.asarray(mask, dtype=bool)
        tokens = []
        cursor = 0
        leading_shape = mask.shape[:-1]
        for count_key, dim_key in [('nP', 'Dp'), ('nC', 'Dc'), ('nJ', 'Dj'), ('nT', 'Dt')]:
            count = int(self.shape_info[count_key])
            dim = int(self.shape_info[dim_key])
            span = count * dim
            if span == 0:
                continue
            block = mask[..., cursor : cursor + span]
            block = block.reshape(leading_shape + (count, dim))
            tokens.append(block.any(axis=-1))
            cursor += span
        if cursor != mask.shape[-1]:
            raise ValueError('mask width does not match entity layout')
        if not tokens:
            return jnp.zeros(leading_shape + (0,), dtype=bool)
        return jnp.concatenate(tokens, axis=-1)

    def expand_states_with_static_polygons(
        self, states: State, masks: State
    ) -> tuple[State, State]:
        if not self._needs_polygon_expansion or self._polygon_template is None:
            return states, masks
        T = int(states.polygons.shape[0])
        template = jnp.broadcast_to(
            self._polygon_template, (T,) + tuple(self._polygon_template.shape)
        )
        mask_template = jnp.broadcast_to(
            self._polygon_mask_template, (T,) + tuple(self._polygon_mask_template.shape)
        )
        if int(self._polygon_keep_indices.shape[0]) > 0 and states.polygons.shape[1]:
            template = template.at[:, self._polygon_keep_indices, :].set(states.polygons)
            mask_template = mask_template.at[:, self._polygon_keep_indices].set(masks.polygons)
        expanded_states = State(
            polygons=template,
            circles=states.circles,
            joints=states.joints,
            thrusters=states.thrusters,
        )
        expanded_masks = State(
            polygons=mask_template,
            circles=masks.circles,
            joints=masks.joints,
            thrusters=masks.thrusters,
        )
        return expanded_states, expanded_masks

    @property
    def dynamic_polygon_indices(self) -> np.ndarray:
        return self._polygon_keep_indices

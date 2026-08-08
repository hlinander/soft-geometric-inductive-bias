# tests/test_kinetix_entities_dataset.py
import pytest
from pathlib import Path

import json
import numpy as np
import jax.random as jr

from experiments.kinetix_entities_dataset import (
    DataKinetixEntities,
    DataKinetixEntitiesConfig,
)

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def env_cfg_list():
    # Keep shapes stable and compiles fast via a shipped level.
    return {
        'train_level_mode': 'list',
        'train_levels_list': ['m/arm_left'],
    }


def _assert_dataset_shapes(ds):
    Xtr, Ytr, Mtr = ds.train_ds.arrays
    Xva, Yva, Mva = ds.val_ds.arrays

    # aligned dims
    assert Xtr.shape[1] == Ytr.shape[1] == Mtr.shape[1]
    assert Xva.shape[1] == Yva.shape[1] == Mva.shape[1]

    # at least some data in both splits
    assert Xtr.shape[0] > 0
    assert Xva.shape[0] > 0

    # masks same shape as inputs
    assert Mtr.shape == Xtr.shape
    assert Mva.shape == Xva.shape


def _assert_normalize_roundtrip(ds):
    Xtr = ds.train_ds.arrays[0]
    x = Xtr[: min(8, len(Xtr))]  # keep fast
    x_rt = ds.denormalize(ds.normalize(x))
    assert np.max(np.abs(np.asarray(x_rt) - np.asarray(x))) < 1e-5


def _rows(a, cap=256):
    """Approximate uniqueness set to test split disjointness."""
    return {tuple(row) for row in np.asarray(a[: min(len(a), cap)])}


def _dynamic_polygon_count(level_path: Path) -> int:
    with open(level_path, 'r') as fp:
        level = json.load(fp)
    polys = level['env_state']['polygon']
    return sum(1 for poly in polys if poly.get('active', False) and poly.get('inverse_mass', 0) > 0)


# ---------------------------------------------------------------------
# Tests (keep shapes tiny for speed)
# ---------------------------------------------------------------------

N_EP = 2
T = 32
BATCH = 4
VAL_CHUNK = 8


@pytest.mark.parametrize('delta', [True, False])
def test_entities_dataset_list_mode_polys_circles_only(delta):
    """
    Build the flat 'entities' dataset using list mode and only polygons/circles to keep it fast.
    Validate shapes, masks, normalization, and train/val disjointness.
    """
    cfg = DataKinetixEntitiesConfig(
        env_cfg=env_cfg_list(),
        n_episodes=N_EP,
        max_timesteps=T,
        rollout_unroll=4,
        batch_size=BATCH,
        normalize='standardize',
        delta=delta,
        validation_split_fraction=0.25,
        val_chunk_len=VAL_CHUNK,
        seed=12,
        # keep minimal objects for speed
        use_polygons=True,
        use_circles=True,
        use_joints=False,
        use_thrusters=False,
    )
    ds = DataKinetixEntities(cfg)

    # Basic shape/mask/normalization checks
    _assert_dataset_shapes(ds)
    _assert_normalize_roundtrip(ds)

    # Split disjointness and size sanity
    Xtr, Ytr, _ = ds.train_ds.arrays
    Xva, Yva, _ = ds.val_ds.arrays
    tr, va = _rows(Xtr), _rows(Xva)
    assert len(tr.intersection(va)) == 0
    assert Xtr.shape[0] + Xva.shape[0] == Ytr.shape[0] + Yva.shape[0]

    # Dataloader batch shapes
    dl = ds.train_dataloader
    x, y, m = next(iter(dl))
    assert x.shape[0] == y.shape[0] == m.shape[0] == BATCH
    assert x.shape[1] == y.shape[1] == m.shape[1]

    # The dataset exposes shape_info for encoder construction
    shp = ds.shape_info
    for k in ('nP', 'Dp', 'nC', 'Dc', 'nJ', 'Dj', 'nT', 'Dt'):
        assert k in shp, f'missing shape_info[{k}]'


def test_entities_sequence_dataloader():
    cfg = DataKinetixEntitiesConfig(
        env_cfg=env_cfg_list(),
        n_episodes=N_EP,
        max_timesteps=T,
        rollout_unroll=4,
        batch_size=2,
        normalize='standardize',
        delta=True,
        validation_split_fraction=0.1,
        val_chunk_len=VAL_CHUNK,
        seed=21,
        use_polygons=True,
        use_circles=True,
        use_joints=False,
        use_thrusters=False,
        shuffle=False,
    )
    ds = DataKinetixEntities(cfg)
    seq_len = 4
    dl = ds.get_dataloader(sequence_len=seq_len, batch_size=2, shuffle=False)
    inputs, targets, mask = next(iter(dl))

    cached_inputs, cached_targets, cached_masks = ds._train_sequence_cache[seq_len].arrays

    assert inputs.shape[0] == 2
    assert inputs.shape[1] == seq_len
    assert inputs.shape == targets.shape == mask.shape

    np.testing.assert_allclose(np.asarray(inputs), np.asarray(cached_inputs[:2]))
    np.testing.assert_allclose(np.asarray(targets), np.asarray(cached_targets[:2]))
    np.testing.assert_allclose(np.asarray(mask), np.asarray(cached_masks[:2]))


def test_level_path_reset_fn_randomizes_episode_trajectories():
    """Custom reset functions should yield distinct episodic rollouts."""

    level_path = Path('src/experiments/envs/4balls.json').resolve().as_posix()

    def reset_func(level):
        def _reset(rng):
            pos_rng, vel_rng = jr.split(rng)
            pos_jitter = jr.uniform(
                pos_rng,
                shape=level.circle.position.shape,
                minval=-0.25,
                maxval=0.25,
            )
            vel_samples = jr.normal(vel_rng, shape=level.circle.velocity.shape) * 0.05
            return level.replace(
                circle=level.circle.replace(
                    position=level.circle.position + pos_jitter,
                    velocity=vel_samples,
                )
            )

        return _reset

    cfg = DataKinetixEntitiesConfig(
        level_path=level_path,
        env_cfg=None,
        n_episodes=3,
        max_timesteps=32,
        rollout_unroll=1,
        batch_size=3,
        normalize='none',
        delta=True,
        seed=7,
        use_polygons=False,
        use_circles=True,
        use_joints=False,
        use_thrusters=False,
        reset_func=reset_func,
    )

    ds = DataKinetixEntities(cfg)

    # flatten circle trajectories per episode to detect meaningful differences
    circle_traj = np.asarray(ds.S_episodes.circles).reshape(cfg.n_episodes, -1)
    deviations = np.max(np.abs(circle_traj - circle_traj[0]), axis=1)

    assert np.any(deviations[1:] > 1e-3), 'reset_fn randomization should alter episode trajectories'


@pytest.mark.parametrize('env_name', ['2rectangles', '2balls_2rectangles', '2balls'])
def test_filter_static_polygons_drops_walls(env_name):
    level_path = Path(f'src/experiments/envs/{env_name}.json').resolve().as_posix()
    cfg = DataKinetixEntitiesConfig(
        level_path=level_path,
        env_cfg=None,
        n_episodes=1,
        max_timesteps=16,
        rollout_unroll=1,
        batch_size=2,
        normalize='standardize',
        delta=True,
        seed=0,
        use_polygons=True,
        use_circles=True,
        use_joints=False,
        use_thrusters=False,
        filter_static_polygons=True,
        val_chunk_len=8,
    )
    ds = DataKinetixEntities(cfg)

    expected_polys = _dynamic_polygon_count(Path(level_path))
    assert ds.shape_info['nP'] == expected_polys
    assert ds.dynamic_polygon_indices.shape[0] == expected_polys
    if expected_polys > 0:
        inv_mass = np.asarray(ds.level.polygon.inverse_mass)
        keep = np.asarray(ds.dynamic_polygon_indices, dtype=int)
        assert np.all(inv_mass[keep] > 1e-8)


def test_state_to_pixels_handles_filtered_polygons():
    level_path = Path('src/experiments/envs/2rectangles.json').resolve().as_posix()
    cfg = DataKinetixEntitiesConfig(
        level_path=level_path,
        env_cfg=None,
        n_episodes=1,
        max_timesteps=8,
        rollout_unroll=1,
        batch_size=2,
        normalize='standardize',
        delta=True,
        seed=0,
        use_polygons=True,
        use_circles=False,
        use_joints=False,
        use_thrusters=False,
        filter_static_polygons=True,
        val_chunk_len=4,
    )
    ds = DataKinetixEntities(cfg)
    frames = ds.state_to_pixels(ds.S_full, ds.M_full)
    assert frames.shape[0] == ds.S_full.polygons.shape[0]
    assert frames.ndim == 4

import numpy as np

from experiments.kinetix_entities_dataset import DataKinetixEntities
from experiments.utils.data_config import make_multi_rectangle_data_config


def _build_dataset(*, n_episodes=6, n_rectangles=2, seed=0):
    cfg = make_multi_rectangle_data_config(
        n_episodes=n_episodes, n_rectangles=n_rectangles, batch_size=8, data_seed=seed
    )
    cfg.shuffle = False
    return DataKinetixEntities(cfg)


def test_event_flags_scene_and_object_alignment():
    ds = _build_dataset(n_episodes=4, n_rectangles=2, seed=1)
    flags = ds.event_flags

    # scene-level booleans per (episode,timestep)
    obj_obj = np.asarray(flags.object_object)
    obj_wall = np.asarray(flags.object_wall)
    free = np.asarray(flags.free_motion)

    assert (
        obj_obj.shape
        == obj_wall.shape
        == free.shape
        == (
            ds.cfg.n_episodes,
            ds.cfg.max_timesteps,
        )
    )

    poly_masks = {
        name: np.asarray(getattr(flags.polygons, name))
        for name in ('object_object', 'object_wall', 'free_motion')
    }
    circ_masks = {
        name: np.asarray(getattr(flags.circles, name))
        for name in ('object_object', 'object_wall', 'free_motion')
    }

    # If any object mask is true, scene flag must be true
    for name in ('object_object', 'object_wall'):
        poly_any = poly_masks[name].any(axis=-1)
        circ_any = circ_masks[name].any(axis=-1)
        scene = obj_obj if name == 'object_object' else obj_wall
        assert np.all(scene >= poly_any)
        assert np.all(scene >= circ_any)

    # Free-motion per object should be mutually exclusive with collisions
    polys_collide = poly_masks['object_object'] | poly_masks['object_wall']
    circles_collide = circ_masks['object_object'] | circ_masks['object_wall']
    assert np.array_equal(
        poly_masks['free_motion'],
        np.logical_and(poly_masks['free_motion'], ~polys_collide),
    )
    assert np.array_equal(
        circ_masks['free_motion'],
        np.logical_and(circ_masks['free_motion'], ~circles_collide),
    )


def test_event_feature_masks_follow_event_flags_per_object():
    ds = _build_dataset(n_episodes=4, n_rectangles=2, seed=2)
    masks = ds.get_event_feature_masks(validation=False)
    flags = ds._train_event_flags_flat

    flat_length = ds.train_ds.arrays[0].shape[-1]
    for key in ('object_object', 'object_wall', 'free_motion'):
        assert masks[key].shape == (ds.train_ds.arrays[0].shape[0], flat_length)

    shapes = ds.shape_info
    nP, Dp = int(shapes['nP']), int(shapes['Dp'])
    nC, Dc = int(shapes['nC']), int(shapes['Dc'])
    nJ, Dj = int(shapes['nJ']), int(shapes['Dj'])
    nT, Dt = int(shapes['nT']), int(shapes['Dt'])

    offset = 0
    for obj_idx in range(nP):
        sl = slice(offset + obj_idx * Dp, offset + (obj_idx + 1) * Dp)
        for name in ('object_object', 'object_wall', 'free_motion'):
            mask_slice = np.asarray(masks[name])[:, sl]
            flag_vals = np.asarray(getattr(flags.polygons, name))[:, obj_idx][:, None]
            expected = flag_vals.astype(np.float32) * np.ones_like(mask_slice)
            assert np.array_equal(mask_slice, expected)
    offset += nP * Dp

    for obj_idx in range(nC):
        sl = slice(offset + obj_idx * Dc, offset + (obj_idx + 1) * Dc)
        for name in ('object_object', 'object_wall', 'free_motion'):
            mask_slice = np.asarray(masks[name])[:, sl]
            flag_vals = np.asarray(getattr(flags.circles, name))[:, obj_idx][:, None]
            expected = flag_vals.astype(np.float32) * np.ones_like(mask_slice)
            assert np.array_equal(mask_slice, expected)
    offset += nC * Dc

    if nJ and Dj:
        joint_slice = slice(offset, offset + nJ * Dj)
        for name in ('object_object', 'object_wall', 'free_motion'):
            assert np.count_nonzero(np.asarray(masks[name])[:, joint_slice]) == 0
    offset += nJ * Dj

    if nT and Dt:
        thr_slice = slice(offset, offset + nT * Dt)
        for name in ('object_object', 'object_wall', 'free_motion'):
            assert np.count_nonzero(np.asarray(masks[name])[:, thr_slice]) == 0


def test_event_sequence_masks_match_metadata_indices():
    seq_len = 6
    ds = _build_dataset(n_episodes=5, n_rectangles=2, seed=3)
    seq_meta = ds.get_sequence_metadata(sequence_len=seq_len, validation=False)
    seq_masks = ds.get_event_sequence_masks(sequence_len=seq_len, validation=False)
    flat_masks = ds.get_event_feature_masks(validation=False)

    indices = np.asarray(seq_meta.indices)
    for name, seq_mask in seq_masks.items():
        # seq_mask should be flat_masks gathered at indices
        gathered = np.asarray(flat_masks[name])[indices]
        assert np.array_equal(np.asarray(seq_mask), gathered)

        # ensure that time order is preserved for first sample
        first_idx = indices[0]
        assert np.array_equal(gathered[0], np.asarray(flat_masks[name])[first_idx])

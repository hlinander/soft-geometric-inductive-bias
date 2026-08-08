import numpy as np
import jax.numpy as jnp
import jax.random as jr
from experiments.utils.data_config import make_multi_rectangle_data_config
from experiments.kinetix_entities_dataset import DataKinetixEntities
from experiments.env_utils import State


def _flatten_state_slice(ds: DataKinetixEntities, episode: int, times: np.ndarray) -> np.ndarray:
    seq_len = len(times)
    shapes = ds.shape_info
    blocks = []

    polys = np.asarray(ds.S_episodes.polygons)[episode, times]
    circles = np.asarray(ds.S_episodes.circles)[episode, times]
    joints = np.asarray(ds.S_episodes.joints)[episode, times]
    thrusters = np.asarray(ds.S_episodes.thrusters)[episode, times]

    if ds.cfg.use_polygons and shapes['Dp'] > 0:
        blocks.append(polys.reshape(seq_len, -1).astype(np.float32))
    else:
        blocks.append(np.zeros((seq_len, 0), dtype=np.float32))

    if ds.cfg.use_circles and shapes['Dc'] > 0:
        blocks.append(circles.reshape(seq_len, -1).astype(np.float32))
    else:
        blocks.append(np.zeros((seq_len, 0), dtype=np.float32))

    if ds.cfg.use_joints and shapes['Dj'] > 0:
        blocks.append(joints.reshape(seq_len, -1).astype(np.float32))
    else:
        blocks.append(np.zeros((seq_len, 0), dtype=np.float32))

    if ds.cfg.use_thrusters and shapes['Dt'] > 0:
        blocks.append(thrusters.reshape(seq_len, -1).astype(np.float32))
    else:
        blocks.append(np.zeros((seq_len, 0), dtype=np.float32))

    return np.concatenate(blocks, axis=1) if blocks else np.zeros((seq_len, 0), dtype=np.float32)


def _flatten_mask_slice(ds: DataKinetixEntities, episode: int, times: np.ndarray) -> np.ndarray:
    seq_len = len(times)
    shapes = ds.shape_info
    blocks = []

    m_polys = np.asarray(ds.M_episodes.polygons)[episode, times]
    m_circles = np.asarray(ds.M_episodes.circles)[episode, times]
    m_joints = np.asarray(ds.M_episodes.joints)[episode, times]
    m_thrusters = np.asarray(ds.M_episodes.thrusters)[episode, times]

    if ds.cfg.use_polygons and shapes['Dp'] > 0:
        block = np.repeat(m_polys[..., None], shapes['Dp'], axis=-1).reshape(seq_len, -1)
        blocks.append(block.astype(np.float32))
    else:
        blocks.append(np.zeros((seq_len, 0), dtype=np.float32))

    if ds.cfg.use_circles and shapes['Dc'] > 0:
        block = np.repeat(m_circles[..., None], shapes['Dc'], axis=-1).reshape(seq_len, -1)
        blocks.append(block.astype(np.float32))
    else:
        blocks.append(np.zeros((seq_len, 0), dtype=np.float32))

    if ds.cfg.use_joints and shapes['Dj'] > 0:
        block = np.repeat(m_joints[..., None], shapes['Dj'], axis=-1).reshape(seq_len, -1)
        blocks.append(block.astype(np.float32))
    else:
        blocks.append(np.zeros((seq_len, 0), dtype=np.float32))

    if ds.cfg.use_thrusters and shapes['Dt'] > 0:
        block = np.repeat(m_thrusters[..., None], shapes['Dt'], axis=-1).reshape(seq_len, -1)
        blocks.append(block.astype(np.float32))
    else:
        blocks.append(np.zeros((seq_len, 0), dtype=np.float32))

    return np.concatenate(blocks, axis=1) if blocks else np.zeros((seq_len, 0), dtype=np.float32)


def _state_and_mask_slice(
    ds: DataKinetixEntities, episode: int, times: np.ndarray
) -> tuple[State, State]:
    polys = jnp.asarray(np.asarray(ds.S_episodes.polygons)[episode, times])
    circles = jnp.asarray(np.asarray(ds.S_episodes.circles)[episode, times])
    joints = jnp.asarray(np.asarray(ds.S_episodes.joints)[episode, times])
    thrusters = jnp.asarray(np.asarray(ds.S_episodes.thrusters)[episode, times])

    m_polys = jnp.asarray(np.asarray(ds.M_episodes.polygons)[episode, times])
    m_circles = jnp.asarray(np.asarray(ds.M_episodes.circles)[episode, times])
    m_joints = jnp.asarray(np.asarray(ds.M_episodes.joints)[episode, times])
    m_thrusters = jnp.asarray(np.asarray(ds.M_episodes.thrusters)[episode, times])

    return (
        State(polygons=polys, circles=circles, joints=joints, thrusters=thrusters),
        State(polygons=m_polys, circles=m_circles, joints=m_joints, thrusters=m_thrusters),
    )


def test_multi_rectangle_multiframe_sequences_align_with_raw_states():
    sequence_len = 4
    batch_size = 16
    cfg = make_multi_rectangle_data_config(
        n_episodes=100, n_rectangles=4, batch_size=batch_size, data_seed=0
    )
    cfg.shuffle = True
    ds = DataKinetixEntities(cfg)

    dl = ds.get_dataloader(sequence_len=sequence_len, batch_size=batch_size, shuffle=True)
    inputs, targets, masks = next(iter(dl))

    inputs_np = np.asarray(inputs)
    targets_np = np.asarray(targets)
    masks_np = np.asarray(masks)

    assert inputs_np.shape == (batch_size, sequence_len, inputs_np.shape[-1])
    assert targets_np.shape == inputs_np.shape
    assert masks_np.shape == inputs_np.shape

    mu_vec = None if ds.norm_mean is None else np.asarray(ds.norm_mean)[0]
    scale_vec = None if ds.norm_scale is None else np.asarray(ds.norm_scale)[0]

    x0 = inputs_np[:, :-1, :]
    y0 = targets_np[:, :-1, :]
    x1 = inputs_np[:, 1:, :]

    if mu_vec is None:
        expected_next = x0 + y0
    else:
        mu_bc = mu_vec.reshape(1, 1, -1)
        scale_bc = scale_vec.reshape(1, 1, -1)
        expected_next = ((x0 * scale_bc + mu_bc) + y0 * scale_bc - mu_bc) / scale_bc

    np.testing.assert_allclose(expected_next, x1, atol=1e-5, rtol=1e-5)

    meta = ds.get_sequence_metadata(sequence_len=sequence_len, validation=False)
    seq_dataset = ds._train_sequence_cache[sequence_len]
    cached_inputs = np.asarray(seq_dataset.arrays[0])
    cached_targets = np.asarray(seq_dataset.arrays[1])
    cached_masks = np.asarray(seq_dataset.arrays[2])

    window_indices = np.asarray(meta.indices)
    ep_windows = np.asarray(meta.episode_ids)
    time_windows = np.asarray(meta.time_ids)
    assert window_indices.shape[0] >= batch_size

    checks = batch_size // 2
    perm = jr.permutation(jr.PRNGKey(0), batch_size)
    sample_indices = np.asarray(perm[:checks])

    for batch_idx in sample_indices:
        sample_input = inputs_np[batch_idx]
        diffs = np.max(np.abs(cached_inputs - sample_input), axis=(1, 2))
        match_idx = int(np.argmin(diffs))
        assert diffs[match_idx] < 1e-6, 'could not align batch element with dataset window'

        episode = int(ep_windows[match_idx, 0])
        times = time_windows[match_idx]
        assert np.all(ep_windows[match_idx] == episode)
        assert np.all(np.diff(times) == 1)
        assert times[-1] + 1 < ds.S_episodes.polygons.shape[1]

        flat_raw = _flatten_state_slice(ds, episode, times)
        if mu_vec is None:
            expected_inputs = flat_raw
        else:
            expected_inputs = (flat_raw - mu_vec) / scale_vec

        np.testing.assert_allclose(expected_inputs, sample_input, atol=1e-5, rtol=1e-5)

        flat_mask = _flatten_mask_slice(ds, episode, times)
        np.testing.assert_allclose(flat_mask, masks_np[batch_idx], atol=1e-6, rtol=0.0)

        next_times = times + 1
        flat_next_raw = _flatten_state_slice(ds, episode, next_times)
        raw_delta = flat_next_raw - flat_raw
        if scale_vec is None:
            expected_targets = raw_delta
        else:
            expected_targets = raw_delta / scale_vec
        np.testing.assert_allclose(expected_targets, targets_np[batch_idx], atol=1e-5, rtol=1e-5)

        state_slice, mask_slice = _state_and_mask_slice(ds, episode, times)
        frames = ds.state_to_pixels(state_slice, mask_slice)
        frames_np = np.asarray(frames)

        assert frames_np.shape[0] == sequence_len
        assert frames_np.ndim == 4
        assert frames_np.dtype == np.float32
        assert np.min(frames_np) >= 0.0
        assert np.max(frames_np) <= 1.0
        assert np.sum(np.abs(np.diff(frames_np, axis=0))) > 0.0

        if ds.cfg.use_polygons:
            mask_tokens = ds.mask_to_entity_tokens(jnp.asarray(masks_np[batch_idx]))
            expected_tokens = np.asarray(ds.M_episodes.polygons)[episode, times].astype(bool)
            np.testing.assert_array_equal(np.asarray(mask_tokens), expected_tokens)

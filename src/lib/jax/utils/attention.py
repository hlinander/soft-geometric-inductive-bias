import jax.numpy as jnp
import equinox as eqx


def masked_softmax(logits: jnp.ndarray, mask: jnp.ndarray, axis: int = -1) -> jnp.ndarray:
    """Numerically stable softmax that zeros out entries masked as False."""
    mask = mask.astype(bool)
    mask_float = mask.astype(logits.dtype)
    min_value = jnp.finfo(logits.dtype).min
    masked_logits = jnp.where(mask, logits, min_value)
    max_logits = jnp.max(masked_logits, axis=axis, keepdims=True)
    max_logits = jnp.where(jnp.isfinite(max_logits), max_logits, 0.0)
    shifted = masked_logits - max_logits
    exp_shifted = jnp.exp(shifted) * mask_float
    denom = jnp.sum(exp_shifted, axis=axis, keepdims=True)
    return jnp.where(denom > 0, exp_shifted / denom, 0.0)


def block_causal_mask(num_steps: int, block_size: int) -> jnp.ndarray:
    """Build a causal mask for sequences where each timestep has a block of entities."""
    base = jnp.tril(jnp.ones((num_steps, num_steps), dtype=bool))
    return jnp.repeat(jnp.repeat(base, block_size, axis=0), block_size, axis=1)


class SinCosPositionEmbedding(eqx.Module):
    """Sine / cosine positional embedding table."""

    pe: jnp.ndarray

    def __init__(self, max_len: int, d_model: int, inv_freq: float = 100.0):
        self.pe = sinusoidal_pe(max_len, d_model, inv_freq)  # [max_len, d_model]

    def __call__(self, seq_len: int) -> jnp.ndarray:
        return self.pe[:seq_len, :]  # [seq_len, d_model]


def sinusoidal_pe(max_len: int, d_model: int, inv_freq: float = 100.0) -> jnp.ndarray:
    """[max_len, d_model] table of fixed sinusoidal positional encodings"""
    positions = jnp.arange(max_len)[:, None]  # [L, 1]

    # frequencies: 1 / inv_freq^(2i/d_model) for even dims; same scale for odd dims
    # build the "angle rates" for even dims, then interleave sin/cos
    half = d_model // 2

    # frequencies for the sin/cos pairs
    div_term = jnp.exp(-jnp.log(inv_freq) * (jnp.arange(half) / half))  # [D/2]
    angles = positions * div_term[None, :]  # [L, D/2]

    # interleave sin/cos -> [L, D] (if odd D, we’ll pad one dim)
    pe_even = jnp.sin(angles)
    pe_odd = jnp.cos(angles)
    pe = jnp.concatenate([pe_even, pe_odd], axis=-1)  # [L, 2 * (D/2)] == [L, D] when D even

    # If d_model is odd, pad one column at the end.
    if d_model % 2 == 1:
        pe = jnp.pad(pe, ((0, 0), (0, 1)))

    return pe

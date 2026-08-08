import jax
from jax import numpy as jnp, random as jr
import equinox as eqx
from dataclasses import dataclass
from typing import List, Literal

from lib.jax.clifford.clifford import (
    DataSpec,
)
from lib.jax.utils.attention import (
    masked_softmax,
    block_causal_mask,
    SinCosPositionEmbedding,
)


class Attention(eqx.Module):
    q: eqx.Module
    k: eqx.Module
    v: eqx.Module
    out: eqx.Module
    embed_d: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)

    def __init__(self, key: jr.PRNGKey, embed_d: int, num_heads: int):
        keys = jr.split(key, 4)
        self.q = eqx.nn.Linear(embed_d, num_heads * embed_d, key=keys[0])
        self.k = eqx.nn.Linear(embed_d, num_heads * embed_d, key=keys[1])
        self.v = eqx.nn.Linear(embed_d, num_heads * embed_d, key=keys[2])
        self.out = eqx.nn.Linear(num_heads * embed_d, embed_d, key=keys[3])
        self.embed_d = embed_d
        self.num_heads = num_heads

    def __call__(self, x, attn_mask=None, active=None):
        """
        Self attention

        Args:
            x: jnp.Array of shape (batch, num_tokens, channels)
        """
        assert x.shape[-1] == self.embed_d
        q = jax.vmap(jax.vmap(self.q))(x)
        k = jax.vmap(jax.vmap(self.k))(x)
        v = jax.vmap(jax.vmap(self.v))(x)

        B, S, D = q.shape
        # (batch, num_tokens, num_heads, channels_per_head)
        q = q.reshape(B, S, self.num_heads, self.embed_d)
        k = k.reshape(B, S, self.num_heads, self.embed_d)
        v = v.reshape(B, S, self.num_heads, self.embed_d)

        # move heads next to batch for attention computation
        q = jnp.transpose(q, (0, 2, 1, 3))  # (B, H, S, D)
        k = jnp.transpose(k, (0, 2, 1, 3))
        v = jnp.transpose(v, (0, 2, 1, 3))

        # compute scaled dot-product attention logits
        logits = jnp.einsum('bhsd,bhtd->bhst', q, k) / jnp.sqrt(self.embed_d)

        # default to fully connected mask of (S, S) where S = (T * N_entities)
        if attn_mask is None:
            base_mask = jnp.ones((S, S), dtype=bool)
        else:
            base_mask = jnp.asarray(attn_mask, dtype=bool)

        base_mask = jnp.broadcast_to(base_mask, (B, S, S))

        if active is None:
            active_tokens = None
        else:
            active_tokens = jnp.asarray(active, dtype=bool)

        if active_tokens is not None:
            # Prevent queries or keys from inactive tokens from contributing to the softmax.
            base_mask = base_mask & active_tokens[:, :, None] & active_tokens[:, None, :]

        attn_mask_expanded = base_mask[:, None, :, :]
        softmax = masked_softmax(logits, attn_mask_expanded, axis=-1)

        out = jnp.einsum('bhst,bhtd->bhsd', softmax, v)
        out = jnp.transpose(out, (0, 2, 1, 3))
        out = jnp.reshape(out, shape=(B, S, self.num_heads * self.embed_d))
        out = jax.vmap(jax.vmap(self.out))(out)

        if active_tokens is not None:
            out = jnp.where(active_tokens[..., None], out, 0.0)

        return out


class TransformerMLP(eqx.Module):
    """ """

    cl_in: eqx.Module
    mlps: List[eqx.Module]

    def __init__(self, dim_in, widths: List[int], *, key: jr.PRNGKey):
        # Split keys for all layers
        keys = jr.split(key, 2 + len(widths) - 1)

        # Input layer
        self.cl_in = eqx.nn.Linear(dim_in, widths[0], key=keys[0])

        # Hidden layers
        in_out = list(zip(widths[:-1], widths[1:]))
        self.mlps = [
            eqx.nn.Linear(in_dim, out_dim, key=k)
            for (in_dim, out_dim), k in zip(in_out, keys[1:-1])
        ]

    def __call__(self, x: jax.Array) -> jax.Array:
        """
        Forward pass for the CliffordMLP.

        Args:
            x: (..., dim_in)

        Returns:
            (..., widths[-1])

        """
        y = self.cl_in(x)
        y = jax.nn.gelu(y)
        for cl in self.mlps:
            y = cl(y)

        return y


class TransformerBlock(eqx.Module):
    mha: Attention
    mlp: TransformerMLP
    norm1: eqx.Module
    norm2: eqx.Module

    def __init__(self, embed_d, num_heads, key: jr.PRNGKey):
        keys = jr.split(key, 2)
        self.mha = Attention(keys[0], embed_d, num_heads)
        self.mlp = TransformerMLP(embed_d, [embed_d, embed_d], key=keys[1])
        self.norm1 = eqx.nn.LayerNorm(embed_d)
        self.norm2 = eqx.nn.LayerNorm(embed_d)

    def __call__(self, x, attn_mask=None, active=None):
        skip = x
        y = self.mha(x, attn_mask=attn_mask, active=active)
        y = y + skip
        if active is not None:
            y = jnp.where(active[..., None], y, 0.0)
        y = jax.vmap(jax.vmap(self.norm1))(y)
        skip = y
        y = jax.vmap(jax.vmap(self.mlp))(y)
        y = y + skip
        if active is not None:
            y = jnp.where(active[..., None], y, 0.0)
        y = jax.vmap(jax.vmap(self.norm2))(y)
        if active is not None:
            y = jnp.where(active[..., None], y, 0.0)
        return y


class Transformer(eqx.Module):
    blocks: List[eqx.Module]

    def __init__(
        self,
        num_blocks,
        num_heads,
        dim_in,
        hidden_channels,
        key: jr.PRNGKey,
    ):
        keys = jr.split(key, 2 + num_blocks)
        self.blocks = [TransformerBlock(hidden_channels, num_heads, key=key) for key in keys[2:]]

    def __call__(self, x, attn_mask=None, active=None):
        y = x
        for block in self.blocks:
            y = block(y, attn_mask=attn_mask, active=active)
        return y


class Embed(eqx.Module):
    embed_polygons: eqx.Module | None
    embed_circles: eqx.Module | None
    embed_joints: eqx.Module | None
    embed_thrusters: eqx.Module | None
    shape_info: object = eqx.field(static=True)
    embed_d: int = eqx.field(static=True)

    def __init__(self, shape_info, embed_d, *, key=jr.PRNGKey):
        self.shape_info = shape_info
        self.embed_d = embed_d
        keys = iter(jr.split(key, 4))
        nJ = shape_info.get('nJ', 0)
        Dj = shape_info.get('Dj', 0)
        nT = shape_info.get('nT', 0)
        Dt = shape_info.get('Dt', 0)
        self.embed_polygons = (
            TransformerMLP(shape_info['Dp'], widths=[embed_d, embed_d], key=next(keys))
            if shape_info['nP'] > 0
            else None
        )
        self.embed_circles = (
            TransformerMLP(shape_info['Dc'], widths=[embed_d, embed_d], key=next(keys))
            if shape_info['nC'] > 0
            else None
        )
        self.embed_joints = (
            TransformerMLP(Dj, widths=[embed_d, embed_d], key=next(keys)) if nJ > 0 else None
        )
        self.embed_thrusters = (
            TransformerMLP(Dt, widths=[embed_d, embed_d], key=next(keys)) if nT > 0 else None
        )

    def __call__(self, x):
        B, C = x.shape
        expected = (
            self.shape_info['nP'] * self.shape_info['Dp']
            + self.shape_info['nC'] * self.shape_info['Dc']
            + self.shape_info.get('nJ', 0) * self.shape_info.get('Dj', 0)
            + self.shape_info.get('nT', 0) * self.shape_info.get('Dt', 0)
        )
        assert C == expected

        tokens = []
        cursor = 0

        def _take(block_count, block_dim):
            nonlocal cursor
            span = block_count * block_dim
            block = x[:, cursor : cursor + span]
            cursor += span
            return block.reshape(B * block_count, block_dim) if block_count > 0 else None

        polygons = _take(self.shape_info['nP'], self.shape_info['Dp'])
        circles = _take(self.shape_info['nC'], self.shape_info['Dc'])
        joints = _take(self.shape_info.get('nJ', 0), self.shape_info.get('Dj', 0))
        thrusters = _take(self.shape_info.get('nT', 0), self.shape_info.get('Dt', 0))

        if polygons is not None and self.embed_polygons is not None:
            embedded_polygons = jax.vmap(self.embed_polygons)(polygons)
            tokens.append(embedded_polygons.reshape(B, self.shape_info['nP'], self.embed_d))
        if circles is not None and self.embed_circles is not None:
            embedded_circles = jax.vmap(self.embed_circles)(circles)
            tokens.append(embedded_circles.reshape(B, self.shape_info['nC'], self.embed_d))
        if joints is not None and self.embed_joints is not None:
            embedded_joints = jax.vmap(self.embed_joints)(joints)
            tokens.append(embedded_joints.reshape(B, self.shape_info.get('nJ', 0), self.embed_d))
        if thrusters is not None and self.embed_thrusters is not None:
            embedded_thrusters = jax.vmap(self.embed_thrusters)(thrusters)
            tokens.append(embedded_thrusters.reshape(B, self.shape_info.get('nT', 0), self.embed_d))

        if not tokens:
            return jnp.zeros((B, 0, self.embed_d), dtype=x.dtype)

        return jnp.concatenate(tokens, axis=1)


class Debed(eqx.Module):
    debed_polygons: eqx.Module | None
    debed_circles: eqx.Module | None
    debed_joints: eqx.Module | None
    debed_thrusters: eqx.Module | None
    shape_info: object = eqx.field(static=True)
    embed_d: int = eqx.field(static=True)

    def __init__(self, shape_info, embed_d, *, key=jr.PRNGKey):
        self.shape_info = shape_info
        self.embed_d = embed_d
        nP = shape_info.get('nP', 0)
        nC = shape_info.get('nC', 0)
        nJ = shape_info.get('nJ', 0)
        nT = shape_info.get('nT', 0)
        Dp = shape_info.get('Dp', 0)
        Dc = shape_info.get('Dc', 0)
        Dj = shape_info.get('Dj', 0)
        Dt = shape_info.get('Dt', 0)

        keys = iter(jr.split(key, 4))
        self.debed_polygons = (
            TransformerMLP(embed_d, widths=[embed_d, Dp], key=next(keys)) if nP > 0 else None
        )
        self.debed_circles = (
            TransformerMLP(embed_d, widths=[embed_d, Dc], key=next(keys)) if nC > 0 else None
        )
        self.debed_joints = (
            TransformerMLP(embed_d, widths=[embed_d, Dj], key=next(keys)) if nJ > 0 else None
        )
        self.debed_thrusters = (
            TransformerMLP(embed_d, widths=[embed_d, Dt], key=next(keys)) if nT > 0 else None
        )

    def __call__(self, x):
        B, S, C = x.shape
        assert C == self.embed_d

        features = []
        cursor = 0

        def _take(count):
            nonlocal cursor
            block = x[:, cursor : cursor + count]
            cursor += count
            return block

        if self.shape_info['nP'] > 0 and self.debed_polygons is not None:
            block = _take(self.shape_info['nP'])
            debedded = jax.vmap(jax.vmap(self.debed_polygons))(block)
            features.append(debedded.reshape(B, self.shape_info['nP'] * self.shape_info['Dp']))
        else:
            cursor += self.shape_info['nP']

        if self.shape_info['nC'] > 0 and self.debed_circles is not None:
            block = _take(self.shape_info['nC'])
            debedded = jax.vmap(jax.vmap(self.debed_circles))(block)
            features.append(debedded.reshape(B, self.shape_info['nC'] * self.shape_info['Dc']))
        else:
            cursor += self.shape_info['nC']

        nJ = self.shape_info.get('nJ', 0)
        Dj = self.shape_info.get('Dj', 0)
        nT = self.shape_info.get('nT', 0)
        Dt = self.shape_info.get('Dt', 0)

        if nJ > 0 and self.debed_joints is not None:
            block = _take(nJ)
            debedded = jax.vmap(jax.vmap(self.debed_joints))(block)
            features.append(debedded.reshape(B, nJ * Dj))
        else:
            cursor += nJ

        if nT > 0 and self.debed_thrusters is not None:
            block = _take(nT)
            debedded = jax.vmap(jax.vmap(self.debed_thrusters))(block)
            features.append(debedded.reshape(B, nT * Dt))
        else:
            cursor += nT

        if features:
            return jnp.concatenate(features, axis=1)
        return jnp.zeros((B, 0), dtype=x.dtype)


@dataclass
class VanillaTransformerModelConfig:
    num_blocks: int
    num_heads: int
    dim_in: int
    hidden_channels: int
    max_seq_len: int
    shape_info: object
    position_embedding: Literal['learned', 'sincos'] = 'learned'
    inv_freq: float = 100.0
    NAME: str = 'VanillaTransformerModel'

    def instantiate(self, data_spec: DataSpec, key: jr.PRNGKey):
        return TransformerModel(self, data_spec, key=key)


class TransformerModel(eqx.Module):
    model: Transformer
    embed: Embed
    debed: Debed
    pos_embedding: eqx.Module
    config: VanillaTransformerModelConfig = eqx.field(static=True)

    def __init__(self, config: VanillaTransformerModelConfig, data_spec: DataSpec, key: jr.PRNGKey):
        self.config = config
        keys = jr.split(key, 4)
        if config.position_embedding == 'learned':
            self.pos_embedding = eqx.nn.Embedding(
                int(config.max_seq_len), int(config.hidden_channels), key=keys[0]
            )
        elif config.position_embedding == 'sincos':
            self.pos_embedding = SinCosPositionEmbedding(
                int(config.max_seq_len), int(config.hidden_channels), config.inv_freq
            )
        else:
            raise ValueError(f'Unsupported positional embedding type: {config.position_embedding}')
        self.embed = Embed(
            shape_info=config.shape_info, embed_d=config.hidden_channels, key=keys[1]
        )
        self.debed = Debed(
            shape_info=config.shape_info, embed_d=config.hidden_channels, key=keys[2]
        )
        self.model = Transformer(
            num_blocks=config.num_blocks,
            num_heads=config.num_heads,
            dim_in=config.dim_in,
            hidden_channels=config.hidden_channels,
            key=keys[3],
        )

    def __call__(self, batch):
        x = jnp.asarray(batch['input'])
        token_mask = batch.get('active', batch.get('mask'))

        squeeze_time = False
        if x.ndim == 2:  # case of (B, F) with trivial time, need to expand/add time dimension
            x = x[:, None, :]
            squeeze_time = True

        B, T, F = x.shape
        x_flat = x.reshape(B * T, F)
        embedded = self.embed(x_flat)
        tokens_per_step = embedded.shape[1]
        embed_dim = embedded.shape[2]
        embedded = embedded.reshape(B, T, tokens_per_step, embed_dim)

        # positional encoding of timesteps
        if self.config.position_embedding == 'learned':
            positions = jnp.arange(T, dtype=jnp.int32)
            pos_enc = jax.vmap(self.pos_embedding)(positions)
        else:
            pos_enc = self.pos_embedding(T)
        pos_enc = pos_enc.astype(embedded.dtype)
        embedded = embedded + pos_enc[None, :, None, :]

        sequence_tokens = embedded.reshape(B, T * tokens_per_step, embed_dim)

        attn_for_model = block_causal_mask(T, tokens_per_step)

        active = None
        if token_mask is not None:
            active = jnp.asarray(token_mask, dtype=bool)

        y = self.model(sequence_tokens, attn_mask=attn_for_model, active=active)
        y = y.reshape(B, T, tokens_per_step, embed_dim)
        y = y.reshape(B * T, tokens_per_step, embed_dim)
        debedded = self.debed(y)
        debedded = debedded.reshape(B, T, -1)

        if squeeze_time:
            debedded = debedded[:, 0, :]

        return dict(logits=debedded)

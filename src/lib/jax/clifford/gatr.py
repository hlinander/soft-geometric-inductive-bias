import jax
from jax import numpy as jnp, random as jr
import equinox as eqx
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import List, Callable, Dict, Tuple
import json
import math
from jax import vmap

from lib.jax.clifford.clifford import (
    CliffordAdjointLinear,
    inner_product,
    EquiLayerNorm,
    CliffordLinear,
    DataSpec,
)
from lib.jax.utils.attention import masked_softmax, block_causal_mask, SinCosPositionEmbedding


class CliffordAttention(eqx.Module):
    q: eqx.Module
    k: eqx.Module
    v: eqx.Module
    out: eqx.Module
    norm: eqx.Module
    mv_channels: int = eqx.field(static=True)
    num_heads: int = eqx.field(static=True)

    def __init__(self, key: jr.PRNGKey, mv_channels: int, num_heads: int, linear_layer: eqx.Module):
        keys = jr.split(key, 4)
        self.q = linear_layer(
            dim_in=mv_channels, dim_out=num_heads * mv_channels, act_dim=1, key=keys[0]
        )
        self.k = linear_layer(
            dim_in=mv_channels, dim_out=num_heads * mv_channels, act_dim=1, key=keys[1]
        )
        self.v = linear_layer(
            dim_in=mv_channels, dim_out=num_heads * mv_channels, act_dim=1, key=keys[2]
        )
        # TODO: default to reverse inverse, seems more stable here
        # self.q = CliffordAdjointLinear(mv_channels, num_heads * mv_channels, 1, key=keys[0], use_reverse_sandwich=True)
        # self.k = CliffordAdjointLinear(mv_channels, num_heads * mv_channels, 1, key=keys[1], use_reverse_sandwich=True)
        # self.v = CliffordAdjointLinear(mv_channels, num_heads * mv_channels, 1, key=keys[2], use_reverse_sandwich=True)
        # self.out = CliffordAdjointLinear(num_heads * mv_channels, mv_channels, 1, key=keys[3], use_reverse_sandwich=True)
        self.out = linear_layer(
            dim_in=num_heads * mv_channels, dim_out=mv_channels, act_dim=1, key=keys[3]
        )
        self.norm = EquiLayerNorm()
        self.mv_channels = mv_channels
        self.num_heads = num_heads

    def __call__(self, x, attn_mask=None, active=None):
        """
        Self attention

        Args:
            x: jnp.Array of shape (batch, num_tokens, channels, 8)
        """
        assert x.shape[-2] == self.mv_channels
        x_normed = self.norm(x)
        q = self.q(x_normed)
        k = self.k(x_normed)
        v = self.v(x_normed)

        B, S, _, MV = q.shape
        # (batch, num_tokens, num_heads * channels, mv)
        # break up and move head dimension next to batch
        q = jnp.moveaxis(q.reshape(B, S, self.num_heads, self.mv_channels, MV), 2, 1)
        k = jnp.moveaxis(k.reshape(B, S, self.num_heads, self.mv_channels, MV), 2, 1)
        v = jnp.moveaxis(v.reshape(B, S, self.num_heads, self.mv_channels, MV), 2, 1)

        # broadcast into outer product
        # q -> (batch, heads, 1, num_tokens, channels, mv)
        # k -> (batch, heads, num_tokens, 1, channels, mv)
        q_t = q[:, :, None, ...]
        k = k[:, :, :, None, ...]
        qk = inner_product(q_t, k)
        # jax.debug.print("<> = {a}", a=qk)

        # pre qk (batch, heads, num_tokens, num_tokens, channels, 1)
        # sum over mv channels
        qk = jnp.sum(qk, axis=-2)

        # squeeze singleton inner product dimension
        qk = jnp.squeeze(qk, -1)

        qk = qk / jnp.sqrt(8 * self.mv_channels)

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
        softmax = masked_softmax(qk, attn_mask_expanded, axis=3)

        # b = batch
        # h = head
        out = jnp.einsum('bhsi,bhicv->bhscv', softmax, v)
        out = jnp.moveaxis(out, 1, 2)
        out = jnp.reshape(out, shape=(B, S, self.num_heads * self.mv_channels, MV))
        out = self.out(out)
        if active_tokens is not None:
            out = jnp.where(active_tokens[:, :, None, None], out, 0.0)
        return out


class CliffordMLP(eqx.Module):
    """ """

    basis: Dict[Tuple[int, ...], int] = eqx.field(static=True)
    cl_in: CliffordLinear
    cmlps: List[CliffordLinear]
    norm: EquiLayerNorm

    def __init__(self, dim_in, widths: List[int], linear_layer=CliffordLinear, *, key: jr.PRNGKey):
        # Load clifford blade basis mapping
        with open(Path(__file__).parent.parent.parent / 'clifford_110_blades.json', 'r') as f:
            clifford_blades = json.load(f)
        self.basis = {tuple(k): i for i, k in enumerate(clifford_blades)}

        # Split keys for all layers
        keys = jr.split(key, 2 + len(widths) - 1)

        # Input layer
        self.cl_in = linear_layer(dim_in, widths[0], 1, key=keys[0])

        # Hidden layers
        in_out = list(zip(widths[:-1], widths[1:]))
        self.cmlps = [
            linear_layer(in_dim, out_dim, 1, key=k)
            for (in_dim, out_dim), k in zip(in_out, keys[1:-1])
        ]
        self.norm = EquiLayerNorm()

    def __call__(self, x: jax.Array) -> jax.Array:
        """
        Forward pass for the CliffordMLP.

        Args:
            x: (..., dim_in, 8)

        Returns:
            (..., widths[-1], 8)

        """
        x = self.norm(x)
        y = self.cl_in(x)
        for cl in self.cmlps:
            y = cl(y)

        return y


class CliffordTransformerBlock(eqx.Module):
    mha: CliffordAttention
    mlp: CliffordMLP

    def __init__(self, mv_channels, num_heads, linear_layer: eqx.Module, key: jr.PRNGKey):
        keys = jr.split(key, 2)
        self.mha = CliffordAttention(keys[0], mv_channels, num_heads, linear_layer=linear_layer)
        self.mlp = CliffordMLP(mv_channels, [mv_channels, mv_channels], linear_layer, key=keys[1])

    def __call__(self, x, attn_mask=None, active=None):
        skip = x
        y = self.mha(x, attn_mask=attn_mask, active=active)
        y = y + skip
        skip = y
        y = self.mlp(y)
        y = y + skip
        return y


class CliffordTransformer(eqx.Module):
    blocks: List[eqx.Module]
    expand_channels: eqx.Module
    project_channels: eqx.Module

    def __init__(
        self,
        num_blocks,
        num_heads,
        dim_in,
        hidden_channels,
        linear_layer: eqx.Module,
        key: jr.PRNGKey,
    ):
        keys = jr.split(key, 2 + num_blocks)
        self.expand_channels = linear_layer(dim_in, hidden_channels, 1, key=keys[0])
        self.project_channels = linear_layer(hidden_channels, dim_in, 1, key=keys[1])
        self.blocks = [
            CliffordTransformerBlock(hidden_channels, num_heads, linear_layer=linear_layer, key=key)
            for key in keys[2:]
        ]

    def __call__(self, x, attn_mask=None, active=None):
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask, active=active)
        x = self.project_channels(x)
        return x


@dataclass
class CliffordTransformerModelConfig:
    num_blocks: int
    num_heads: int
    dim_in: int
    hidden_channels: int
    max_seq_len: int
    embed: Callable
    extract: Callable
    linear_layer: eqx.Module
    inv_freq: float = 100.0
    return_mv: bool = False
    skip_extract: bool = False
    NAME: str = 'CliffordTransformerModel'

    def instantiate(self, data_spec: DataSpec, key: jr.PRNGKey):
        return CliffordTransformerModel(self, data_spec, key=key)


class CliffordTransformerModel(eqx.Module):
    model: CliffordTransformer
    config: CliffordTransformerModelConfig = eqx.field(static=True)
    basis: Dict[Tuple[int, ...], int] = eqx.field(static=True)
    pos_embedding: SinCosPositionEmbedding = eqx.field(static=True)

    def __init__(
        self, config: CliffordTransformerModelConfig, data_spec: DataSpec, key: jr.PRNGKey
    ):
        self.config = config
        self.model = CliffordTransformer(
            num_blocks=config.num_blocks,
            num_heads=config.num_heads,
            dim_in=config.dim_in,
            hidden_channels=config.hidden_channels,
            linear_layer=config.linear_layer,
            key=key,
        )
        # Load clifford blade basis mapping
        with open(Path(__file__).parent.parent.parent / 'clifford_110_blades.json', 'r') as f:
            clifford_blades = json.load(f)
        self.basis = {tuple(k): i for i, k in enumerate(clifford_blades)}
        self.pos_embedding = SinCosPositionEmbedding(
            config.max_seq_len, config.hidden_channels, config.inv_freq
        )  # (T, num_hidden_mv_channels)

    def __call__(self, batch):
        x = jnp.asarray(batch['input'])
        active = batch.get('active')

        B, T = x.shape[0], x.shape[1]
        x_flat = x.reshape(B * T, -1)

        # (batch, tokens, mv_channels, 8)
        mv_tokens = jnp.asarray(self.config.embed(x_flat, self.basis))

        tokens_per_step, mv_channels, mv_width = mv_tokens.shape[1:]
        mv_tokens = mv_tokens.reshape(B, T, tokens_per_step, mv_channels, mv_width)

        sequence_tokens = mv_tokens.reshape(B, T * tokens_per_step, mv_channels, mv_width)
        expanded_seq_tokens = self.model.expand_channels(
            sequence_tokens
        )  # (B, T * tokens_per_step, hidden_channels, mv_width)
        expanded_seq_tokens_T_tokens = expanded_seq_tokens.reshape(
            B, T, tokens_per_step, self.config.hidden_channels, mv_width
        )
        # apply positional embedding along the sequence axis
        blade_idx_to_embed = self.basis[()]  # add to scalar part
        pos_embed = self.pos_embedding(T)  # (T, hidden_channels)
        expanded_seq_tokens_T_tokens = expanded_seq_tokens_T_tokens.at[..., blade_idx_to_embed].add(
            pos_embed[None, :, None, :]  # expand to (1, T, 1, hidden_channels)
        )
        expanded_seq_tokens = expanded_seq_tokens_T_tokens.reshape(
            B, T * tokens_per_step, self.config.hidden_channels, mv_width
        )

        attn_mask = block_causal_mask(T, tokens_per_step)

        active_tokens = None
        if active is not None:
            active_tokens = jnp.asarray(active, dtype=bool)

        mv_out = self.model(expanded_seq_tokens, attn_mask=attn_mask, active=active_tokens)
        mv_out = mv_out.reshape(B, T, tokens_per_step, mv_channels, mv_width)
        mv_out_flat = mv_out.reshape(B * T, tokens_per_step, mv_channels, mv_width)

        out = {}
        if self.config.return_mv:
            out['mv_logits'] = mv_out
        if not self.config.skip_extract:
            y_flat = self.config.extract(mv_out_flat, self.basis)
            y = y_flat.reshape(B, T, -1)
            out['logits'] = y
            out['predictions'] = y

        return out

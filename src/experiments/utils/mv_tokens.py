from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import jax.numpy as jnp

from .mv_projector import (
    _counts_polygon,
    _counts_circle,
    _counts_joint,
    _counts_thruster,
    KinetixConfig,
)
from .feature_select import _layout_from_env


@dataclass
class EntityTokenLayout:
    gather_idx: jnp.ndarray
    valid_mask_flat: jnp.ndarray
    valid_indices: jnp.ndarray
    total_mv: int
    mv_channels: int

    @property
    def num_entities(self) -> int:
        return int(self.gather_idx.shape[0])

    def validate_total_mv(self, total_mv: int):
        if int(total_mv) != int(self.total_mv):
            raise ValueError(
                f'EntityTokenLayout expected total_mv={self.total_mv}, but received {total_mv}. '
                'Geometry/config mismatch between tokenizer and embed function.'
            )


def build_entity_token_layout(
    *,
    shape_info: Dict[str, int],
    env_params,
    static_env_params,
    cfg: KinetixConfig,
) -> EntityTokenLayout:
    layout = _layout_from_env(env_params, static_env_params)

    entity_slices: list[tuple[int, int]] = []
    token_mv_counts: list[int] = []
    offset = 0

    def _append_entities(count: int, mv_per_entity: int):
        nonlocal offset
        if count <= 0:
            return
        for _ in range(int(count)):
            entity_slices.append((offset, mv_per_entity))
            token_mv_counts.append(mv_per_entity)
            offset += mv_per_entity

    if shape_info['nP']:
        mv_per_polygon, *_ = _counts_polygon(layout, cfg)
        _append_entities(shape_info['nP'], mv_per_polygon)
    if shape_info['nC']:
        mv_per_circle, *_ = _counts_circle(layout, cfg)
        _append_entities(shape_info['nC'], mv_per_circle)
    if shape_info['nJ']:
        mv_per_joint, *_ = _counts_joint(layout, cfg)
        _append_entities(shape_info['nJ'], mv_per_joint)
    if shape_info['nT']:
        mv_per_thruster, *_ = _counts_thruster(layout, cfg)
        _append_entities(shape_info['nT'], mv_per_thruster)

    if not token_mv_counts:
        raise ValueError('Cannot build entity token layout when no entities are present.')

    mv_channels = max(token_mv_counts)
    sentinel = offset
    gather_idx = jnp.full((len(entity_slices), mv_channels), sentinel, dtype=jnp.int32)
    for ent_idx, (start, span) in enumerate(entity_slices):
        gather_idx = gather_idx.at[ent_idx, :span].set(
            jnp.arange(start, start + span, dtype=jnp.int32)
        )

    gather_idx_flat = gather_idx.reshape(-1)
    valid_mask_flat = gather_idx_flat < sentinel
    valid_indices = gather_idx_flat[valid_mask_flat]

    return EntityTokenLayout(
        gather_idx=gather_idx,
        valid_mask_flat=valid_mask_flat,
        valid_indices=valid_indices,
        total_mv=sentinel,
        mv_channels=mv_channels,
    )


def entity_tokens_from_flat(mv_flat: jnp.ndarray, layout: EntityTokenLayout) -> jnp.ndarray:
    zeros = jnp.zeros((mv_flat.shape[0], 1, mv_flat.shape[2]), dtype=mv_flat.dtype)
    mv_aug = jnp.concatenate([mv_flat, zeros], axis=1)
    return jnp.take(mv_aug, layout.gather_idx, axis=1)


def entity_tokens_to_flat(tokens: jnp.ndarray, layout: EntityTokenLayout) -> jnp.ndarray:
    tokens_flat = tokens.reshape(tokens.shape[0], -1, tokens.shape[-1])
    valid_tokens = tokens_flat[:, layout.valid_mask_flat, :]
    mv_flat = jnp.zeros((tokens.shape[0], layout.total_mv, tokens.shape[-1]), dtype=tokens.dtype)
    mv_flat = mv_flat.at[:, layout.valid_indices, :].set(valid_tokens)
    return mv_flat


__all__ = [
    'EntityTokenLayout',
    'build_entity_token_layout',
    'entity_tokens_from_flat',
    'entity_tokens_to_flat',
]

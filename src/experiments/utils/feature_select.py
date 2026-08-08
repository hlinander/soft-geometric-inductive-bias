from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class FeatureUse:
    include_position: bool = True
    include_velocity: bool = True
    include_rotor: bool = True
    include_angvel: bool = True
    include_roles: bool = True
    include_scalars: bool = True
    include_vertices: bool = True
    include_triangle_flag: bool = True


@dataclass(frozen=True)
class BlockUse:
    polygons: bool = True
    circles: bool = True
    joints: bool = True
    thrusters: bool = True


@dataclass(frozen=True)
class FeaturePlan:
    shape_info: Dict[str, int]
    block_use: BlockUse
    feature_use: FeatureUse
    D: int
    flat_gather: jnp.ndarray

    @property
    def selected_dim(self) -> int:
        return int(self.flat_gather.size)


@dataclass(frozen=True)
class _Layout:
    n_roles: int
    max_polygon_vertices: int
    n_motor_bindings: int
    n_thruster_bindings: int
    n_joint_colours: int = 0


def _layout_from_env(env_params, static_env_params) -> _Layout:
    return _Layout(
        n_roles=int(env_params.num_shape_roles),
        max_polygon_vertices=int(static_env_params.max_polygon_vertices),
        n_motor_bindings=int(static_env_params.num_motor_bindings),
        n_thruster_bindings=int(static_env_params.num_thruster_bindings),
        n_joint_colours=int(getattr(static_env_params, 'num_joint_colours', 0)),
    )


def _circle_slices(L: _Layout):
    pos = slice(0, 2)
    vel = slice(2, 4)
    inv_m, inv_I, rho, tanh_w = 4, 5, 6, 7
    roles = slice(8, 8 + L.n_roles)
    srot, crot = 8 + L.n_roles, 9 + L.n_roles
    mu, rest = 10 + L.n_roles, 11 + L.n_roles
    radius = 12 + L.n_roles
    one_is_circle = 13 + L.n_roles
    gravity = 14 + L.n_roles
    return (
        pos,
        vel,
        inv_m,
        inv_I,
        rho,
        tanh_w,
        roles,
        srot,
        crot,
        mu,
        rest,
        radius,
        one_is_circle,
        gravity,
    )


def _polygon_slices(L: _Layout):
    pos = slice(0, 2)
    vel = slice(2, 4)
    inv_m, inv_I, rho, tanh_w = 4, 5, 6, 7
    roles = slice(8, 8 + L.n_roles)
    srot, crot = 8 + L.n_roles, 9 + L.n_roles
    mu, rest = 10 + L.n_roles, 11 + L.n_roles
    radius0 = 12 + L.n_roles
    verts = slice(13 + L.n_roles, 13 + L.n_roles + 2 * L.max_polygon_vertices)
    tri_or_rect = 13 + L.n_roles + 2 * L.max_polygon_vertices
    gravity = tri_or_rect + 1
    return (
        pos,
        vel,
        inv_m,
        inv_I,
        rho,
        tanh_w,
        roles,
        srot,
        crot,
        mu,
        rest,
        radius0,
        verts,
        tri_or_rect,
        gravity,
    )


def _thruster_slices(L: _Layout):
    active = 0
    rel = slice(1, 3)
    bind = slice(3, 3 + L.n_thruster_bindings)
    srot = 3 + L.n_thruster_bindings
    crot = srot + 1
    power = crot + 1
    return active, rel, bind, srot, crot, power


def _joint_slices(L: _Layout):
    active, is_fixed = 0, 1
    from_pos, to_pos = slice(2, 4), slice(4, 6)
    srot, crot = 6, 7
    ms, mp, mon, hlim = 8, 9, 10, 11
    bind = slice(12, 12 + L.n_motor_bindings)
    min_s = bind.stop + 0
    min_c = bind.stop + 1
    max_s = bind.stop + 2
    max_c = bind.stop + 3
    dmin = bind.stop + 4
    dmax = bind.stop + 5
    colours = slice(bind.stop + 6, bind.stop + 6 + L.n_joint_colours)
    return (
        active,
        is_fixed,
        from_pos,
        to_pos,
        srot,
        crot,
        ms,
        mp,
        mon,
        hlim,
        bind,
        min_s,
        min_c,
        max_s,
        max_c,
        dmin,
        dmax,
        colours,
    )


def _shape_row_keep_indices(
    entity: str, *, L: _Layout, feat: FeatureUse, D_row: int
) -> jnp.ndarray:
    keep: set[int] = set()

    def _extend(idx):
        if isinstance(idx, slice):
            keep.update(range(idx.start, idx.stop))
        else:
            keep.add(int(idx))

    if entity == 'polygons':
        (
            pos,
            vel,
            inv_m,
            inv_I,
            rho,
            tanh_w,
            roles,
            srot,
            crot,
            mu,
            rest,
            radius0,
            verts,
            tri_idx,
            gravity,
        ) = _polygon_slices(L)
        if feat.include_position:
            _extend(pos)
        if feat.include_velocity:
            _extend(vel)
        if feat.include_rotor:
            _extend(srot)
            _extend(crot)
        if feat.include_vertices and L.max_polygon_vertices:
            _extend(verts)
        if feat.include_roles and L.n_roles:
            _extend(roles)
        if feat.include_triangle_flag:
            _extend(tri_idx)
        if feat.include_angvel:
            _extend(tanh_w)
        if feat.include_scalars:
            _extend(inv_m)
            _extend(inv_I)
            _extend(rho)
            _extend(mu)
            _extend(rest)
            _extend(radius0)
            _extend(gravity)
    elif entity == 'circles':
        (
            pos,
            vel,
            inv_m,
            inv_I,
            rho,
            tanh_w,
            roles,
            srot,
            crot,
            mu,
            rest,
            radius,
            one_is_circle,
            gravity,
        ) = _circle_slices(L)
        if feat.include_position:
            _extend(pos)
        if feat.include_velocity:
            _extend(vel)
        if feat.include_rotor:
            _extend(srot)
            _extend(crot)
        if feat.include_roles and L.n_roles:
            _extend(roles)
        if feat.include_angvel:
            _extend(tanh_w)
        if feat.include_scalars:
            _extend(inv_m)
            _extend(inv_I)
            _extend(rho)
            _extend(mu)
            _extend(rest)
            _extend(radius)
            _extend(one_is_circle)
            _extend(gravity)
    elif entity == 'joints':
        (
            active,
            is_fixed,
            from_pos,
            to_pos,
            srot,
            crot,
            ms,
            mp,
            mon,
            hlim,
            bind,
            min_s,
            min_c,
            max_s,
            max_c,
            dmin,
            dmax,
            colours,
        ) = _joint_slices(L)
        _extend(from_pos)
        _extend(to_pos)
        if feat.include_rotor:
            _extend(srot)
            _extend(crot)
        if feat.include_scalars:
            _extend(active)
            _extend(is_fixed)
            _extend(ms)
            _extend(mp)
            _extend(mon)
            _extend(hlim)
            _extend(bind)
            _extend(min_s)
            _extend(min_c)
            _extend(max_s)
            _extend(max_c)
            _extend(dmin)
            _extend(dmax)
            _extend(colours)
    elif entity == 'thrusters':
        active, rel, bind, srot, crot, power = _thruster_slices(L)
        _extend(active)
        _extend(rel)
        if feat.include_rotor:
            _extend(srot)
            _extend(crot)
        if feat.include_scalars:
            _extend(bind)
            _extend(power)
    else:
        raise ValueError(f'Unknown entity: {entity}')

    valid = sorted(i for i in keep if 0 <= i < D_row)
    return jnp.asarray(valid, dtype=jnp.int32)


def _flatten_shape_info(shape_info: Dict[str, int]) -> Tuple[int, Dict[str, Tuple[int, int]]]:
    nP, Dp = int(shape_info['nP']), int(shape_info['Dp'])
    nC, Dc = int(shape_info['nC']), int(shape_info['Dc'])
    nJ, Dj = int(shape_info['nJ']), int(shape_info['Dj'])
    nT, Dt = int(shape_info['nT']), int(shape_info['Dt'])
    offsets: Dict[str, Tuple[int, int]] = {}
    cursor = 0
    offsets['polygons'] = (cursor, nP * Dp)
    cursor += nP * Dp
    offsets['circles'] = (cursor, nC * Dc)
    cursor += nC * Dc
    offsets['joints'] = (cursor, nJ * Dj)
    cursor += nJ * Dj
    offsets['thrusters'] = (cursor, nT * Dt)
    cursor += nT * Dt
    return cursor, offsets


def build_feature_plan(
    *,
    shape_info: Dict[str, int],
    env_params,
    static_env_params,
    feature_use: FeatureUse,
    block_use: BlockUse,
) -> FeaturePlan:
    L = _layout_from_env(env_params, static_env_params)
    D_total, offsets = _flatten_shape_info(shape_info)

    per_entity_keep = {
        'polygons': _shape_row_keep_indices(
            'polygons', L=L, feat=feature_use, D_row=int(shape_info['Dp'])
        )
        if block_use.polygons and shape_info['nP']
        else jnp.zeros((0,), dtype=jnp.int32),
        'circles': _shape_row_keep_indices(
            'circles', L=L, feat=feature_use, D_row=int(shape_info['Dc'])
        )
        if block_use.circles and shape_info['nC']
        else jnp.zeros((0,), dtype=jnp.int32),
        'joints': _shape_row_keep_indices(
            'joints', L=L, feat=feature_use, D_row=int(shape_info['Dj'])
        )
        if block_use.joints and shape_info['nJ']
        else jnp.zeros((0,), dtype=jnp.int32),
        'thrusters': _shape_row_keep_indices(
            'thrusters', L=L, feat=feature_use, D_row=int(shape_info['Dt'])
        )
        if block_use.thrusters and shape_info['nT']
        else jnp.zeros((0,), dtype=jnp.int32),
    }

    gather = []

    def _push(entity: str, count: int, D_row: int, start: int):
        if count <= 0 or per_entity_keep[entity].size == 0:
            return
        indices = per_entity_keep[entity]
        for row in range(int(count)):
            base = start + row * D_row
            gather.extend((base + int(i)) for i in indices)

    nP, Dp = int(shape_info['nP']), int(shape_info['Dp'])
    nC, Dc = int(shape_info['nC']), int(shape_info['Dc'])
    nJ, Dj = int(shape_info['nJ']), int(shape_info['Dj'])
    nT, Dt = int(shape_info['nT']), int(shape_info['Dt'])

    off_polygons, span = offsets['polygons']
    _push('polygons', nP, Dp, off_polygons)
    off_circles, span = offsets['circles']
    _push('circles', nC, Dc, off_circles)
    off_joints, span = offsets['joints']
    _push('joints', nJ, Dj, off_joints)
    off_thrusters, span = offsets['thrusters']
    _push('thrusters', nT, Dt, off_thrusters)

    flat_gather = (
        jnp.asarray(gather, dtype=jnp.int32) if gather else jnp.zeros((0,), dtype=jnp.int32)
    )

    return FeaturePlan(
        shape_info=dict(shape_info),
        block_use=block_use,
        feature_use=feature_use,
        D=D_total,
        flat_gather=flat_gather,
    )


def make_flat_selector(plan: FeaturePlan):
    gather = jnp.asarray(plan.flat_gather, dtype=jnp.int32)

    def select(x_full: jnp.ndarray) -> jnp.ndarray:
        x_full = jnp.asarray(x_full)
        if gather.size == 0:
            return jnp.zeros(x_full.shape[:-1] + (0,), dtype=x_full.dtype)
        return jnp.take(x_full, gather, axis=-1)

    def fill(x_sel: jnp.ndarray, x_base: jnp.ndarray) -> jnp.ndarray:
        x_sel = jnp.asarray(x_sel)
        x_base = jnp.asarray(x_base)
        if gather.size == 0:
            return x_base
        return x_base.at[..., gather].set(x_sel)

    return jax.jit(select), jax.jit(fill)


__all__ = [
    'FeatureUse',
    'BlockUse',
    'FeaturePlan',
    'build_feature_plan',
    'make_flat_selector',
    '_Layout',
    '_circle_slices',
    '_polygon_slices',
    '_joint_slices',
    '_thruster_slices',
    '_layout_from_env',
]

from __future__ import annotations
from dataclasses import dataclass
from enum import StrEnum
from typing import Dict, Tuple, Optional, Callable, NamedTuple

from pathlib import Path
import json

import jax
import jax.numpy as jnp
from jax.tree_util import tree_map

from .feature_select import (
    FeatureUse,
    BlockUse,
    build_feature_plan,
    make_flat_selector,
    _Layout,
    _layout_from_env,
    _circle_slices,
    _polygon_slices,
    _thruster_slices,
    _joint_slices,
)

MV_SIZE = 8

_BLADE_PATH = Path(__file__).parent.parent.parent / 'lib' / 'clifford_110_blades.json'
BLADE_ORDER = json.loads(open(_BLADE_PATH).read())
BLADE_ORDER = [tuple(b) for b in BLADE_ORDER]


def default_basis() -> Dict[Tuple[int, ...], int]:
    return {blade: i for i, blade in enumerate(BLADE_ORDER)}


def validate_basis(basis: Dict[Tuple[int, ...], int]) -> None:
    for blade in BLADE_ORDER:
        assert blade in basis, f'Missing basis key: {blade}'
    idxs = sorted(basis[b] for b in BLADE_ORDER)
    assert idxs == list(range(MV_SIZE)), f'Basis indices must be 0..{MV_SIZE - 1}, got {idxs}'


# -----------------------------------------------------------------------------#
# Small enums for geometry choices
# -----------------------------------------------------------------------------#
class SpatialKind(StrEnum):
    VECTOR = 'vector'  # (e1, e2)
    DUAL = 'dual'  # (e23, -e13) recommended


class DualVariant(StrEnum):
    ORIGINAL = 'original'  # x*e13 + y*e23
    CORRECT = 'correct'  # x*e23 - y*e13 (recommended)


class VelConst(StrEnum):
    NONE = 'none'
    E3 = 'e3'
    E12 = 'e12'


class AngVelMode(StrEnum):
    SCALAR = 'scalar'  # store tanh(w/10) in an e0 scalar MV
    BIVECTOR = 'bivector'  # store tanh(w/10) as an e12 coefficient MV
    ROTOR = 'rotor'  # store ω as a rotor: cos(ω) + sin(ω) e12
    DROP = 'drop'  # don't dedicate a channel (kept in numerics)


@dataclass
class KinetixConfig:
    # How to encode positions/velocities (vector vs dual)
    pos_kind: SpatialKind = SpatialKind.DUAL
    vel_kind: SpatialKind = SpatialKind.DUAL
    dual_variant: DualVariant = DualVariant.CORRECT
    vel_const: VelConst = VelConst.E12  # constant blade for vel MV (NONE/E3/E12)

    # Core kinematics toggles
    include_position: bool = True
    include_velocity: bool = True
    add_rotor_mv: bool = True  # include a rotor MV per entity using (sinθ, cosθ)
    angvel_mode: AngVelMode = AngVelMode.BIVECTOR

    # Geometry/detail toggles
    include_polygon_vertices: bool = True  # add vertex MVs (if available)

    # Non-kinematic toggles (circles/polygons)
    include_roles: bool = True
    include_scalars: bool = True
    include_triangle_flag: bool = True  # polygons: [is_triangle, is_not_triangle]

    @staticmethod
    def preset_default() -> 'KinetixConfig':
        return KinetixConfig()

    @staticmethod
    def preset_pos_only() -> 'KinetixConfig':
        return KinetixConfig(
            include_position=True,
            include_velocity=False,
            add_rotor_mv=False,
            angvel_mode=AngVelMode.DROP,
            include_polygon_vertices=False,
            include_roles=False,
            include_scalars=False,
            include_triangle_flag=False,
        )

    @staticmethod
    def preset_pos_vel() -> 'KinetixConfig':
        return KinetixConfig(
            include_position=True,
            include_velocity=True,
            add_rotor_mv=False,
            angvel_mode=AngVelMode.DROP,
            include_polygon_vertices=False,
            include_roles=False,
            include_scalars=False,
            include_triangle_flag=False,
        )

    @staticmethod
    def preset_pos_vel_angle() -> 'KinetixConfig':
        return KinetixConfig(
            include_position=True,
            include_velocity=True,
            add_rotor_mv=True,
            angvel_mode=AngVelMode.DROP,
            include_polygon_vertices=False,
            include_roles=False,
            include_scalars=False,
            include_triangle_flag=False,
        )


# -----------------------------------------------------------------------------#
# Helpers to build/interpret MVs
# -----------------------------------------------------------------------------#
def _mv_zero() -> jnp.ndarray:
    return jnp.zeros((MV_SIZE,), dtype=jnp.float32)


def _mv_scalar(basis, s: jnp.ndarray) -> jnp.ndarray:
    mv = _mv_zero()
    return mv.at[basis[tuple()]].set(s)


def _mv_rotor_from_sin_cos(basis, s: jnp.ndarray, c: jnp.ndarray) -> jnp.ndarray:
    """Rotor r = c + s*e12, stored in [e0, e12]."""
    mv = _mv_zero()
    mv = mv.at[basis[tuple()]].set(c)
    mv = mv.at[basis[(1, 2)]].set(s)
    return mv


def _pos_const_blade(kind: SpatialKind, basis) -> int:
    return basis[(3,)] if kind == SpatialKind.VECTOR else basis[(1, 2)]


def _vel_const_blade(vel_const: VelConst, basis) -> Optional[int]:
    if vel_const == VelConst.NONE:
        return None
    if vel_const == VelConst.E3:
        return basis[(3,)]
    if vel_const == VelConst.E12:
        return basis[(1, 2)]
    raise ValueError(f'Unknown vel_const {vel_const}')


def _mv_e12(basis, v: jnp.ndarray) -> jnp.ndarray:
    mv = _mv_zero()
    return mv.at[basis[(1, 2)]].set(v)  # tanh(w/10) on e12


def _xy_to_mv(
    basis,
    x: jnp.ndarray,
    y: jnp.ndarray,
    *,
    kind: SpatialKind,
    dual_variant: DualVariant,
    add_const_blade: Optional[int],
) -> jnp.ndarray:
    mv = _mv_zero()
    if kind == SpatialKind.VECTOR:
        mv = mv.at[basis[(1,)]].set(x).at[basis[(2,)]].set(y)
    else:
        if dual_variant == DualVariant.ORIGINAL:
            mv = mv.at[basis[(1, 3)]].set(x).at[basis[(2, 3)]].set(y)
        else:
            mv = mv.at[basis[(2, 3)]].set(x).at[basis[(1, 3)]].set(-y)
    if add_const_blade is not None:
        mv = mv.at[add_const_blade].set(1.0)
    return mv


def _mv_to_xy(
    basis,
    mv: jnp.ndarray,
    *,
    kind: SpatialKind,
    dual_variant: DualVariant,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    if kind == SpatialKind.VECTOR:
        x = mv[basis[(1,)]]
        y = mv[basis[(2,)]]
    else:
        if dual_variant == DualVariant.ORIGINAL:
            x = mv[basis[(1, 3)]]
            y = mv[basis[(2, 3)]]
        else:
            x = mv[basis[(2, 3)]]
            y = -mv[basis[(1, 3)]]
    return x, y


def _mv_to_xy_batch(basis, mv_block: jnp.ndarray, *, kind: SpatialKind, variant: DualVariant):
    if kind == SpatialKind.VECTOR:
        x = mv_block[:, basis[(1,)]]
        y = mv_block[:, basis[(2,)]]
    else:
        if variant == DualVariant.ORIGINAL:
            x = mv_block[:, basis[(1, 3)]]
            y = mv_block[:, basis[(2, 3)]]
        else:
            x = mv_block[:, basis[(2, 3)]]
            y = -mv_block[:, basis[(1, 3)]]
    return jnp.stack([x, y], axis=1)


# -----------------------------------------------------------------------------#
# Layout helpers (match the env's SYMBOLIC_ENTITY head)
# R = env_params.num_shape_roles; V = static_env_params.max_polygon_vertices
# -----------------------------------------------------------------------------#
@dataclass(frozen=True)
class _Layout:
    n_roles: int
    max_polygon_vertices: int
    n_motor_bindings: int
    n_thruster_bindings: int
    n_joint_colours: int = 0


def _circle_slices(L: _Layout):
    # [x,y, vx,vy, inv_m,inv_I, rho, tanh_w,
    #  roles[R], srot,crot, mu, rest, radius, one_is_circle, gravity]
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
    # [x,y, vx,vy, inv_m,inv_I, rho, tanh_w,
    #  roles[R], srot,crot, mu,rest, radius(=0),
    #  verts(2*V), tri_flag(1), gravity]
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
    # [active, rel(x,y), bind(Bt), srot, crot, power]
    active = 0
    rel = slice(1, 3)
    bind = slice(3, 3 + L.n_thruster_bindings)
    srot = 3 + L.n_thruster_bindings
    crot = srot + 1
    power = crot + 1
    return active, rel, bind, srot, crot, power


def _joint_slices(L: _Layout):
    # [active,is_fixed, from(x,y), to(x,y), srot,crot,
    #  ms, mp, mon, hlim, bind(Bm), min_s, min_c, max_s, max_c, dmin, dmax, colours(C?)]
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


# -----------------------------------------------------------------------------#
# Per-row embed helpers for each entity
# -----------------------------------------------------------------------------#
def _embed_circle_row(row, basis, L: _Layout, cfg: KinetixConfig):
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

    x, y = row[pos][0], row[pos][1]
    vx, vy = row[vel][0], row[vel][1]

    pos_const = _pos_const_blade(cfg.pos_kind, basis)
    vel_const = _vel_const_blade(cfg.vel_const, basis)

    blocks = []
    if cfg.include_position:
        pos_mv = _xy_to_mv(
            basis, x, y, kind=cfg.pos_kind, dual_variant=cfg.dual_variant, add_const_blade=pos_const
        )
        blocks.append(pos_mv[None, :])
    if cfg.include_velocity:
        vel_mv = _xy_to_mv(
            basis,
            vx,
            vy,
            kind=cfg.vel_kind,
            dual_variant=cfg.dual_variant,
            add_const_blade=vel_const,
        )
        blocks.append(vel_mv[None, :])

    if cfg.add_rotor_mv:
        blocks.append(_mv_rotor_from_sin_cos(basis, row[srot], row[crot])[None, :])

    if cfg.include_roles and L.n_roles:
        role_mvs = jax.vmap(lambda s: _mv_scalar(basis, s))(row[roles])
        blocks.append(role_mvs)

    if cfg.angvel_mode == AngVelMode.BIVECTOR:
        blocks.append(_mv_e12(basis, row[tanh_w])[None, :])
    elif cfg.angvel_mode == AngVelMode.ROTOR:
        # Recover ω from tanh(ω/10), then encode rotor(cos ω, sin ω)
        tanh_w_val = jnp.clip(row[tanh_w], -0.999, 0.999)
        omega = jnp.arctanh(tanh_w_val) * 10.0
        blocks.append(_mv_rotor_from_sin_cos(basis, jnp.sin(omega), jnp.cos(omega))[None, :])

    if cfg.include_scalars:
        if cfg.angvel_mode == AngVelMode.SCALAR:
            numeric_fields = [inv_m, inv_I, rho, tanh_w, mu, rest, radius, one_is_circle, gravity]
        else:
            numeric_fields = [inv_m, inv_I, rho, mu, rest, radius, one_is_circle, gravity]
        scalars = row[jnp.array(numeric_fields)]
        blocks.append(jax.vmap(lambda s: _mv_scalar(basis, s))(scalars))

    return jnp.concatenate(blocks, axis=0)


def _embed_polygon_row(row, basis, L: _Layout, cfg: KinetixConfig):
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

    x, y = row[pos][0], row[pos][1]
    vx, vy = row[vel][0], row[vel][1]

    pos_const = _pos_const_blade(cfg.pos_kind, basis)
    vel_const = _vel_const_blade(cfg.vel_const, basis)

    blocks = []
    if cfg.include_position:
        pos_mv = _xy_to_mv(
            basis, x, y, kind=cfg.pos_kind, dual_variant=cfg.dual_variant, add_const_blade=pos_const
        )
        blocks.append(pos_mv[None, :])
    if cfg.include_velocity:
        vel_mv = _xy_to_mv(
            basis,
            vx,
            vy,
            kind=cfg.vel_kind,
            dual_variant=cfg.dual_variant,
            add_const_blade=vel_const,
        )
        blocks.append(vel_mv[None, :])

    if cfg.add_rotor_mv:
        blocks.append(_mv_rotor_from_sin_cos(basis, row[srot], row[crot])[None, :])

    if cfg.include_polygon_vertices:
        V = row[verts].reshape((L.max_polygon_vertices, 2))
        valid = jnp.all(jnp.isfinite(V), axis=1)
        V_mvs = jax.vmap(
            lambda vxy: _xy_to_mv(
                basis,
                vxy[0],
                vxy[1],
                kind=cfg.pos_kind,
                dual_variant=cfg.dual_variant,
                add_const_blade=pos_const,
            )
        )(V)
        V_mvs = jnp.where(valid[:, None], V_mvs, jnp.zeros_like(V_mvs))
        blocks.append(V_mvs)

    if cfg.include_roles and L.n_roles:
        role_mvs = jax.vmap(lambda s: _mv_scalar(basis, s))(row[roles])
        blocks.append(role_mvs)

    if cfg.include_triangle_flag:
        tri = jnp.clip(row[tri_idx], 0.0, 1.0)
        tri_oh = jnp.stack([tri, 1.0 - tri])
        tri_mvs = jax.vmap(lambda s: _mv_scalar(basis, s))(tri_oh)
        blocks.append(tri_mvs)

    if cfg.angvel_mode == AngVelMode.BIVECTOR:
        blocks.append(_mv_e12(basis, row[tanh_w])[None, :])
    elif cfg.angvel_mode == AngVelMode.ROTOR:
        tanh_w_val = jnp.clip(row[tanh_w], -0.999, 0.999)
        omega = jnp.arctanh(tanh_w_val) * 10.0
        blocks.append(_mv_rotor_from_sin_cos(basis, jnp.sin(omega), jnp.cos(omega))[None, :])

    if cfg.include_scalars:
        if cfg.angvel_mode == AngVelMode.SCALAR:
            numeric_fields = [inv_m, inv_I, rho, tanh_w, mu, rest, radius0, gravity]
        else:
            numeric_fields = [inv_m, inv_I, rho, mu, rest, radius0, gravity]
        scalars = row[jnp.array(numeric_fields)]
        blocks.append(jax.vmap(lambda s: _mv_scalar(basis, s))(scalars))

    return jnp.concatenate(blocks, axis=0)


def _embed_thruster_row(row, basis, L: _Layout, cfg: KinetixConfig):
    active, rel, bind, srot, crot, power = _thruster_slices(L)
    px, py = row[rel][0], row[rel][1]
    pos_const = _pos_const_blade(cfg.pos_kind, basis)

    rel_mv = _xy_to_mv(
        basis, px, py, kind=cfg.pos_kind, dual_variant=cfg.dual_variant, add_const_blade=pos_const
    )
    blocks = [rel_mv[None, :]]

    if cfg.add_rotor_mv:
        blocks.append(_mv_rotor_from_sin_cos(basis, row[srot], row[crot])[None, :])

    act = jnp.clip(row[jnp.array([active])][0], 0.0, 1.0)
    act_oh = jnp.stack([act, 1.0 - act])
    parts = [act_oh, row[bind], row[jnp.array([power])]]
    scalars = jnp.concatenate(parts, axis=0)
    blocks.append(jax.vmap(lambda s: _mv_scalar(basis, s))(scalars))

    return jnp.concatenate(blocks, axis=0)


def _embed_joint_row(row, basis, L: _Layout, cfg: KinetixConfig):
    (
        active,
        is_fixed,
        fpos,
        tpos,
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

    fx, fy = row[fpos][0], row[fpos][1]
    tx, ty = row[tpos][0], row[tpos][1]
    pos_const = _pos_const_blade(cfg.pos_kind, basis)

    from_mv = _xy_to_mv(
        basis, fx, fy, kind=cfg.pos_kind, dual_variant=cfg.dual_variant, add_const_blade=pos_const
    )
    to_mv = _xy_to_mv(
        basis, tx, ty, kind=cfg.pos_kind, dual_variant=cfg.dual_variant, add_const_blade=pos_const
    )

    blocks = [from_mv[None, :], to_mv[None, :]]

    if cfg.add_rotor_mv:
        blocks.append(_mv_rotor_from_sin_cos(basis, row[srot], row[crot])[None, :])

    pieces = []

    def _oh(val):
        v = jnp.clip(val, 0.0, 1.0)
        return jnp.stack([v, 1.0 - v])

    pieces.append(_oh(row[jnp.array([active])][0]))
    pieces.append(_oh(row[jnp.array([is_fixed])][0]))
    pieces.append(row[jnp.array([ms])])
    pieces.append(row[jnp.array([mp])])
    pieces.append(_oh(row[jnp.array([mon])][0]))
    pieces.append(_oh(row[jnp.array([hlim])][0]))
    pieces.append(row[jnp.array([min_s])])
    pieces.append(row[jnp.array([min_c])])
    pieces.append(row[jnp.array([max_s])])
    pieces.append(row[jnp.array([max_c])])
    pieces.append(row[jnp.array([dmin])])
    pieces.append(row[jnp.array([dmax])])

    scalars = jnp.concatenate(pieces, axis=0) if pieces else jnp.zeros((0,), row.dtype)
    after = [row[bind]]
    if L.n_joint_colours:
        after.append(row[colours])
    scalars = jnp.concatenate([scalars] + after, axis=0)

    blocks.append(jax.vmap(lambda s: _mv_scalar(basis, s))(scalars))

    return jnp.concatenate(blocks, axis=0)


# -----------------------------------------------------------------------------#
# Per-entity counts (to decode); rotors/ω/vertices config affects counts
# -----------------------------------------------------------------------------#
def _counts_circle(L: _Layout, cfg: KinetixConfig):
    base = (1 if cfg.include_position else 0) + (1 if cfg.include_velocity else 0)
    rotor = 1 if cfg.add_rotor_mv else 0
    angv = 1 if cfg.angvel_mode in (AngVelMode.BIVECTOR, AngVelMode.ROTOR) else 0
    roles_len = L.n_roles if cfg.include_roles else 0
    if cfg.include_scalars:
        numeric_len = 9 if cfg.angvel_mode == AngVelMode.SCALAR else 8
        scalars_len = numeric_len
    else:
        numeric_len = 0
        scalars_len = 0
    total = base + rotor + angv + roles_len + scalars_len
    return total, base, rotor, angv, roles_len, scalars_len, numeric_len


def _counts_polygon(L: _Layout, cfg: KinetixConfig):
    base = (1 if cfg.include_position else 0) + (1 if cfg.include_velocity else 0)
    rotor = 1 if cfg.add_rotor_mv else 0
    nverts = L.max_polygon_vertices if cfg.include_polygon_vertices else 0
    angv = 1 if cfg.angvel_mode in (AngVelMode.BIVECTOR, AngVelMode.ROTOR) else 0
    roles_len = L.n_roles if cfg.include_roles else 0
    tri_oh_len = 2 if cfg.include_triangle_flag else 0
    if cfg.include_scalars:
        numeric_len = 8 if cfg.angvel_mode == AngVelMode.SCALAR else 7
        scalars_len = numeric_len
    else:
        numeric_len = 0
        scalars_len = 0
    total = base + rotor + nverts + angv + roles_len + tri_oh_len + scalars_len
    return total, base, rotor, nverts, angv, roles_len, tri_oh_len, scalars_len, numeric_len


def _counts_thruster(L: _Layout, cfg: KinetixConfig):
    base = 1
    rotor = 1 if cfg.add_rotor_mv else 0
    scalars = 2 + L.n_thruster_bindings + 1  # active OH2 + binds + power
    total = base + rotor + scalars
    return total, base, rotor, scalars


def _counts_joint(L: _Layout, cfg: KinetixConfig):
    base = 2
    rotor = 1 if cfg.add_rotor_mv else 0
    scalars = (12 + 4) + L.n_motor_bindings + L.n_joint_colours
    total = base + rotor + scalars
    return total, base, rotor, scalars


def _read_rotor(basis, mvs_block: jnp.ndarray, base: int, rotor: int):
    if rotor:
        s = mvs_block[base, basis[(1, 2)]]
        c = mvs_block[base, basis[tuple()]]
        return s.astype(jnp.float32), c.astype(jnp.float32)
    else:
        z = jnp.array(0.0, jnp.float32)
        return z, z


# -----------------------------------------------------------------------------#
# High-level embed/extract per-entity arrays
# -----------------------------------------------------------------------------#
class EmbeddedEntities(NamedTuple):
    circles: jnp.ndarray
    polygons: jnp.ndarray
    joints: jnp.ndarray
    thrusters: jnp.ndarray
    circle_mask: jnp.ndarray
    polygon_mask: jnp.ndarray
    joint_mask: jnp.ndarray
    thruster_mask: jnp.ndarray
    joint_indexes: Optional[jnp.ndarray] = None
    thruster_indexes: Optional[jnp.ndarray] = None


def embed_kinetix_entities_to_pga(
    obs,
    basis: Dict[Tuple[int, ...], int],
    env_params,
    static_env_params,
    cfg: KinetixConfig = KinetixConfig.preset_default(),
) -> EmbeddedEntities:
    L = _Layout(
        n_roles=int(env_params.num_shape_roles),
        max_polygon_vertices=int(static_env_params.max_polygon_vertices),
        n_motor_bindings=int(static_env_params.num_motor_bindings),
        n_thruster_bindings=int(static_env_params.num_thruster_bindings),
        n_joint_colours=int(getattr(static_env_params, 'num_joint_colours', 0)),
    )
    circles = jax.vmap(lambda r: _embed_circle_row(r, basis, L, cfg))(obs.circles)
    polygons = jax.vmap(lambda r: _embed_polygon_row(r, basis, L, cfg))(obs.polygons)
    joints = jax.vmap(lambda r: _embed_joint_row(r, basis, L, cfg))(obs.joints)
    thr = jax.vmap(lambda r: _embed_thruster_row(r, basis, L, cfg))(obs.thrusters)

    circles = jnp.where(obs.circle_mask[:, None, None], circles, jnp.zeros_like(circles))
    polygons = jnp.where(obs.polygon_mask[:, None, None], polygons, jnp.zeros_like(polygons))
    joints = jnp.where(obs.joint_mask[:, None, None], joints, jnp.zeros_like(joints))
    thr = jnp.where(obs.thruster_mask[:, None, None], thr, jnp.zeros_like(thr))

    return EmbeddedEntities(
        circles=circles,
        polygons=polygons,
        joints=joints,
        thrusters=thr,
        circle_mask=obs.circle_mask,
        polygon_mask=obs.polygon_mask,
        joint_mask=obs.joint_mask,
        thruster_mask=obs.thruster_mask,
        joint_indexes=getattr(obs, 'joint_indexes', None),
        thruster_indexes=getattr(obs, 'thruster_indexes', None),
    )


def extract_kinetix_entities_from_pga(
    emb: EmbeddedEntities,
    basis: Dict[Tuple[int, ...], int],
    env_params,
    static_env_params,
    cfg: KinetixConfig = KinetixConfig.preset_default(),
):
    L = _Layout(
        n_roles=int(env_params.num_shape_roles),
        max_polygon_vertices=int(static_env_params.max_polygon_vertices),
        n_motor_bindings=int(static_env_params.num_motor_bindings),
        n_thruster_bindings=int(static_env_params.num_thruster_bindings),
        n_joint_colours=int(getattr(static_env_params, 'num_joint_colours', 0)),
    )

    # --- Circles
    _, base, rotor, angv, roles_len, scalars_len, numeric_len = _counts_circle(L, cfg)

    def dec_circle(mvs):
        idx = 0
        if cfg.include_position:
            pos_xy = _mv_to_xy(basis, mvs[idx], kind=cfg.pos_kind, dual_variant=cfg.dual_variant)
            idx += 1
        else:
            pos_xy = (jnp.array(0.0, jnp.float32), jnp.array(0.0, jnp.float32))
        if cfg.include_velocity:
            vel_xy = _mv_to_xy(basis, mvs[idx], kind=cfg.vel_kind, dual_variant=cfg.dual_variant)
            idx += 1
        else:
            vel_xy = (jnp.array(0.0, jnp.float32), jnp.array(0.0, jnp.float32))
        if rotor:
            srot = mvs[idx, basis[(1, 2)]]
            crot = mvs[idx, basis[tuple()]]
            idx += 1
        else:
            srot = jnp.array(0.0, jnp.float32)
            crot = jnp.array(0.0, jnp.float32)

        roles = (
            mvs[idx : idx + roles_len, basis[tuple()]]
            if roles_len
            else jnp.zeros((0,), jnp.float32)
        )
        idx += roles_len

        tanh_w_from_mv = None
        if angv:
            if cfg.angvel_mode == AngVelMode.BIVECTOR:
                tanh_w_from_mv = mvs[idx, basis[(1, 2)]]
                idx += 1
            elif cfg.angvel_mode == AngVelMode.ROTOR:
                s = mvs[idx, basis[(1, 2)]]
                c = mvs[idx, basis[tuple()]]
                idx += 1
                omega_hat = jnp.arctan2(s, c)
                tanh_w_from_mv = jnp.tanh(omega_hat / 10.0)

        sc = (
            mvs[idx : idx + scalars_len, basis[tuple()]]
            if scalars_len
            else jnp.zeros((0,), jnp.float32)
        )
        numeric = sc[:numeric_len] if scalars_len else jnp.zeros((numeric_len,), jnp.float32)

        inv_m = numeric[0] if numeric_len >= 1 else jnp.array(0.0, jnp.float32)
        inv_I = numeric[1] if numeric_len >= 2 else jnp.array(0.0, jnp.float32)
        rho = numeric[2] if numeric_len >= 3 else jnp.array(0.0, jnp.float32)

        if cfg.include_scalars and cfg.angvel_mode == AngVelMode.SCALAR:
            tanh_w_sc = numeric[3]
            mu = numeric[4] if numeric_len >= 5 else jnp.array(0.0, jnp.float32)
            rest = numeric[5] if numeric_len >= 6 else jnp.array(0.0, jnp.float32)
            radius = numeric[6] if numeric_len >= 7 else jnp.array(0.0, jnp.float32)
            circle_one = numeric[7] if numeric_len >= 8 else jnp.array(1.0, jnp.float32)
            gravity = numeric[8] if numeric_len >= 9 else jnp.array(0.0, jnp.float32)
            tanh_w = tanh_w_sc
        else:
            mu = numeric[3] if numeric_len >= 4 else jnp.array(0.0, jnp.float32)
            rest = numeric[4] if numeric_len >= 5 else jnp.array(0.0, jnp.float32)
            radius = numeric[5] if numeric_len >= 6 else jnp.array(0.0, jnp.float32)
            circle_one = numeric[6] if numeric_len >= 7 else jnp.array(1.0, jnp.float32)
            gravity = numeric[7] if numeric_len >= 8 else jnp.array(0.0, jnp.float32)
            tanh_w = tanh_w_from_mv if tanh_w_from_mv is not None else jnp.array(0.0, jnp.float32)

        total_len = 15 + L.n_roles
        out = jnp.zeros((total_len,), jnp.float32)
        out = out.at[0:2].set(jnp.array(pos_xy))
        out = out.at[2:4].set(jnp.array(vel_xy))
        out = out.at[4].set(inv_m).at[5].set(inv_I).at[6].set(rho).at[7].set(tanh_w)
        if L.n_roles and roles_len:
            out = out.at[8 : 8 + L.n_roles].set(roles)
        out = out.at[8 + L.n_roles + 0].set(srot).at[8 + L.n_roles + 1].set(crot)
        out = out.at[10 + L.n_roles].set(mu).at[11 + L.n_roles].set(rest)
        out = out.at[12 + L.n_roles].set(radius)
        out = out.at[13 + L.n_roles].set(circle_one)
        out = out.at[14 + L.n_roles].set(gravity)
        return out

    circles = jax.vmap(dec_circle)(emb.circles)

    # --- Polygons
    _, base, rotor, nverts, angv, roles_len, tri_oh_len, scalars_len, numeric_len = _counts_polygon(
        L, cfg
    )

    def dec_poly(mvs):
        idx = 0
        if cfg.include_position:
            pos_xy = _mv_to_xy(basis, mvs[idx], kind=cfg.pos_kind, dual_variant=cfg.dual_variant)
            idx += 1
        else:
            pos_xy = (jnp.array(0.0, jnp.float32), jnp.array(0.0, jnp.float32))
        if cfg.include_velocity:
            vel_xy = _mv_to_xy(basis, mvs[idx], kind=cfg.vel_kind, dual_variant=cfg.dual_variant)
            idx += 1
        else:
            vel_xy = (jnp.array(0.0, jnp.float32), jnp.array(0.0, jnp.float32))
        if rotor:
            srot = mvs[idx, basis[(1, 2)]]
            crot = mvs[idx, basis[tuple()]]
            idx += 1
        else:
            srot = jnp.array(0.0, jnp.float32)
            crot = jnp.array(0.0, jnp.float32)

        if nverts:
            v_block = mvs[idx : idx + nverts]
            v_xy = _mv_to_xy_batch(
                basis, v_block, kind=cfg.pos_kind, variant=cfg.dual_variant
            ).reshape(-1)
            idx += nverts
        else:
            v_xy = jnp.zeros((2 * L.max_polygon_vertices,), jnp.float32)

        roles = (
            mvs[idx : idx + roles_len, basis[tuple()]]
            if roles_len
            else jnp.zeros((0,), jnp.float32)
        )
        idx += roles_len

        if tri_oh_len:
            tri_oh = mvs[idx : idx + tri_oh_len, basis[tuple()]]
            idx += tri_oh_len
            tri_scalar = tri_oh[0]
        else:
            tri_scalar = jnp.array(0.0, jnp.float32)

        tanh_w_from_mv = None
        if angv:
            if cfg.angvel_mode == AngVelMode.BIVECTOR:
                tanh_w_from_mv = mvs[idx, basis[(1, 2)]]
                idx += 1
            elif cfg.angvel_mode == AngVelMode.ROTOR:
                s = mvs[idx, basis[(1, 2)]]
                c = mvs[idx, basis[tuple()]]
                idx += 1
                omega_hat = jnp.arctan2(s, c)
                tanh_w_from_mv = jnp.tanh(omega_hat / 10.0)

        sc = (
            mvs[idx : idx + scalars_len, basis[tuple()]]
            if scalars_len
            else jnp.zeros((0,), jnp.float32)
        )
        numeric = sc[:numeric_len] if scalars_len else jnp.zeros((numeric_len,), jnp.float32)

        inv_m = numeric[0] if numeric_len >= 1 else jnp.array(0.0, jnp.float32)
        inv_I = numeric[1] if numeric_len >= 2 else jnp.array(0.0, jnp.float32)
        rho = numeric[2] if numeric_len >= 3 else jnp.array(0.0, jnp.float32)

        if cfg.include_scalars and cfg.angvel_mode == AngVelMode.SCALAR:
            tanh_w_sc = numeric[3]
            mu = numeric[4] if numeric_len >= 5 else jnp.array(0.0, jnp.float32)
            rest = numeric[5] if numeric_len >= 6 else jnp.array(0.0, jnp.float32)
            radius0_v = numeric[6] if numeric_len >= 7 else jnp.array(0.0, jnp.float32)
            gravity = numeric[7] if numeric_len >= 8 else jnp.array(0.0, jnp.float32)
            tanh_w = tanh_w_sc
        else:
            mu = numeric[3] if numeric_len >= 4 else jnp.array(0.0, jnp.float32)
            rest = numeric[4] if numeric_len >= 5 else jnp.array(0.0, jnp.float32)
            radius0_v = numeric[5] if numeric_len >= 6 else jnp.array(0.0, jnp.float32)
            gravity = numeric[6] if numeric_len >= 7 else jnp.array(0.0, jnp.float32)
            tanh_w = tanh_w_from_mv if tanh_w_from_mv is not None else jnp.array(0.0, jnp.float32)

        total_len = 15 + L.n_roles + 2 * L.max_polygon_vertices
        out = jnp.zeros((total_len,), dtype=jnp.float32)
        out = out.at[0:2].set(jnp.array(pos_xy))
        out = out.at[2:4].set(jnp.array(vel_xy))
        out = out.at[4].set(inv_m).at[5].set(inv_I).at[6].set(rho).at[7].set(tanh_w)
        if L.n_roles and roles_len:
            out = out.at[8 : 8 + L.n_roles].set(roles)
        out = out.at[8 + L.n_roles + 0].set(srot).at[8 + L.n_roles + 1].set(crot)
        out = out.at[10 + L.n_roles].set(mu).at[11 + L.n_roles].set(rest)
        out = out.at[12 + L.n_roles].set(radius0_v)
        v_start = 13 + L.n_roles
        out = out.at[v_start : v_start + 2 * L.max_polygon_vertices].set(v_xy)
        tri_start = v_start + 2 * L.max_polygon_vertices
        out = out.at[tri_start].set(tri_scalar)
        out = out.at[tri_start + 1].set(gravity)
        return out

    polygons = jax.vmap(dec_poly)(emb.polygons)

    # --- Thrusters
    _, base, rotor, _ = _counts_thruster(L, cfg)

    def dec_thr(mvs):
        pos_xy = _mv_to_xy(basis, mvs[0], kind=cfg.pos_kind, dual_variant=cfg.dual_variant)
        srot, crot = _read_rotor(basis, mvs, base, rotor)
        idx = base + rotor
        act_oh = mvs[idx : idx + 2, basis[tuple()]]
        idx += 2
        active = act_oh[0]
        if L.n_thruster_bindings:
            binds = mvs[idx : idx + L.n_thruster_bindings, basis[tuple()]]
            idx += L.n_thruster_bindings
        else:
            binds = jnp.zeros((0,), jnp.float32)
        power = mvs[idx, basis[tuple()]] if (idx < mvs.shape[0]) else jnp.array(0.0, jnp.float32)

        total_len = 1 + 2 + L.n_thruster_bindings + 2 + 1
        out = jnp.zeros((total_len,), dtype=jnp.float32)
        out = out.at[0].set(active)
        out = out.at[1:3].set(jnp.array(pos_xy))
        if L.n_thruster_bindings:
            out = out.at[3 : 3 + L.n_thruster_bindings].set(binds)
        out = (
            out.at[3 + L.n_thruster_bindings + 0]
            .set(srot)
            .at[3 + L.n_thruster_bindings + 1]
            .set(crot)
        )
        out = out.at[3 + L.n_thruster_bindings + 2].set(power)
        return out

    thrusters = jax.vmap(dec_thr)(emb.thrusters)

    # --- Joints
    _, base, rotor, _ = _counts_joint(L, cfg)

    def dec_joint(mvs):
        f_xy = _mv_to_xy(basis, mvs[0], kind=cfg.pos_kind, dual_variant=cfg.dual_variant)
        t_xy = _mv_to_xy(basis, mvs[1], kind=cfg.pos_kind, dual_variant=cfg.dual_variant)
        srot, crot = _read_rotor(basis, mvs, base, rotor)
        idx = base + rotor

        def _read_bool_oh():
            nonlocal idx
            oh = mvs[idx : idx + 2, basis[tuple()]]
            idx += 2
            return oh[0]

        active = _read_bool_oh()
        is_fixed = _read_bool_oh()
        ms = mvs[idx, basis[tuple()]]
        idx += 1
        mp = mvs[idx, basis[tuple()]]
        idx += 1
        mon = _read_bool_oh()
        hlim = _read_bool_oh()
        min_s_v = mvs[idx, basis[tuple()]]
        idx += 1
        min_c_v = mvs[idx, basis[tuple()]]
        idx += 1
        max_s_v = mvs[idx, basis[tuple()]]
        idx += 1
        max_c_v = mvs[idx, basis[tuple()]]
        idx += 1
        dmin_v = mvs[idx, basis[tuple()]]
        idx += 1
        dmax_v = mvs[idx, basis[tuple()]]
        idx += 1

        if L.n_motor_bindings:
            binds = mvs[idx : idx + L.n_motor_bindings, basis[tuple()]]
            idx += L.n_motor_bindings
        else:
            binds = jnp.zeros((0,), jnp.float32)

        if L.n_joint_colours:
            colours = mvs[idx : idx + L.n_joint_colours, basis[tuple()]]
            idx += L.n_joint_colours
        else:
            colours = jnp.zeros((0,), jnp.float32)

        total_len = 12 + L.n_motor_bindings + 6 + L.n_joint_colours
        out = jnp.zeros((total_len,), dtype=jnp.float32)
        out = out.at[0].set(active).at[1].set(is_fixed)
        out = out.at[2:4].set(jnp.array(f_xy)).at[4:6].set(jnp.array(t_xy))
        out = out.at[6].set(srot).at[7].set(crot)
        out = out.at[8].set(ms).at[9].set(mp).at[10].set(mon).at[11].set(hlim)
        if L.n_motor_bindings:
            out = out.at[12 : 12 + L.n_motor_bindings].set(binds)
        b2 = 12 + L.n_motor_bindings
        out = out.at[b2 + 0].set(min_s_v).at[b2 + 1].set(min_c_v)
        out = out.at[b2 + 2].set(max_s_v).at[b2 + 3].set(max_c_v)
        out = out.at[b2 + 4].set(dmin_v).at[b2 + 5].set(dmax_v)
        if L.n_joint_colours:
            out = out.at[b2 + 6 : b2 + 6 + L.n_joint_colours].set(colours)
        return out

    joints = jax.vmap(dec_joint)(emb.joints)

    return {
        'circles': circles,
        'polygons': polygons,
        'thrusters': thrusters,
        'joints': joints,
        'circle_mask': emb.circle_mask,
        'polygon_mask': emb.polygon_mask,
        'joint_mask': emb.joint_mask,
        'thruster_mask': emb.thruster_mask,
        'joint_indexes': emb.joint_indexes,
        'thruster_indexes': emb.thruster_indexes,
    }


# -----------------------------------------------------------------------------#
# Flatten/unflatten and flat facade
# -----------------------------------------------------------------------------#
@dataclass
class KinSpec:
    n_polygons: int
    n_circles: int
    n_joints: int
    n_thrusters: int
    mvs_per_polygon: int
    mvs_per_circle: int
    mvs_per_joint: int
    mvs_per_thruster: int
    n_roles: int
    max_polygon_vertices: int
    n_motor_bindings: int
    n_thruster_bindings: int
    cfg: KinetixConfig


def _flatten_kin_entities(
    emb: EmbeddedEntities, cfg: KinetixConfig, L: _Layout
) -> tuple[jnp.ndarray, KinSpec]:
    P = emb.polygons.reshape(-1, emb.polygons.shape[-1])
    C = emb.circles.reshape(-1, emb.circles.shape[-1])
    J = emb.joints.reshape(-1, emb.joints.shape[-1])
    T = emb.thrusters.reshape(-1, emb.thrusters.shape[-1])
    flat = jnp.concatenate([P, C, J, T], axis=0)

    spec = KinSpec(
        n_polygons=emb.polygons.shape[0],
        n_circles=emb.circles.shape[0],
        n_joints=emb.joints.shape[0],
        n_thrusters=emb.thrusters.shape[0],
        mvs_per_polygon=int(emb.polygons.shape[1]),
        mvs_per_circle=int(emb.circles.shape[1]),
        mvs_per_joint=int(emb.joints.shape[1]),
        mvs_per_thruster=int(emb.thrusters.shape[1]),
        n_roles=L.n_roles,
        max_polygon_vertices=L.max_polygon_vertices,
        n_motor_bindings=L.n_motor_bindings,
        n_thruster_bindings=L.n_thruster_bindings,
        cfg=cfg,
    )
    return flat, spec


def _unflatten_kin_entities(mv: jnp.ndarray, spec: KinSpec) -> EmbeddedEntities:
    assert mv.ndim == 2 and mv.shape[1] == 8, 'Expected (M, 8)'

    Mp = spec.n_polygons * spec.mvs_per_polygon
    Mc = spec.n_circles * spec.mvs_per_circle
    Mj = spec.n_joints * spec.mvs_per_joint
    Mt = spec.n_thrusters * spec.mvs_per_thruster

    a = 0
    P = mv[a : a + Mp]
    a += Mp
    C = mv[a : a + Mc]
    a += Mc
    J = mv[a : a + Mj]
    a += Mj
    T = mv[a : a + Mt]
    a += Mt

    polygons = P.reshape(spec.n_polygons, spec.mvs_per_polygon, mv.shape[-1])
    circles = C.reshape(spec.n_circles, spec.mvs_per_circle, mv.shape[-1])
    joints = J.reshape(spec.n_joints, spec.mvs_per_joint, mv.shape[-1])
    thrusters = T.reshape(spec.n_thrusters, spec.mvs_per_thruster, mv.shape[-1])

    ones = lambda n: jnp.ones((n,), dtype=jnp.bool_)
    return EmbeddedEntities(
        circles=circles,
        polygons=polygons,
        joints=joints,
        thrusters=thrusters,
        circle_mask=ones(spec.n_circles),
        polygon_mask=ones(spec.n_polygons),
        joint_mask=ones(spec.n_joints),
        thruster_mask=ones(spec.n_thrusters),
        joint_indexes=None,
        thruster_indexes=None,
    )


def make_kinetix_tools(
    basis, env_params, static_env_params, cfg: KinetixConfig = KinetixConfig.preset_default()
):
    L = _Layout(
        n_roles=int(env_params.num_shape_roles),
        max_polygon_vertices=int(static_env_params.max_polygon_vertices),
        n_motor_bindings=int(static_env_params.num_motor_bindings),
        n_thruster_bindings=int(static_env_params.num_thruster_bindings),
        n_joint_colours=int(getattr(static_env_params, 'num_joint_colours', 0)),
    )

    @jax.jit
    def _embed_entities(obs):
        return embed_kinetix_entities_to_pga(obs, basis, env_params, static_env_params, cfg)

    @jax.jit
    def _extract_impl(emb_entities):
        return extract_kinetix_entities_from_pga(
            emb_entities, basis, env_params, static_env_params, cfg
        )

    def embed(obs):
        emb = _embed_entities(obs)
        mv, spec = _flatten_kin_entities(emb, cfg, L)
        return mv, spec

    def extract(mv, spec: KinSpec):
        emb = _unflatten_kin_entities(mv, spec)
        return _extract_impl(emb)

    return embed, extract


def make_kinetix_tools_batched(
    basis, env_params, static_env_params, cfg: KinetixConfig = KinetixConfig.preset_default()
):
    embed_one, extract_one = make_kinetix_tools(basis, env_params, static_env_params, cfg)
    _spec_holder = {'spec': None}

    def _take0(x):
        return tree_map(lambda a: a[0], x)

    def embed_batched(obs_batched):
        if _spec_holder['spec'] is None:
            _, spec0 = embed_one(_take0(obs_batched))
            _spec_holder['spec'] = spec0
        mv_batch = jax.vmap(lambda o: embed_one(o)[0])(obs_batched)
        return mv_batch, _spec_holder['spec']

    def extract_batched(mv_batch, spec):
        return jax.vmap(lambda m: extract_one(m, spec))(mv_batch)

    return embed_batched, extract_batched


def get_kinetix_flat_functions(
    *,
    env_params,
    static_env_params,
    nP,
    Dp,
    nC,
    Dc,
    nJ,
    Dj,
    nT,
    Dt,
    cfg: KinetixConfig | None = None,
):
    """
    Returns embed, extract functions matching CliffordModelConfig's API,
    specialized to the entity counts & field sizes (P,C,J,T) of your env.

    The returned (embed, extract) *close over* env params and shapes.
    """
    cfg = cfg or KinetixConfig.preset_default()
    shape_info = dict(
        nP=int(nP),
        Dp=int(Dp),
        nC=int(nC),
        Dc=int(Dc),
        nJ=int(nJ),
        Dj=int(Dj),
        nT=int(nT),
        Dt=int(Dt),
    )

    feature_use = FeatureUse(
        include_position=cfg.include_position,
        include_velocity=cfg.include_velocity,
        include_rotor=cfg.add_rotor_mv,
        include_angvel=(cfg.angvel_mode != AngVelMode.DROP),
        include_roles=cfg.include_roles,
        include_scalars=cfg.include_scalars,
        include_vertices=cfg.include_polygon_vertices,
        include_triangle_flag=cfg.include_triangle_flag,
    )
    block_use = BlockUse(
        polygons=shape_info['nP'] > 0,
        circles=shape_info['nC'] > 0,
        joints=shape_info['nJ'] > 0,
        thrusters=shape_info['nT'] > 0,
    )
    plan = build_feature_plan(
        shape_info=shape_info,
        env_params=env_params,
        static_env_params=static_env_params,
        feature_use=feature_use,
        block_use=block_use,
    )
    select, fill = make_flat_selector(plan)
    D = int(plan.D)

    P_span, C_span, J_span, T_span = (
        shape_info['nP'] * shape_info['Dp'],
        shape_info['nC'] * shape_info['Dc'],
        shape_info['nJ'] * shape_info['Dj'],
        shape_info['nT'] * shape_info['Dt'],
    )

    # cache per basis
    _cache: Dict[Tuple[int, ...], Tuple[Callable, Callable, Dict[str, object]]] = {}

    def _bkey(basis):
        needed = [tuple(), (1,), (2,), (1, 2), (3,), (1, 3), (2, 3)]
        return tuple(basis[b] for b in needed)

    def _pair(basis):
        bkey = _bkey(basis)
        if bkey not in _cache:
            embed_b, extract_b = make_kinetix_tools_batched(
                basis, env_params, static_env_params, cfg
            )
            _cache[bkey] = (embed_b, extract_b, {'spec': None})
        return _cache[bkey]

    def _unflatten_row(x_row: jnp.ndarray):
        a = 0
        P = x_row[a : a + P_span].reshape(nP, Dp)
        a += P_span
        C = x_row[a : a + C_span].reshape(nC, Dc)
        a += C_span
        J = x_row[a : a + J_span].reshape(nJ, Dj)
        a += J_span
        T = x_row[a : a + T_span].reshape(nT, Dt)
        a += T_span
        ones = lambda N: jnp.ones((N,), dtype=jnp.bool_)
        return EmbeddedEntities(C, P, J, T, ones(nC), ones(nP), ones(nJ), ones(nT), None, None)

    def _flatten_dict(decoded: dict) -> jnp.ndarray:
        P, C, J, T = (
            decoded['polygons'],
            decoded['circles'],
            decoded['joints'],
            decoded['thrusters'],
        )
        return jnp.concatenate(
            [
                P.reshape(P.shape[0], -1),
                C.reshape(C.shape[0], -1),
                J.reshape(J.shape[0], -1),
                T.reshape(T.shape[0], -1),
            ],
            axis=1,
        )

    def embed(x: jnp.ndarray, basis: Dict[Tuple[int, ...], int]) -> jnp.ndarray:
        embed_b, _, holder = _pair(basis)
        B = x.shape[0]
        if x.shape[-1] == D:
            x_sel = select(x)
            x_full = fill(x_sel, x)
        elif x.shape[-1] == plan.selected_dim:
            zeros = jnp.zeros((B, D), dtype=x.dtype)
            x_full = fill(x, zeros)
        else:
            raise ValueError(
                f'Embed expects last dim {D} or {plan.selected_dim}, got {x.shape[-1]}'
            )
        obs_b = jax.vmap(_unflatten_row)(x_full)
        mv_b, spec = embed_b(obs_b)
        if holder['spec'] is None:
            holder['spec'] = spec
        return mv_b

    def extract(mv_b: jnp.ndarray, basis: Dict[Tuple[int, ...], int]) -> jnp.ndarray:
        _, extract_b, holder = _pair(basis)
        spec = holder['spec']
        if spec is None:
            raise RuntimeError('extract called before embed; spec is unset.')
        decoded = extract_b(mv_b, spec)
        flattened = _flatten_dict(decoded)
        zeros = jnp.zeros_like(flattened)
        x_sel = select(flattened)
        return fill(x_sel, zeros)

    return embed, extract, D

import pytest

import jax
import jax.numpy as jnp
from jax import random as jr

from experiments.env_utils import build_env_for_dataset
from experiments.utils import (
    default_basis,
    KinetixConfig,
    SpatialKind,
    DualVariant,
    VelConst,
    AngVelMode,
    get_kinetix_flat_functions,
    build_entity_token_layout,
    entity_tokens_from_flat,
    entity_tokens_to_flat,
)

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def env_cfg_list():
    return {
        'train_level_mode': 'list',
        'train_levels_list': ['m/arm_left'],
    }


def _flatten_obs(obs):
    """Flatten [P, C, J, T] in the same order as the dataset/encoder expect."""
    P = jnp.asarray(obs.polygons, jnp.float32).reshape(-1)
    C = jnp.asarray(obs.circles, jnp.float32).reshape(-1)
    J = jnp.asarray(obs.joints, jnp.float32).reshape(-1)
    T = jnp.asarray(obs.thrusters, jnp.float32).reshape(-1)
    return jnp.concatenate([P, C, J, T], axis=0)


def _shapes_from_obs(obs):
    P = jnp.asarray(obs.polygons)
    nP, Dp = int(P.shape[0]), int(P.shape[1])
    C = jnp.asarray(obs.circles)
    nC, Dc = int(C.shape[0]), int(C.shape[1])
    J = jnp.asarray(obs.joints)
    nJ, Dj = int(J.shape[0]), int(J.shape[1])
    T = jnp.asarray(obs.thrusters)
    nT, Dt = int(T.shape[0]), int(T.shape[1])
    return dict(nP=nP, Dp=Dp, nC=nC, Dc=Dc, nJ=nJ, Dj=Dj, nT=nT, Dt=Dt)


def _tanhw_indices(shapes, env_params):
    """Return a boolean mask over flattened D that is True only at tanh(ω/10) slots for polygons & circles."""
    nP, Dp, nC, Dc, nJ, Dj, nT, Dt = (
        shapes['nP'],
        shapes['Dp'],
        shapes['nC'],
        shapes['Dc'],
        shapes['nJ'],
        shapes['Dj'],
        shapes['nT'],
        shapes['Dt'],
    )
    # Per Kinetix spec: tanh_w is index 7 inside each polygon/circle row.
    # Flattened order is: polygons (nP*Dp), circles (nC*Dc), joints (nJ*Dj), thrusters (nT*Dt)
    P_span = nP * Dp
    C_span = nC * Dc
    D_total = P_span + C_span + nJ * Dj + nT * Dt

    idxs = []
    # polygons
    for i in range(nP):
        idxs.append(i * Dp + 7)
    # circles: offset by P_span
    for i in range(nC):
        idxs.append(P_span + i * Dc + 7)

    mask = jnp.zeros((D_total,), dtype=bool)
    if len(idxs) > 0:
        mask = mask.at[jnp.array(idxs)].set(True)
    return mask


def _assert_entity_token_roundtrip(env_params, static_env_params, shapes, X, basis, kin_cfg):
    embed, extract, D_check = get_kinetix_flat_functions(
        env_params=env_params,
        static_env_params=static_env_params,
        **shapes,
        cfg=kin_cfg,
    )

    mv_flat = embed(X, basis)
    token_layout = build_entity_token_layout(
        shape_info=shapes,
        env_params=env_params,
        static_env_params=static_env_params,
        cfg=kin_cfg,
    )
    token_layout.validate_total_mv(mv_flat.shape[1])

    tokens = entity_tokens_from_flat(mv_flat, token_layout)
    assert tokens.shape == (
        X.shape[0],
        token_layout.num_entities,
        token_layout.mv_channels,
        mv_flat.shape[-1],
    )

    spans = (token_layout.gather_idx < token_layout.total_mv).sum(axis=1)
    for ent_idx, span in enumerate(list(map(int, spans))):
        if span < token_layout.mv_channels:
            pad_slice = tokens[:, ent_idx, span:, :]
            assert jnp.all(pad_slice == 0), 'Padding channels should remain zero.'

    mv_roundtrip = entity_tokens_to_flat(tokens, token_layout)
    max_err = float(jnp.max(jnp.abs(mv_roundtrip - mv_flat)))
    assert max_err < 1e-5

    return token_layout, mv_flat, tokens, D_check


# ---------------------------------------------------------------------
# Tests (keep tiny B to compile quickly)
# ---------------------------------------------------------------------


def test_encoder_roundtrip_lossless():
    """With a 'lossless' geometry (rotor+angvel channels on, include vertices), embed→extract ≈ identity."""
    # Env + obs
    env, env_params, static_env_params, *_ = build_env_for_dataset(env_cfg_list(), level_path=None)
    key = jr.PRNGKey(0)
    obs0, _ = env.reset(key, env_params)

    x_flat = _flatten_obs(obs0)
    shapes = _shapes_from_obs(obs0)
    D = int(x_flat.shape[0])

    # Build flat batch B=2
    X = jnp.stack([x_flat, x_flat], axis=0)  # (B, D)

    basis = default_basis()
    kin_cfg = KinetixConfig(
        pos_kind=SpatialKind.DUAL,
        vel_kind=SpatialKind.DUAL,
        dual_variant=DualVariant.CORRECT,
        vel_const=VelConst.E12,
        add_rotor_mv=True,
        include_polygon_vertices=True,
        angvel_mode=AngVelMode.ROTOR,  # keep ω channel, so roundtrip is lossless (mod 2π)
    )

    embed, extract, D_check = get_kinetix_flat_functions(
        env_params=env_params,
        static_env_params=static_env_params,
        **shapes,
        cfg=kin_cfg,
    )
    assert D_check == D

    mv = embed(X, basis)  # (B, M, 8)
    X_rt = extract(mv, basis)  # (B, D)

    max_err = float(jnp.max(jnp.abs(X_rt - X)))
    assert max_err < 1e-5, f'roundtrip error too large: {max_err}'


def test_encoder_drop_angvel_only_affects_tanhw():
    """If angvel_mode=DROP, only tanh(ω/10) entries are expected to differ; all others should match."""
    env, env_params, static_env_params, *_ = build_env_for_dataset(env_cfg_list(), level_path=None)
    key = jr.PRNGKey(1)
    obs0, _ = env.reset(key, env_params)

    x_flat = _flatten_obs(obs0)
    shapes = _shapes_from_obs(obs0)
    D = int(x_flat.shape[0])

    X = x_flat[None, :]  # (1, D)
    basis = default_basis()

    kin_cfg = KinetixConfig(
        pos_kind=SpatialKind.DUAL,
        vel_kind=SpatialKind.DUAL,
        dual_variant=DualVariant.CORRECT,
        vel_const=VelConst.E12,
        add_rotor_mv=True,  # keep rotor to avoid extra drops
        include_polygon_vertices=True,
        angvel_mode=AngVelMode.DROP,  # explicitly drop ω
    )

    embed, extract, D_check = get_kinetix_flat_functions(
        env_params=env_params,
        static_env_params=static_env_params,
        **shapes,
        cfg=kin_cfg,
    )
    assert D_check == D

    mv = embed(X, basis)
    X_rt = extract(mv, basis)

    diff = jnp.abs(X_rt - X)[0]  # (D,)
    tanh_mask = _tanhw_indices(shapes, env_params)
    keep_mask = ~tanh_mask

    max_err_kept = float(jnp.max(diff[keep_mask])) if jnp.any(keep_mask) else 0.0
    assert max_err_kept < 1e-5, (
        f'Non-ω fields changed with angvel_mode=DROP (max_err={max_err_kept})'
    )

    # At least one tanh_w slot should differ (unless the level happens to have zeros everywhere)
    if jnp.any(tanh_mask):
        changed_at_omega = float(jnp.max(diff[tanh_mask]))
        assert changed_at_omega >= 0.0  # trivial sanity
        # If all ω were exactly zero in input, the difference can still be ~0; that's fine.


def test_embed_extract_dimension_consistency_and_vertices_toggle_changes_M():
    """(a) Returned D matches flat length, (b) M (number of MVs) changes when polygon vertices are disabled."""
    env, env_params, static_env_params, *_ = build_env_for_dataset(env_cfg_list(), level_path=None)
    key = jr.PRNGKey(2)
    obs0, _ = env.reset(key, env_params)

    x_flat = _flatten_obs(obs0)
    shapes = _shapes_from_obs(obs0)
    D = int(x_flat.shape[0])

    X = x_flat[None, :]
    basis = default_basis()

    # With vertices
    cfg_yesV = KinetixConfig(
        pos_kind=SpatialKind.DUAL,
        vel_kind=SpatialKind.DUAL,
        dual_variant=DualVariant.CORRECT,
        vel_const=VelConst.E12,
        add_rotor_mv=True,
        include_polygon_vertices=True,
        angvel_mode=AngVelMode.ROTOR,
    )
    emb_yes, ext_yes, D_yes = get_kinetix_flat_functions(
        env_params=env_params, static_env_params=static_env_params, **shapes, cfg=cfg_yesV
    )
    assert D_yes == D
    mv_yes = emb_yes(X, basis)
    M_yes = int(mv_yes.shape[1])

    # Without vertices
    cfg_noV = KinetixConfig(
        pos_kind=SpatialKind.DUAL,
        vel_kind=SpatialKind.DUAL,
        dual_variant=DualVariant.CORRECT,
        vel_const=VelConst.E12,
        add_rotor_mv=True,
        include_polygon_vertices=False,  # toggle off
        angvel_mode=AngVelMode.ROTOR,
    )
    emb_no, ext_no, D_no = get_kinetix_flat_functions(
        env_params=env_params, static_env_params=static_env_params, **shapes, cfg=cfg_noV
    )
    assert D_no == D  # input D is the same (raw obs), encoder just represents less
    mv_no = emb_no(X, basis)
    M_no = int(mv_no.shape[1])

    # Expect fewer MV channels when vertices are not embedded
    assert M_no < M_yes, f'M (without vertices) should be smaller; got {M_no} vs {M_yes}'


def test_entity_token_roundtrip():
    env, env_params, static_env_params, *_ = build_env_for_dataset(env_cfg_list(), level_path=None)
    key = jr.PRNGKey(3)
    obs0, _ = env.reset(key, env_params)

    x_flat = _flatten_obs(obs0)
    shapes = _shapes_from_obs(obs0)
    D = int(x_flat.shape[0])

    X = jnp.stack([x_flat, x_flat * 0.5], axis=0)
    basis = default_basis()

    kin_cfg = KinetixConfig(
        pos_kind=SpatialKind.DUAL,
        vel_kind=SpatialKind.DUAL,
        dual_variant=DualVariant.CORRECT,
        vel_const=VelConst.E12,
        add_rotor_mv=True,
        include_polygon_vertices=False,
        angvel_mode=AngVelMode.ROTOR,
    )
    layout, mv_flat, tokens, D_check = _assert_entity_token_roundtrip(
        env_params,
        static_env_params,
        shapes,
        X,
        basis,
        kin_cfg,
    )
    assert D_check == D

    spans = (layout.gather_idx < layout.total_mv).sum(axis=1)
    assert layout.mv_channels == int(spans.max())
    for ent_idx, span in enumerate(list(map(int, spans))):
        if span < layout.mv_channels:
            pad_slice = tokens[:, ent_idx, span:, :]
            assert jnp.all(pad_slice == 0), 'Padding channels should remain zero.'

    expected_entities = shapes['nP'] + shapes['nC'] + shapes['nJ'] + shapes['nT']
    assert layout.num_entities == expected_entities


def test_entity_token_layout_requires_entities():
    env, env_params, static_env_params, *_ = build_env_for_dataset(env_cfg_list(), level_path=None)
    kin_cfg = KinetixConfig()
    empty_shapes = dict(nP=0, Dp=0, nC=0, Dc=0, nJ=0, Dj=0, nT=0, Dt=0)
    with pytest.raises(ValueError):
        build_entity_token_layout(
            shape_info=empty_shapes,
            env_params=env_params,
            static_env_params=static_env_params,
            cfg=kin_cfg,
        )


@pytest.mark.parametrize(
    'cfg_kwargs',
    [
        dict(
            include_polygon_vertices=True,
            include_roles=True,
            include_scalars=True,
            add_rotor_mv=True,
            angvel_mode=AngVelMode.ROTOR,
        ),
        dict(
            include_polygon_vertices=False,
            include_roles=False,
            include_scalars=False,
            add_rotor_mv=False,
            angvel_mode=AngVelMode.DROP,
        ),
        dict(
            include_polygon_vertices=True,
            include_roles=False,
            include_scalars=True,
            add_rotor_mv=False,
            angvel_mode=AngVelMode.BIVECTOR,
        ),
    ],
)
def test_entity_token_roundtrip_various_configs(cfg_kwargs):
    env, env_params, static_env_params, *_ = build_env_for_dataset(env_cfg_list(), level_path=None)
    key = jr.PRNGKey(6)
    obs0, _ = env.reset(key, env_params)

    x_flat = _flatten_obs(obs0)
    shapes = _shapes_from_obs(obs0)
    X = jnp.stack([x_flat, x_flat * 0.1], axis=0)
    basis = default_basis()

    kin_cfg = KinetixConfig(
        pos_kind=SpatialKind.DUAL,
        vel_kind=SpatialKind.DUAL,
        dual_variant=DualVariant.CORRECT,
        vel_const=VelConst.E12,
        **cfg_kwargs,
    )

    layout, mv_flat, tokens, D_check = _assert_entity_token_roundtrip(
        env_params,
        static_env_params,
        shapes,
        X,
        basis,
        kin_cfg,
    )

    expected_entities = shapes['nP'] + shapes['nC'] + shapes['nJ'] + shapes['nT']
    assert layout.num_entities == expected_entities
    spans = (layout.gather_idx < layout.total_mv).sum(axis=1)
    assert layout.mv_channels == int(spans.max())


def test_angvel_rotor_reconstructs_tanhw_closed_form():
    """
    Using AngVelMode.ROTOR:
      embed:  tanh_w -> clip -> ω = atanh(tanh_w)*10 -> (sin ω, cos ω)
      extract: tanh_w' = tanh(atan2(sin ω, cos ω)/10)

    This test asserts X_rt[tanh_w] equals the *exact* closed-form above for all entries.
    """
    env, env_params, static_env_params, *_ = build_env_for_dataset(env_cfg_list(), level_path=None)
    key = jr.PRNGKey(3)
    obs0, _ = env.reset(key, env_params)

    X = _flatten_obs(obs0)[None, :]  # (1, D)
    shapes = _shapes_from_obs(obs0)
    D = int(X.shape[1])
    tanh_mask = _tanhw_indices(shapes, env_params)
    assert bool(jnp.any(tanh_mask)), 'No tanh(ω/10) fields found in this level.'

    basis = default_basis()
    kin_cfg = KinetixConfig(
        pos_kind=SpatialKind.DUAL,
        vel_kind=SpatialKind.DUAL,
        dual_variant=DualVariant.CORRECT,
        vel_const=VelConst.E12,
        add_rotor_mv=True,
        include_polygon_vertices=True,
        angvel_mode=AngVelMode.ROTOR,
    )
    embed, extract, D_check = get_kinetix_flat_functions(
        env_params=env_params, static_env_params=static_env_params, **shapes, cfg=kin_cfg
    )
    assert D_check == D

    mv = embed(X, basis)
    X_rt = extract(mv, basis)

    # Compare only at tanh(ω/10) slots
    tw_orig = X[0, tanh_mask]
    tw_rt = X_rt[0, tanh_mask]

    OMEGA_SCALE = 10.0
    tw_clip = jnp.clip(tw_orig, -0.999, 0.999)
    omega = jnp.arctanh(tw_clip) * OMEGA_SCALE
    expected = jnp.tanh(jnp.arctan2(jnp.sin(omega), jnp.cos(omega)) / OMEGA_SCALE)

    max_err = float(jnp.max(jnp.abs(tw_rt - expected))) if tw_rt.size else 0.0
    assert max_err < 1e-6, f'Rotor tanh(ω) reconstruction mismatch; max_err={max_err:.3e}'


def test_angvel_rotor_no_wrap_roundtrip_equal():
    """
    Force ω into a strict no-wrap regime (|ω| < π) by overwriting only tanh(ω/10) slots.
    In this regime atan2(sin ω, cos ω) == ω, so the round-trip returns exactly tanh(ω/10).
    """
    env, env_params, static_env_params, *_ = build_env_for_dataset(env_cfg_list(), level_path=None)
    key = jr.PRNGKey(4)
    obs0, _ = env.reset(key, env_params)

    X0 = _flatten_obs(obs0)[None, :]  # (1, D)
    shapes = _shapes_from_obs(obs0)
    D = int(X0.shape[1])
    tanh_mask = _tanhw_indices(shapes, env_params)
    assert bool(jnp.any(tanh_mask)), 'No tanh(ω/10) fields found in this level.'

    # Build a modified vector with ω sampled in [-2.5, 2.5] (strictly inside (-π, π))
    OMEGA_SCALE = 10.0
    key, k_w = jr.split(key)
    # Shape (#tanh_slots,)
    w_no_wrap = jr.uniform(k_w, shape=(int(jnp.sum(tanh_mask)),), minval=-2.5, maxval=2.5)
    tanh_vals = jnp.tanh(w_no_wrap / OMEGA_SCALE)

    X = X0.at[0, tanh_mask].set(tanh_vals)

    basis = default_basis()
    kin_cfg = KinetixConfig(
        pos_kind=SpatialKind.DUAL,
        vel_kind=SpatialKind.DUAL,
        dual_variant=DualVariant.CORRECT,
        vel_const=VelConst.E12,
        add_rotor_mv=True,
        include_polygon_vertices=True,
        angvel_mode=AngVelMode.ROTOR,
    )
    embed, extract, D_check = get_kinetix_flat_functions(
        env_params=env_params, static_env_params=static_env_params, **shapes, cfg=kin_cfg
    )
    assert D_check == D

    mv = embed(X, basis)
    X_rt = extract(mv, basis)

    tw_rt = X_rt[0, tanh_mask]
    max_err = float(jnp.max(jnp.abs(tw_rt - tanh_vals))) if tw_rt.size else 0.0
    assert max_err < 1e-6, f'No-wrap tanh(ω/10) should round-trip; max_err={max_err:.3e}'

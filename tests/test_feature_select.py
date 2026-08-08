import jax.numpy as jnp
from jax import random as jr

from experiments.env_utils import build_env_for_dataset
from experiments.utils.feature_select import (
    FeatureUse,
    BlockUse,
    build_feature_plan,
    make_flat_selector,
)


def env_cfg_list():
    return {'train_level_mode': 'list', 'train_levels_list': ['m/arm_left']}


def _flatten_obs(obs):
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


def test_select_fill_roundtrip_polys_circles_only():
    env, env_params, static_env_params, *_ = build_env_for_dataset(env_cfg_list(), level_path=None)
    obs, _ = env.reset(jr.PRNGKey(0), env_params)

    X = _flatten_obs(obs)[None, :]
    shapes = _shapes_from_obs(obs)

    feat = FeatureUse(
        include_position=True,
        include_velocity=True,
        include_rotor=True,
        include_angvel=True,
        include_roles=False,
        include_scalars=False,
        include_vertices=False,
        include_triangle_flag=False,
    )
    blocks = BlockUse(polygons=True, circles=True, joints=False, thrusters=False)

    plan = build_feature_plan(
        shape_info=shapes,
        env_params=env_params,
        static_env_params=static_env_params,
        feature_use=feat,
        block_use=blocks,
    )
    select, fill = make_flat_selector(plan)

    X_sel = select(X)
    assert X_sel.shape[1] == plan.selected_dim

    X_zeros = jnp.zeros_like(X)
    X_roundtrip = fill(X_sel, X_zeros)
    assert jnp.allclose(X_roundtrip[..., plan.flat_gather], X[..., plan.flat_gather])
    assert X_roundtrip.shape == X.shape

    X_merge = fill(X_sel, X)
    assert jnp.allclose(X_merge[..., plan.flat_gather], X[..., plan.flat_gather])


def test_empty_selection_is_noop():
    env, env_params, static_env_params, *_ = build_env_for_dataset(env_cfg_list(), level_path=None)
    obs, _ = env.reset(jr.PRNGKey(1), env_params)

    X = _flatten_obs(obs)[None, :]
    shapes = _shapes_from_obs(obs)

    feat = FeatureUse(
        include_position=False,
        include_velocity=False,
        include_rotor=False,
        include_angvel=False,
        include_roles=False,
        include_scalars=False,
        include_vertices=False,
        include_triangle_flag=False,
    )
    blocks = BlockUse(polygons=False, circles=False, joints=False, thrusters=False)

    plan = build_feature_plan(
        shape_info=shapes,
        env_params=env_params,
        static_env_params=static_env_params,
        feature_use=feat,
        block_use=blocks,
    )
    select, fill = make_flat_selector(plan)

    X_sel = select(X)
    assert X_sel.shape[1] == 0

    X_rt = fill(X_sel, X)
    assert jnp.allclose(X_rt, X)

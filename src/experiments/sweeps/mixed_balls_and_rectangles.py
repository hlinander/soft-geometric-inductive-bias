import math
from functools import partial
from pathlib import Path

import jax.numpy as jnp
import jax.random as jr

from tools.log import LOG
from kinetix.environment.env_state import EnvState
from tools.config import get_config_grid
from lib.jax.clifford.gatr import CliffordTransformerModelConfig
from lib.jax.clifford.clifford import (
    CliffordAdjointLinear,
    CliffordModelConfig,
    CliffordEquiLinear,
)
from lib.jax.clifford.mlp_jax import MLPConfig
from lib.jax.models.transformer import VanillaTransformerModelConfig

from experiments.kinetix_entities_dataset import (
    DataKinetixEntitiesConfig,
    DataKinetixEntities,
)
from experiments.utils import (
    KinetixConfig as KinGeomCfg,
    get_kinetix_flat_functions,
    build_entity_token_layout,
    entity_tokens_from_flat,
    entity_tokens_to_flat,
    default_basis,
    AngVelMode,
    SpatialKind,
    DualVariant,
    VelConst,
)

from experiments.train_and_eval_kinetix import (
    Config as TrainCfg,
    train_from_config,
)


MIXED_LEVELS = ((6, 4),)
POSITION_MIN = 0.5
POSITION_MAX = 5.0
VELOCITY_MIN = -5.0
VELOCITY_MAX = 5.0
ANGULAR_VELOCITY_MIN = -10.0
ANGULAR_VELOCITY_MAX = 10.0
ROTATION_MIN = 0.0
ROTATION_MAX = 360.0


def _dynamic_mask(entity):
    """Return mask for dynamic (active + mobile) entities."""
    active = getattr(entity, 'active', None)
    if active is None:
        active_mask = jnp.ones(entity.position.shape[:-1], dtype=bool)
    else:
        active_mask = active.astype(bool)
    inverse_mass = getattr(entity, 'inverse_mass', None)
    if inverse_mass is not None:
        active_mask = jnp.logical_and(active_mask, inverse_mass > 0)
    return active_mask


def create_data_config(
    *,
    n_episodes: int,
    n_balls: int,
    n_rectangles: int,
    batch_size: int = 128,
):
    if (n_balls, n_rectangles) not in MIXED_LEVELS:
        expected = ', '.join(f'{b}balls_{r}rectangles' for b, r in MIXED_LEVELS)
        raise ValueError(
            f'Unsupported (n_balls, n_rectangles)=({n_balls}, {n_rectangles}); expected one of {expected}.'
        )

    level_path = (
        Path(f'src/experiments/envs/{n_balls}balls_{n_rectangles}rectangles.json')
        .resolve()
        .as_posix()
    )

    def reset_func(level: EnvState):
        def reset_with_level(rng):
            keys = jr.split(rng, 8)
            (
                circle_pos_key,
                circle_vel_key,
                circle_rot_key,
                circle_ang_key,
                poly_pos_key,
                poly_vel_key,
                poly_rot_key,
                poly_ang_key,
            ) = keys

            circle = level.circle
            polygon = level.polygon

            circle_mask = _dynamic_mask(circle)
            polygon_mask = _dynamic_mask(polygon)
            circle_mask_expanded = circle_mask[..., None]
            polygon_mask_expanded = polygon_mask[..., None]

            circle_position_dtype = circle.position.dtype
            circle_velocity_dtype = circle.velocity.dtype
            circle_rotation_dtype = circle.rotation.dtype
            circle_ang_vel_dtype = circle.angular_velocity.dtype

            polygon_position_dtype = polygon.position.dtype
            polygon_velocity_dtype = polygon.velocity.dtype
            polygon_rotation_dtype = polygon.rotation.dtype
            polygon_ang_vel_dtype = polygon.angular_velocity.dtype

            new_circle_positions = jnp.where(
                circle_mask_expanded,
                jr.uniform(
                    circle_pos_key,
                    shape=circle.position.shape,
                    minval=POSITION_MIN,
                    maxval=POSITION_MAX,
                    dtype=circle_position_dtype,
                ),
                circle.position,
            )
            new_circle_velocities = jnp.where(
                circle_mask_expanded,
                jr.uniform(
                    circle_vel_key,
                    shape=circle.velocity.shape,
                    minval=VELOCITY_MIN,
                    maxval=VELOCITY_MAX,
                    dtype=circle_velocity_dtype,
                ),
                circle.velocity,
            )
            new_circle_rotations = jnp.where(
                circle_mask,
                jr.uniform(
                    circle_rot_key,
                    shape=circle.rotation.shape,
                    minval=ROTATION_MIN,
                    maxval=ROTATION_MAX,
                    dtype=circle_rotation_dtype,
                ),
                circle.rotation,
            )
            new_circle_ang_velocities = jnp.where(
                circle_mask,
                jr.uniform(
                    circle_ang_key,
                    shape=circle.angular_velocity.shape,
                    minval=ANGULAR_VELOCITY_MIN,
                    maxval=ANGULAR_VELOCITY_MAX,
                    dtype=circle_ang_vel_dtype,
                ),
                circle.angular_velocity,
            )

            new_polygon_positions = jnp.where(
                polygon_mask_expanded,
                jr.uniform(
                    poly_pos_key,
                    shape=polygon.position.shape,
                    minval=POSITION_MIN,
                    maxval=POSITION_MAX,
                    dtype=polygon_position_dtype,
                ),
                polygon.position,
            )
            new_polygon_velocities = jnp.where(
                polygon_mask_expanded,
                jr.uniform(
                    poly_vel_key,
                    shape=polygon.velocity.shape,
                    minval=VELOCITY_MIN,
                    maxval=VELOCITY_MAX,
                    dtype=polygon_velocity_dtype,
                ),
                polygon.velocity,
            )
            new_polygon_rotations = jnp.where(
                polygon_mask,
                jr.uniform(
                    poly_rot_key,
                    shape=polygon.rotation.shape,
                    minval=ROTATION_MIN,
                    maxval=ROTATION_MAX,
                    dtype=polygon_rotation_dtype,
                ),
                polygon.rotation,
            )
            new_polygon_ang_velocities = jnp.where(
                polygon_mask,
                jr.uniform(
                    poly_ang_key,
                    shape=polygon.angular_velocity.shape,
                    minval=ANGULAR_VELOCITY_MIN,
                    maxval=ANGULAR_VELOCITY_MAX,
                    dtype=polygon_ang_vel_dtype,
                ),
                polygon.angular_velocity,
            )

            return level.replace(
                circle=circle.replace(
                    position=new_circle_positions,
                    velocity=new_circle_velocities,
                    rotation=new_circle_rotations,
                    angular_velocity=new_circle_ang_velocities,
                ),
                polygon=polygon.replace(
                    position=new_polygon_positions,
                    velocity=new_polygon_velocities,
                    rotation=new_polygon_rotations,
                    angular_velocity=new_polygon_ang_velocities,
                ),
                timestep=0,
                last_distance=-1.0,
            )

        return reset_with_level

    data_cfg = DataKinetixEntitiesConfig(
        env_cfg=None,
        level_path=level_path,
        n_episodes=n_episodes,
        max_timesteps=128,
        rollout_unroll=1,
        batch_size=batch_size,
        normalize='standardize',
        delta=True,
        seed=0,
        use_polygons=True,
        use_circles=True,
        use_joints=False,
        use_thrusters=False,
        reset_func=reset_func,
        val_chunk_len=128,
        filter_static_polygons=True,
    )
    return data_cfg


def create_train_config(
    *,
    model_config,
    data_cfg,
    weight_decay,
    loss_space,
    n_balls,
    n_rectangles,
    seed,
    loss='l2',
    sequence_len=1,
    epochs_override=None,
    log_every_override=None,
    group_override=None,
    project_override=None,
):
    epochs = epochs_override
    if epochs is None:
        if data_cfg.n_episodes == 1000:
            epochs = 10000
        else:
            epochs = 5000

    log_every = log_every_override if log_every_override is not None else 100
    group = group_override or 'mixed_balls_rectangles_results'
    project = project_override or 'soft_equivariance_kinetix'

    return TrainCfg(
        seed=seed,
        model=model_config,
        data=data_cfg,
        epochs=epochs,
        eval_rollout_len=100,
        log_every=log_every,
        log_embed_roundtrip_video=True,
        project=project,
        group=group,
        learning_rate=5e-4,
        weight_decay=weight_decay,
        log_pixel_rollouts=True,
        pixel_rollout_mode='episodes',
        num_pixel_rollouts=3,
        loss_space=loss_space,
        loss=loss,
        mv_compare='plain',
        sequence_len=sequence_len,
        extra=dict(n_balls=n_balls, n_rectangles=n_rectangles),
    )


def create_clifford_config(
    *,
    linear_layer,
    n_episodes,
    n_balls,
    n_rectangles,
    seed,
    batch_size=128,
    **train_overrides,
):
    data_cfg = create_data_config(
        n_episodes=n_episodes,
        n_balls=n_balls,
        n_rectangles=n_rectangles,
        batch_size=batch_size,
    )
    ds_preview = DataKinetixEntities(data_cfg)
    shapes = ds_preview.shape_info

    geom_cfg = KinGeomCfg(
        pos_kind=SpatialKind.DUAL.value,
        vel_kind=SpatialKind.DUAL.value,
        dual_variant=DualVariant.CORRECT.value,
        vel_const=VelConst.E12.value,
        add_rotor_mv=True,
        include_polygon_vertices=True,
        angvel_mode=AngVelMode.ROTOR,
        include_position=True,
        include_velocity=True,
        include_roles=False,
        include_scalars=False,
        include_triangle_flag=False,
    )
    embed_fn, extract_fn, D_check = get_kinetix_flat_functions(
        env_params=ds_preview.env_params,
        static_env_params=ds_preview.static_env_params,
        **shapes,
        cfg=geom_cfg,
    )

    model_config = CliffordModelConfig(
        embed=embed_fn,
        extract=extract_fn,
        layer_norm=True,
        widths=[128, 128],
        act_dim=1,
        linear_layer=linear_layer,
        return_mv=True,
    )

    return create_train_config(
        model_config=model_config,
        data_cfg=data_cfg,
        weight_decay=1e-7,
        loss_space='mv',
        n_balls=n_balls,
        n_rectangles=n_rectangles,
        seed=seed,
        **train_overrides,
    )


def create_transformer_config(
    *,
    weight_decay,
    num_blocks,
    num_heads,
    hidden_channels,
    linear_layer,
    n_episodes,
    n_balls,
    n_rectangles,
    sequence_len,
    seed,
    batch_size=128,
    **train_overrides,
):
    data_cfg = create_data_config(
        n_episodes=n_episodes,
        n_balls=n_balls,
        n_rectangles=n_rectangles,
        batch_size=batch_size,
    )
    ds_preview = DataKinetixEntities(data_cfg)
    shapes = ds_preview.shape_info

    geom_cfg = KinGeomCfg(
        pos_kind=SpatialKind.DUAL.value,
        vel_kind=SpatialKind.DUAL.value,
        dual_variant=DualVariant.CORRECT.value,
        vel_const=VelConst.E12.value,
        add_rotor_mv=True,
        include_polygon_vertices=True,
        angvel_mode=AngVelMode.ROTOR,
        include_position=True,
        include_velocity=True,
        include_roles=False,
        include_scalars=False,
        include_triangle_flag=False,
    )
    embed_fn, extract_fn, D_check = get_kinetix_flat_functions(
        env_params=ds_preview.env_params,
        static_env_params=ds_preview.static_env_params,
        **shapes,
        cfg=geom_cfg,
    )
    token_layout = build_entity_token_layout(
        shape_info=shapes,
        env_params=ds_preview.env_params,
        static_env_params=ds_preview.static_env_params,
        cfg=geom_cfg,
    )
    basis = default_basis()
    probe_mv = embed_fn(jnp.zeros((1, D_check), dtype=jnp.float32), basis)
    token_layout.validate_total_mv(probe_mv.shape[1])

    def transformer_embed(x, basis):
        mv = embed_fn(x, basis)
        return entity_tokens_from_flat(mv, token_layout)

    def transformer_extract(tokens, basis):
        mv_flat = entity_tokens_to_flat(tokens, token_layout)
        return extract_fn(mv_flat, basis)

    model_config = CliffordTransformerModelConfig(
        num_blocks=num_blocks,
        num_heads=num_heads,
        dim_in=token_layout.mv_channels,
        hidden_channels=hidden_channels,
        embed=transformer_embed,
        extract=transformer_extract,
        linear_layer=linear_layer,
        return_mv=True,
        max_seq_len=sequence_len,
    )
    LOG.info(f'linear layer {linear_layer}')
    return create_train_config(
        model_config=model_config,
        data_cfg=data_cfg,
        weight_decay=weight_decay,
        loss_space='mv',
        n_balls=n_balls,
        n_rectangles=n_rectangles,
        sequence_len=sequence_len,
        seed=seed,
        **train_overrides,
    )


def create_vanilla_transformer_config(
    *,
    num_blocks,
    num_heads,
    hidden_channels,
    weight_decay,
    n_episodes,
    n_balls,
    n_rectangles,
    sequence_len,
    seed,
    batch_size=128,
    **train_overrides,
):
    data_cfg = create_data_config(
        n_episodes=n_episodes,
        n_balls=n_balls,
        n_rectangles=n_rectangles,
        batch_size=batch_size,
    )
    ds = DataKinetixEntities(data_cfg)

    model_cfg = VanillaTransformerModelConfig(
        num_blocks=num_blocks,
        num_heads=num_heads,
        dim_in=1,
        hidden_channels=hidden_channels,
        shape_info=ds.shape_info,
        max_seq_len=sequence_len,
    )
    return create_train_config(
        model_config=model_cfg,
        data_cfg=data_cfg,
        weight_decay=weight_decay,
        loss_space='raw',
        n_balls=n_balls,
        n_rectangles=n_rectangles,
        sequence_len=sequence_len,
        seed=seed,
        **train_overrides,
    )


def create_mlp_config(
    *,
    width_scale=1.0,
    n_episodes,
    n_balls,
    n_rectangles,
    seed,
    batch_size=128,
    **train_overrides,
):
    mlp_widths = [int(hd * math.sqrt(8)) for hd in [int(width_scale * 128), int(width_scale * 128)]]
    model_cfg = MLPConfig(widths=mlp_widths)
    return create_train_config(
        model_config=model_cfg,
        data_cfg=create_data_config(
            n_episodes=n_episodes,
            n_balls=n_balls,
            n_rectangles=n_rectangles,
            batch_size=batch_size,
        ),
        weight_decay=3e-6,
        loss_space='raw',
        n_balls=n_balls,
        n_rectangles=n_rectangles,
        seed=seed,
        **train_overrides,
    )


def adjoint_linear_with_reverse(*args, **kwargs):
    return CliffordAdjointLinear(*args, **kwargs, use_reverse_sandwich=True)


def create_configs():
    transformer_grid = dict(
        num_blocks=[5, 10],
        num_heads=[8],
        hidden_channels=[24],
        linear_layer=[CliffordEquiLinear],
        weight_decay=[1e-7],
        n_episodes=[100],
        sequence_len=[1, 2],
        seed=[0, 1],
    )
    clifford_grid = dict(
        linear_layer=[CliffordEquiLinear],
        n_episodes=[100],
        seed=[0, 1],
    )
    vanilla_transformer_grid = dict(
        num_blocks=[10],
        num_heads=[8],
        hidden_channels=[64],
        weight_decay=[1e-7],
        n_episodes=[1000],
        sequence_len=[1, 2],
        seed=[0, 1],
    )
    mlp_grid = dict(
        width_scale=[1.0, 5.0],
        n_episodes=[1000],
        seed=[0, 1],
    )

    transformer_configs = []
    clifford_configs = []
    vanilla_transformer_configs = []
    mlp_configs = []

    for n_balls, n_rectangles in MIXED_LEVELS:
        partial_kwargs = dict(n_balls=n_balls, n_rectangles=n_rectangles)
        transformer_configs.extend(
            get_config_grid(
                partial(create_transformer_config, **partial_kwargs),
                transformer_grid,
            )
        )
        clifford_configs.extend(
            get_config_grid(
                partial(create_clifford_config, **partial_kwargs),
                clifford_grid,
            )
        )
        vanilla_transformer_configs.extend(
            get_config_grid(
                partial(create_vanilla_transformer_config, **partial_kwargs),
                vanilla_transformer_grid,
            )
        )
        mlp_configs.extend(
            get_config_grid(
                partial(create_mlp_config, **partial_kwargs),
                mlp_grid,
            )
        )

    return vanilla_transformer_configs + transformer_configs + mlp_configs + clifford_configs


def run(config):
    import os

    print('hostname: ', os.uname()[1])
    train_from_config(config)


if __name__ == '__main__':
    print('Starting...')
    for config in create_configs():
        run(config())

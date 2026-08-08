import math
from pathlib import Path
import jax.random as jr
import jax.numpy as jnp

from tools.log import LOG
from kinetix.environment.env_state import EnvState
from tools.config import get_config_grid
from lib.jax.clifford.gatr import CliffordTransformerModelConfig
from lib.jax.clifford.clifford import (
    CliffordAdjointLinear,
    CliffordLinear,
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


def get_embed(_embed_type):
    # Placeholder; overwritten once the entity dataset defines embed/extract.
    def embed(obs, _basis):
        return obs

    return embed


def get_extract(_embed_type):
    # Placeholder; overwritten once the entity dataset defines embed/extract.
    def extract(obs, _basis):
        return obs

    return extract


def create_data_config(*, n_episodes: int, n_rectangles: int, batch_size: int = 128):
    def reset_func(level: EnvState):
        def reset_with_level(rng):
            new_level = level.replace(
                polygon=level.polygon.replace(
                    position=jnp.concat(
                        [
                            level.polygon.position[:4],
                            jr.uniform(rng, shape=(n_rectangles, 2), minval=0.5, maxval=5.0),
                        ],
                        axis=0,
                    )
                ).replace(
                    velocity=jnp.concat(
                        [
                            level.polygon.velocity[:4],
                            jr.uniform(rng, shape=(n_rectangles, 2), minval=-5.0, maxval=5.0),
                        ],
                        axis=0,
                    )
                )
            )
            return new_level

        return reset_with_level

    data_cfg = DataKinetixEntitiesConfig(
        env_cfg=None,
        level_path=Path(f'src/experiments/envs/{n_rectangles}rectangles.json')
        .resolve()
        .as_posix(),
        n_episodes=n_episodes,
        max_timesteps=128,
        rollout_unroll=1,
        batch_size=batch_size,
        normalize='standardize',
        delta=True,
        seed=0,
        use_polygons=True,
        use_circles=False,
        use_joints=False,
        use_thrusters=False,
        reset_func=reset_func,
        val_chunk_len=128,
        filter_static_polygons=True,
    )
    return data_cfg


def create_clifford_config(linear_layer, n_episodes, n_rectangles, seed):
    ds_preview = DataKinetixEntities(
        create_data_config(n_episodes=n_episodes, n_rectangles=n_rectangles)
    )
    shapes = ds_preview.shape_info

    geom_cfg = KinGeomCfg(
        pos_kind=SpatialKind.DUAL.value,
        vel_kind=SpatialKind.DUAL.value,
        dual_variant=DualVariant.CORRECT.value,
        vel_const=VelConst.E12.value,
        add_rotor_mv=True,  # rotor for angle
        include_polygon_vertices=True,  # no vertices
        angvel_mode=AngVelMode.ROTOR,  # rotor for omega
        include_position=True,
        include_velocity=True,
        include_roles=False,  # no roles
        include_scalars=False,  # no scalars
        include_triangle_flag=False,  # no triangle flag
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
        data_cfg=create_data_config(n_episodes=n_episodes, n_rectangles=n_rectangles),
        weight_decay=1e-7,
        loss_space='mv',
        n_rectangles=n_rectangles,
        seed=seed,
    )


def create_transformer_config(
    weight_decay,
    num_blocks,
    num_heads,
    hidden_channels,
    linear_layer,
    n_episodes,
    n_rectangles,
    sequence_len,
    seed,
):
    ds_preview = DataKinetixEntities(
        create_data_config(n_episodes=n_episodes, n_rectangles=n_rectangles)
    )
    shapes = ds_preview.shape_info

    geom_cfg = KinGeomCfg(
        pos_kind=SpatialKind.DUAL.value,
        vel_kind=SpatialKind.DUAL.value,
        dual_variant=DualVariant.CORRECT.value,
        vel_const=VelConst.E12.value,
        add_rotor_mv=True,  # rotor for angle
        include_polygon_vertices=True,  # no vertices
        angvel_mode=AngVelMode.ROTOR,  # rotor for omega
        include_position=True,
        include_velocity=True,
        include_roles=False,  # no roles
        include_scalars=False,  # no scalars
        include_triangle_flag=False,  # no triangle flag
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
        data_cfg=create_data_config(n_episodes=n_episodes, n_rectangles=n_rectangles),
        weight_decay=1e-7,
        loss_space='mv',
        n_rectangles=n_rectangles,
        sequence_len=sequence_len,
        seed=seed,
    )


def create_train_config(
    *,
    model_config,
    data_cfg,
    weight_decay,
    loss_space,
    n_rectangles,
    seed,
    loss='l2',
    sequence_len=1,
):
    epochs = None
    if data_cfg.n_episodes == 1000:
        epochs = 10000
    else:
        epochs = 5000

    return TrainCfg(
        seed=seed,
        model=model_config,
        data=data_cfg,
        epochs=epochs,
        eval_rollout_len=100,
        log_every=200,
        log_embed_roundtrip_video=True,
        project='soft_geometry',
        group='multi_rectangle_results_nonequi',
        learning_rate=5e-4,
        weight_decay=weight_decay,
        log_pixel_rollouts=True,
        pixel_rollout_mode='episodes',
        num_pixel_rollouts=3,
        loss_space=loss_space,
        loss=loss,
        mv_compare='plain',
        sequence_len=sequence_len,
        extra=dict(n_rectangles=n_rectangles),
    )


def create_mlp_config(*, width_scale=1.0, n_episodes, n_rectangles, seed):
    mlp_widths = [int(hd * math.sqrt(8)) for hd in [int(width_scale * 128), int(width_scale * 128)]]
    model_cfg = MLPConfig(widths=mlp_widths)
    return create_train_config(
        model_config=model_cfg,
        data_cfg=create_data_config(n_episodes=n_episodes, n_rectangles=n_rectangles),
        weight_decay=3e-6,
        loss_space='raw',
        n_rectangles=n_rectangles,
        seed=seed,
    )


def create_vanilla_transformer_config(
    *,
    width_scale=1.0,
    num_blocks,
    num_heads,
    hidden_channels,
    weight_decay,
    n_episodes,
    n_rectangles,
    sequence_len,
    seed,
):
    ds = DataKinetixEntities(create_data_config(n_episodes=n_episodes, n_rectangles=n_rectangles))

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
        data_cfg=create_data_config(n_episodes=n_episodes, n_rectangles=n_rectangles),
        weight_decay=weight_decay,
        loss_space='raw',
        n_rectangles=n_rectangles,
        sequence_len=sequence_len,
        seed=seed,
    )


def adjoint_linear_with_reverse(*args, **kwargs):
    return CliffordAdjointLinear(*args, **kwargs, use_reverse_sandwich=True)


def create_configs():
    transformer_grid = dict(
        num_blocks=[5, 10],
        num_heads=[8],
        hidden_channels=[16 + 8],
        linear_layer=[CliffordLinear, adjoint_linear_with_reverse, CliffordEquiLinear],
        weight_decay=[1e-7],
        n_episodes=[100],
        n_rectangles=[10],
        sequence_len=[1, 2],
        seed=[0, 1],
    )  # 24
    clifford_grid = dict(
        linear_layer=[CliffordLinear, CliffordEquiLinear, adjoint_linear_with_reverse],
        n_episodes=[100],
        n_rectangles=[10],
        seed=[0, 1],
    )  # 6
    vanilla_transformer_grid = dict(
        num_blocks=[5, 10],
        num_heads=[8],
        hidden_channels=[64],
        weight_decay=[1e-7],
        n_episodes=[100],
        n_rectangles=[10],
        sequence_len=[1, 2],
        seed=[0, 1],
    )  # 8
    mlp_grid = dict(
        width_scale=[1.0, 5.0],
        n_episodes=[100],
        n_rectangles=[10],
        seed=[0, 1],
    )  # 4
    transformer_configs = get_config_grid(create_transformer_config, transformer_grid)
    mlp_configs = get_config_grid(create_mlp_config, mlp_grid)
    clifford_configs = get_config_grid(create_clifford_config, clifford_grid)
    vanilla_transformer_configs = get_config_grid(
        create_vanilla_transformer_config, vanilla_transformer_grid
    )
    return transformer_configs + vanilla_transformer_configs + mlp_configs + clifford_configs


def run(config):
    import os

    print('hostname: ', os.uname()[1])
    train_from_config(config)


if __name__ == '__main__':
    print('Starting...')
    for config in create_configs():
        run(config())

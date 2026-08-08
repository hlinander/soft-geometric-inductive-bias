import argparse
import json
import math
from pathlib import Path

import jax.random as jr
import jax.numpy as jnp

from lib.jax.clifford.clifford import (
    CliffordModelConfig,
    CliffordLinear,
    CliffordEquiLinear,
    CliffordAdjointLinear,
)
from lib.jax.clifford.gatr import CliffordTransformerModelConfig
from lib.jax.models.transformer import VanillaTransformerModelConfig
from clifford.mlp_jax import MLPConfig
from experiments.kinetix_entities_dataset import (
    DataKinetixEntitiesConfig,
    DataKinetixEntities,
)
from experiments.train_and_eval_kinetix import (
    Config as TrainCfg,
    train_from_config,
)
from experiments.utils import (
    SpatialKind,
    DualVariant,
    VelConst,
    AngVelMode,
    KinetixConfig as KinGeomCfg,
    get_kinetix_flat_functions,
    build_entity_token_layout,
    entity_tokens_from_flat,
    entity_tokens_to_flat,
)


_CLIFFORD_BLADES_PATH = Path(__file__).resolve().parents[1] / 'lib/clifford_110_blades.json'
with open(_CLIFFORD_BLADES_PATH, 'r') as _blade_file:
    _CLIFFORD_BASIS_TEMPLATE = {
        tuple(blade): idx for idx, blade in enumerate(json.load(_blade_file))
    }


def make_default_circle_reset_randomizer(
    pos_delta: float,
    vel_scale: float,
    rot_delta: float,
    ang_vel_scale: float,
):
    """Return a reset_func compatible with dataset configs that jitters circle pose."""

    def reset_factory(level):
        def reset(rng):
            pos_key, vel_key, rot_key, ang_key = jr.split(rng, 4)
            circle = level.circle

            new_pos = circle.position + jr.uniform(
                pos_key,
                shape=circle.position.shape,
                minval=-pos_delta,
                maxval=pos_delta,
            )
            new_vel = jr.normal(vel_key, shape=circle.velocity.shape) * vel_scale
            new_rot = circle.rotation + jr.uniform(
                rot_key,
                shape=circle.rotation.shape,
                minval=-rot_delta,
                maxval=rot_delta,
            )
            new_ang = jr.normal(ang_key, shape=circle.angular_velocity.shape) * ang_vel_scale

            circle_updated = circle.replace(
                position=new_pos,
                velocity=new_vel,
                rotation=new_rot,
                angular_velocity=new_ang,
            )
            return level.replace(circle=circle_updated, timestep=0, last_distance=-1.0)

        return reset

    return reset_factory


def build_parser():
    p = argparse.ArgumentParser(description='Train Clifford/MLP on Kinetix next-step prediction')
    p.add_argument('--level_path', type=str, default='src/experiments/envs/4balls.json')
    p.add_argument('--epochs', type=int, default=10000)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--n_episodes', type=int, default=8)
    p.add_argument('--max_timesteps', type=int, default=64)
    p.add_argument('--rollout_unroll', type=int, default=8)
    p.add_argument('--num_polygons', type=int, default=6)
    p.add_argument('--num_circles', type=int, default=2)
    p.add_argument('--num_joints', type=int, default=2)
    p.add_argument('--num_thrusters', type=int, default=2)
    p.add_argument('--num_motor_bindings', type=int, default=4)
    p.add_argument('--num_thruster_bindings', type=int, default=2)
    p.add_argument('--frame_skip', type=int, default=1)
    p.add_argument(
        '--no_reset_randomization',
        action='store_true',
        help='Disable randomized resets (default adds jitter to circle pose/velocity).',
    )
    p.add_argument(
        '--reset_pos_delta',
        type=float,
        default=0.5,
        help='Uniform position jitter range (± value) for circle centers.',
    )
    p.add_argument(
        '--reset_vel_scale',
        type=float,
        default=0.15,
        help='Std-dev for sampled circle linear velocities.',
    )
    p.add_argument(
        '--reset_rot_delta',
        type=float,
        default=math.pi / 4,
        help='Uniform rotation jitter (± value, radians).',
    )
    p.add_argument(
        '--reset_angvel_scale',
        type=float,
        default=0.5,
        help='Std-dev for sampled circle angular velocities.',
    )

    p.add_argument(
        '--kin-pos-kind', choices=[k.value for k in SpatialKind], default=SpatialKind.DUAL.value
    )
    p.add_argument(
        '--kin-vel-kind', choices=[k.value for k in SpatialKind], default=SpatialKind.DUAL.value
    )
    p.add_argument(
        '--kin-dual-variant',
        choices=[v.value for v in DualVariant],
        default=DualVariant.CORRECT.value,
    )
    p.add_argument(
        '--kin-vel-const', choices=[v.value for v in VelConst], default=VelConst.E12.value
    )
    p.add_argument('--kin-add-rotor-mv', action='store_true')
    p.add_argument('--kin-no-vertices', action='store_true')
    p.add_argument(
        '--kin-angvel', choices=[m.value for m in AngVelMode], default=AngVelMode.BIVECTOR.value
    )

    p.add_argument('--kin-no-position', action='store_true')
    p.add_argument('--kin-no-velocity', action='store_true')
    p.add_argument('--kin-no-roles', action='store_true')
    p.add_argument('--kin-no-scalars', action='store_true')
    p.add_argument('--kin-no-triangle-flag', action='store_true')

    p.add_argument('--no-polygons', action='store_true')
    p.add_argument('--no-circles', action='store_true')
    p.add_argument('--no-joints', action='store_true')
    p.add_argument('--no-thrusters', action='store_true')
    p.add_argument(
        '--filter-static-polygons',
        action='store_true',
        help='Drop static (zero inverse-mass) polygons such as walls/floors from the model inputs.',
    )

    p.add_argument(
        '--model',
        type=str,
        choices=[
            'clifford_linear',
            'clifford_adjoint',
            'clifford_equi_linear',
            'mlp',
            'clifford_bilinear',
            'clifford_transformer',
            'transformer',
        ],
        default='clifford_adjoint',
    )
    p.add_argument('--widths', type=int, nargs='+', default=[128, 128])
    p.add_argument('--act_dim', type=int, default=1)

    p.add_argument('--transformer-num-blocks', type=int, default=10)
    p.add_argument('--transformer-num-heads', type=int, default=8)
    p.add_argument('--transformer-hidden-channels', type=int, default=8)
    p.add_argument(
        '--transformer-positional',
        choices=['learned', 'sincos'],
        default='learned',
        help='Positional embedding type for the vanilla transformer backbone.',
    )
    p.add_argument(
        '--transformer-linear',
        choices=['clifford_linear', 'clifford_adjoint', 'clifford_equi_linear'],
        default='clifford_adjoint',
        help='Linear layer used inside transformer attention blocks.',
    )
    p.add_argument(
        '--transformer-use-reverse',
        action='store_true',
        help='Use reverse-sandwich variant for CliffordAdjointLinear inside transformer.',
    )

    p.add_argument('--loss_space', choices=['raw', 'mv'], default='raw')
    p.add_argument('--mv_metric', choices=['l1', 'l2', 'clifford'], default='l2')
    p.add_argument('--mv_compare', choices=['plain', 'compose'], default='plain')

    p.add_argument(
        '--normalize', type=str, choices=['none', 'standardize', 'minmax'], default='standardize'
    )
    p.add_argument('--learning_rate', type=float, default=5e-4)
    p.add_argument('--weight_decay', type=float, default=3e-6)
    p.add_argument('--delta', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--log_every', type=int, default=100)
    p.add_argument('--log_embed_roundtrip_video', action='store_true')
    p.add_argument(
        '--log_dataset_videos',
        action='store_true',
        help='Generate & log train/val dataset videos to W&B at startup (slow). Off by default.',
    )

    p.add_argument(
        '--log_pixel_rollouts',
        action='store_true',
        help='Log predicted vs GT pixel rollouts during eval.',
    )
    p.add_argument(
        '--eval_rollout_len',
        type=int,
        default=20,
        help='Length (in frames) of evaluation rollouts (both line plots and pixel videos).',
    )
    p.add_argument(
        '--num_pixel_rollouts',
        type=int,
        default=1,
        help='Number of pixel rollout videos to log per eval (one video per window).',
    )
    p.add_argument(
        '--pixel_rollout_mode',
        choices=['episodes', 'subsequences'],
        default='episodes',
        help="How to pick rollout windows: 'episodes' (t0=0 per episode) or 'subsequences' (staggered t0).",
    )
    p.add_argument(
        '--pixel_rollout_stride',
        type=int,
        default=16,
        help='Stride (in frames) between subsequence starts when mode=subsequences.',
    )
    p.add_argument(
        '--inv_freq',
        '-if',
        type=float,
        default=100.0,
        help='Inverse frequency base for sine/cosine positional embeddings.',
    )
    p.add_argument(
        '--sequence_len',
        type=int,
        default=1,
        help='Sequence length for training batches (1 for single-step).',
    )
    p.add_argument(
        '--val_sequence_len',
        type=int,
        default=None,
        help='Sequence length for validation batches (defaults to training length if unset).',
    )
    p.add_argument('--project', type=str, default='soft_geometric_inductive_bias')

    return p


def main(**kwargs):
    args = argparse.Namespace(**kwargs) if kwargs else build_parser().parse_args()

    linear_layer_registry = {
        'clifford_linear': CliffordLinear,
        'clifford_adjoint': CliffordAdjointLinear,
        'clifford_equi_linear': CliffordEquiLinear,
    }

    def resolve_linear_layer(name: str, *, use_reverse: bool = False):
        if name not in linear_layer_registry:
            raise ValueError(f'Unknown Clifford linear layer: {name}')

        if name == 'clifford_adjoint' and use_reverse:

            def linear_layer(*layer_args, **layer_kwargs):
                return CliffordAdjointLinear(*layer_args, **layer_kwargs, use_reverse_sandwich=True)

            return linear_layer

        return linear_layer_registry[name]

    reset_func = (
        None
        if args.no_reset_randomization
        else make_default_circle_reset_randomizer(
            args.reset_pos_delta,
            args.reset_vel_scale,
            args.reset_rot_delta,
            args.reset_angvel_scale,
        )
    )

    data_cfg = DataKinetixEntitiesConfig(
        env_cfg=None,
        level_path=args.level_path,
        n_episodes=args.n_episodes,
        max_timesteps=args.max_timesteps,
        rollout_unroll=args.rollout_unroll,
        batch_size=args.batch_size,
        normalize=args.normalize,
        delta=args.delta,
        seed=args.seed,
        use_polygons=not args.no_polygons,
        use_circles=not args.no_circles,
        use_joints=not args.no_joints,
        use_thrusters=not args.no_thrusters,
        reset_func=reset_func,
        filter_static_polygons=bool(args.filter_static_polygons),
    )

    preview_models = set(linear_layer_registry) | {
        'clifford_bilinear',
        'clifford_transformer',
        'transformer',
    }
    ds_preview = None
    shapes = None
    embed_fn = None
    extract_fn = None
    token_layout = None
    mv_dim = None
    input_dim = None
    kin_cfg = None
    if args.model in preview_models:
        ds_preview = DataKinetixEntities(data_cfg)
        shapes = ds_preview.shape_info  # dict: nP,Dp,nC,Dc,nJ,Dj,nT,Dt
        input_dim = ds_preview.data_spec().input_shape[0]

        if args.model.startswith('clifford'):
            kin_cfg = KinGeomCfg(
                pos_kind=SpatialKind(args.kin_pos_kind),
                vel_kind=SpatialKind(args.kin_vel_kind),
                dual_variant=DualVariant(args.kin_dual_variant),
                vel_const=VelConst(args.kin_vel_const),
                add_rotor_mv=bool(args.kin_add_rotor_mv),
                include_polygon_vertices=not args.kin_no_vertices,
                angvel_mode=AngVelMode(args.kin_angvel),
                include_position=not args.kin_no_position,
                include_velocity=not args.kin_no_velocity,
                include_roles=not args.kin_no_roles,
                include_scalars=not args.kin_no_scalars,
                include_triangle_flag=not args.kin_no_triangle_flag,
            )
            embed_fn, extract_fn, D_check = get_kinetix_flat_functions(
                env_params=ds_preview.env_params,
                static_env_params=ds_preview.static_env_params,
                **shapes,  # nP,Dp,nC,Dc,nJ,Dj,nT,Dt
                cfg=kin_cfg,
            )
            assert D_check == input_dim, (D_check, input_dim)

        if args.model == 'clifford_transformer':
            token_layout = build_entity_token_layout(
                shape_info=shapes,
                env_params=ds_preview.env_params,
                static_env_params=ds_preview.static_env_params,
                cfg=kin_cfg,
            )

            probe_mv = embed_fn(
                jnp.zeros((1, input_dim), dtype=jnp.float32), _CLIFFORD_BASIS_TEMPLATE
            )
            token_layout.validate_total_mv(probe_mv.shape[1])

            mv_channels = token_layout.mv_channels
            mv_dim = mv_channels
    if args.model in linear_layer_registry:
        Linear = linear_layer_registry[args.model]
        model_cfg = CliffordModelConfig(
            widths=list(args.widths),
            act_dim=args.act_dim,
            embed=embed_fn,
            extract=extract_fn,
            linear_layer=Linear,
            return_mv=(args.loss_space == 'mv'),
            skip_extract=(args.loss_space == 'mv') and not args.log_pixel_rollouts,
        )

    elif args.model == 'clifford_transformer':
        linear_layer = resolve_linear_layer(
            args.transformer_linear, use_reverse=args.transformer_use_reverse
        )

        def transformer_embed(x, basis):
            mv = embed_fn(x, basis)
            return entity_tokens_from_flat(mv, token_layout)

        def transformer_extract(mv_tokens, basis):
            mv_flat = entity_tokens_to_flat(mv_tokens, token_layout)
            return extract_fn(mv_flat, basis)

        model_cfg = CliffordTransformerModelConfig(
            num_blocks=args.transformer_num_blocks,
            num_heads=args.transformer_num_heads,
            dim_in=mv_dim,
            hidden_channels=args.transformer_hidden_channels,
            max_seq_len=max(1, args.sequence_len),
            inv_freq=args.inv_freq,
            embed=transformer_embed,
            extract=transformer_extract,
            linear_layer=linear_layer,
            return_mv=(args.loss_space == 'mv'),
            skip_extract=(args.loss_space == 'mv') and not args.log_pixel_rollouts,
        )

    elif args.model == 'transformer':
        if ds_preview is None or shapes is None:
            ds_preview = DataKinetixEntities(data_cfg)
            shapes = ds_preview.shape_info
        input_dim = ds_preview.data_spec().input_shape[0]
        model_cfg = VanillaTransformerModelConfig(
            num_blocks=args.transformer_num_blocks,
            num_heads=args.transformer_num_heads,
            dim_in=input_dim,
            hidden_channels=args.transformer_hidden_channels,
            max_seq_len=max(1, args.sequence_len),
            shape_info=shapes,
            position_embedding=args.transformer_positional,
            inv_freq=args.inv_freq,
        )

    else:
        mlp_widths = [int(hd * math.sqrt(8)) for hd in args.widths]
        model_cfg = MLPConfig(widths=mlp_widths)

    train_cfg = TrainCfg(
        model=model_cfg,
        data=data_cfg,
        epochs=args.epochs,
        log_every=args.log_every,
        log_embed_roundtrip_video=args.log_embed_roundtrip_video,
        log_dataset_videos=args.log_dataset_videos,
        log_pixel_rollouts=args.log_pixel_rollouts,
        eval_rollout_len=args.eval_rollout_len,
        project=args.project,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        loss_space=args.loss_space,
        mv_metric=args.mv_metric,
        mv_compare=args.mv_compare,
        num_pixel_rollouts=args.num_pixel_rollouts,
        pixel_rollout_mode=args.pixel_rollout_mode,
        pixel_rollout_stride=args.pixel_rollout_stride,
        sequence_len=args.sequence_len,
        val_sequence_len=args.val_sequence_len,
    )

    train_from_config(train_cfg)


if __name__ == '__main__':
    main()

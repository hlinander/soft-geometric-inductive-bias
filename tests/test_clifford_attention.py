import pytest

import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import jax
import optax
from lib.jax.clifford.gatr import CliffordAttention, CliffordTransformer
from lib.jax.clifford.gatr import (
    CliffordAttention,
    CliffordTransformerModelConfig,
    CliffordTransformerModel,
    block_causal_mask,
)
from lib.jax.utils.attention import sinusoidal_pe

from lib.jax.clifford.clifford import DataSpec, CliffordAdjointLinear, CliffordLinear
from experiments.utils import (
    entity_tokens_from_flat,
    entity_tokens_to_flat,
    build_entity_token_layout,
    get_kinetix_flat_functions,
    KinetixConfig,
    SpatialKind,
    DualVariant,
    VelConst,
    AngVelMode,
)
from experiments.utils.feature_select import (
    _Layout,
    _circle_slices,
    _polygon_slices,
    _joint_slices,
    _thruster_slices,
)


class _DummyEnvParams:
    num_shape_roles = 0


class _DummyStaticEnvParams:
    max_polygon_vertices = 0
    num_motor_bindings = 0
    num_thruster_bindings = 0
    num_joint_colours = 0


def make_gatr_embed_extract_fns():
    """Construct Kinetix-flavoured (embed, extract) fns plus metadata for tests.

    The helpers mirror the production Kinetix pipeline: we synthesise a tiny environment
    (one polygon, circle, joint, thruster), run it through `get_kinetix_flat_functions`
    to obtain Euclidean→MV conversions, and build a matching `EntityTokenLayout` so the
    tests exercise the same reshape logic as the training scripts.
    Returns
    -------
    embed : Callable
        Maps `(B, D)` Euclidean features to `(B, tokens, mv_channels, 8)` multivectors.
    extract : Callable
        Inverse mapping that collapses MV tokens back to Euclidean features.
    total_dim : int
        Width of the flattened Euclidean feature vector produced by the synthetic env.
    layout : EntityTokenLayout
        Token layout describing how MV buffers are regrouped per-entity.
    """
    env_params = _DummyEnvParams()
    static_env = _DummyStaticEnvParams()
    cfg = KinetixConfig(
        pos_kind=SpatialKind.DUAL,
        vel_kind=SpatialKind.DUAL,
        dual_variant=DualVariant.CORRECT,
        vel_const=VelConst.E12,
        include_position=True,
        include_velocity=True,
        add_rotor_mv=False,
        angvel_mode=AngVelMode.BIVECTOR,
        include_polygon_vertices=False,
        include_roles=False,
        include_scalars=False,
        include_triangle_flag=False,
    )

    layout_meta = _Layout(
        n_roles=int(env_params.num_shape_roles),
        max_polygon_vertices=int(static_env.max_polygon_vertices),
        n_motor_bindings=int(static_env.num_motor_bindings),
        n_thruster_bindings=int(static_env.num_thruster_bindings),
        n_joint_colours=int(static_env.num_joint_colours),
    )

    def _slice_extent(slc):
        if isinstance(slc, slice):
            return slc.stop
        return slc + 1

    circle_dim = max(_slice_extent(slc) for slc in _circle_slices(layout_meta))
    polygon_dim = max(_slice_extent(slc) for slc in _polygon_slices(layout_meta))
    joint_dim = max(_slice_extent(slc) for slc in _joint_slices(layout_meta))
    thruster_dim = max(_slice_extent(slc) for slc in _thruster_slices(layout_meta))

    shape_info = dict(
        nP=1,
        Dp=polygon_dim,
        nC=1,
        Dc=circle_dim,
        nJ=1,
        Dj=joint_dim,
        nT=1,
        Dt=thruster_dim,
    )

    embed_flat, extract_flat, total_dim = get_kinetix_flat_functions(
        env_params=env_params,
        static_env_params=static_env,
        nP=shape_info['nP'],
        Dp=shape_info['Dp'],
        nC=shape_info['nC'],
        Dc=shape_info['Dc'],
        nJ=shape_info['nJ'],
        Dj=shape_info['Dj'],
        nT=shape_info['nT'],
        Dt=shape_info['Dt'],
        cfg=cfg,
    )

    layout = build_entity_token_layout(
        shape_info=shape_info,
        env_params=env_params,
        static_env_params=static_env,
        cfg=cfg,
    )

    def embed(obs, basis):
        obs = jnp.asarray(obs)
        lead = tuple(obs.shape[:-1])
        flat_obs = obs.reshape(-1, total_dim)  # flatten leading dims -> (*prod(lead), D)
        mv_flat = embed_flat(flat_obs, basis)  # (*prod(lead), total_mv, 8)
        mv_tokens = entity_tokens_from_flat(mv_flat, layout)  # regroup by entity/token
        return mv_tokens.reshape(
            *lead,
            layout.num_entities,
            layout.mv_channels,
            mv_flat.shape[-1],
        )

    def extract(mv_tokens, basis):
        mv_tokens = jnp.asarray(mv_tokens)
        lead = tuple(mv_tokens.shape[:-3])
        mv_tokens_flat = mv_tokens.reshape(
            -1, layout.num_entities, layout.mv_channels, mv_tokens.shape[-1]
        )  # collapse leading dims for inverse scatter
        mv_flat = entity_tokens_to_flat(mv_tokens_flat, layout)  # (B, total_mv, 8)
        flat_obs = extract_flat(mv_flat, basis)  # back to (B, D)
        return flat_obs.reshape(*lead, total_dim)

    return embed, extract, total_dim, layout


transformer_embed_clifford, transformer_extract_clifford, INPUT_DIM, TOKEN_LAYOUT = (
    make_gatr_embed_extract_fns()
)
TOKEN_CHANNELS = TOKEN_LAYOUT.mv_channels


def test_attention():
    ca = CliffordAttention(jr.PRNGKey(0), 16, 2, linear_layer=CliffordLinear)
    # (batch, sequence, channel mv)
    x = jr.normal(jr.PRNGKey(0), shape=(10, 5, 16, 8))
    y = ca(x)
    assert y.shape == x.shape

    ca = CliffordAttention(jr.PRNGKey(0), 16, 2, linear_layer=CliffordAdjointLinear)
    # (batch, sequence, channel mv)
    x = jr.normal(jr.PRNGKey(0), shape=(10, 5, 16, 8))
    y = ca(x)
    assert y.shape == x.shape


def test_attention_overfit_seq():
    ca = CliffordAttention(jr.PRNGKey(0), 2, 1, linear_layer=CliffordLinear)
    optim = optax.adamw(learning_rate=0.01, weight_decay=0)
    opt_state = optim.init(eqx.filter(ca, eqx.is_inexact_array))
    # (batch, sequence, channel mv)
    x = jnp.ones(shape=(1, 1, 2, 8))
    x = x.at[0, 0, 0].set([0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    x = x.at[0, 0, 1].set([0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    target = jnp.ones(shape=(1, 1, 2, 8))
    target = target.at[0, 0, 0].set([0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    target = target.at[0, 0, 1].set([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def loss_fn(model, x, target):
        loss = jnp.abs(model(x) - target).sum()
        return loss

    orig_loss = loss_fn(ca, x, target).item()
    for _ in range(150):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(ca, x, target)
        updates, opt_state = optim.update(grads, opt_state, ca)
        ca = eqx.apply_updates(ca, updates)

    assert loss.item() / orig_loss < 0.25


def test_transformer_overfit():
    num_blocks = 2
    num_heads = 3
    dim_in = 2
    hidden_channels = 6
    ca = CliffordTransformer(
        num_blocks=num_blocks,
        num_heads=num_heads,
        dim_in=dim_in,
        hidden_channels=hidden_channels,
        linear_layer=CliffordLinear,
        key=jr.PRNGKey(0),
    )
    optim = optax.adamw(learning_rate=0.01, weight_decay=0)
    opt_state = optim.init(eqx.filter(ca, eqx.is_inexact_array))
    # (batch, sequence, n_channels, mv)
    x = jnp.ones(shape=(1, 1, dim_in, 8))
    x = x.at[0, 0, 0].set([0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    x = x.at[0, 0, 1].set([0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    target = jnp.ones(shape=(1, 1, dim_in, 8))
    target = target.at[0, 0, 0].set([0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    target = target.at[0, 0, 1].set([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def loss_fn(model, x, target):
        x_expanded = model.expand_channels(x)
        loss = jnp.abs(model(x_expanded) - target).sum()
        return loss

    orig_loss = loss_fn(ca, x, target).item()
    for _ in range(100):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(ca, x, target)
        updates, opt_state = optim.update(grads, opt_state, ca)
        ca = eqx.apply_updates(ca, updates)

    assert loss.item() / orig_loss < 0.1


def test_adjoint_learn_rotation_seq():
    ca = CliffordAdjointLinear(1, 1, 1, key=jr.PRNGKey(0))
    optim = optax.adamw(learning_rate=0.01, weight_decay=0)
    opt_state = optim.init(eqx.filter(ca, eqx.is_inexact_array))
    x = jnp.ones(shape=(1, 1, 1, 8))
    x = x.at[0, 0, 0].set([0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    target = jnp.ones(shape=(1, 1, 1, 8))
    target = target.at[0, 0, 0].set([0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def loss_fn(model, x, target):
        loss = jnp.abs(model(x) - target).sum()
        return loss

    for _ in range(200):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(ca, x, target)
        updates, opt_state = optim.update(grads, opt_state, ca)
        ca = eqx.apply_updates(ca, updates)

    assert float(loss) < 0.05


def test_adjoint_learn_rotation():
    ca = CliffordAdjointLinear(1, 1, 1, key=jr.PRNGKey(0))
    optim = optax.adamw(learning_rate=0.01, weight_decay=0)
    opt_state = optim.init(eqx.filter(ca, eqx.is_inexact_array))
    x = jnp.ones(shape=(1, 8))
    x = x.at[0].set([0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    target = jnp.ones(shape=(1, 8))
    target = target.at[0].set([0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def loss_fn(model, x, target):
        loss = jnp.abs(model(x) - target).sum()
        return loss

    for _ in range(200):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(ca, x, target)
        updates, opt_state = optim.update(grads, opt_state, ca)
        ca = eqx.apply_updates(ca, updates)
        # print(float(loss))

    assert float(loss) < 0.05


def test_transformer():
    ct = CliffordTransformer(
        num_blocks=2,
        num_heads=2,
        dim_in=1,
        hidden_channels=2,
        key=jr.PRNGKey(0),
        linear_layer=CliffordLinear,
    )

    # (batch, sequence, channel mv)
    x = jr.normal(jr.PRNGKey(0), shape=(10, 5, 1, 8))
    y = ct(ct.expand_channels(x))
    assert y.shape == x.shape


def test_clifford_attention_block_causal_mask():
    mv_channels = 2
    num_heads = 2
    T = 3
    K = 2
    S = T * K
    attn = CliffordAttention(
        jr.PRNGKey(0), mv_channels=mv_channels, num_heads=num_heads, linear_layer=CliffordLinear
    )
    attn_mask = block_causal_mask(T, K)
    active = jnp.ones((1, S), dtype=bool)
    x = jr.normal(jr.PRNGKey(1), shape=(1, S, mv_channels, 8))

    def forward(inp):
        return attn(inp, attn_mask=attn_mask, active=active)

    for t in range(T):
        for entity in range(K):
            idx = t * K + entity

            def scalar_fn(inp):
                y = forward(inp)
                return jnp.sum(y[0, idx])

            grads = jax.jacrev(scalar_fn)(x)[0]
            future = grads[(t + 1) * K :]
            assert jnp.allclose(future, 0.0, atol=1e-6)
            if t > 0:
                past = grads[: t * K]
                assert jnp.any(jnp.abs(past) > 1e-6)


def test_transformer_model_linear():
    config = CliffordTransformerModelConfig(
        linear_layer=CliffordLinear,
        num_blocks=2,
        num_heads=2,
        dim_in=TOKEN_CHANNELS,
        hidden_channels=TOKEN_CHANNELS,
        max_seq_len=16,
        embed=transformer_embed_clifford,
        extract=transformer_extract_clifford,
    )
    data_spec = DataSpec(
        input_shape=(INPUT_DIM,), output_shape=(INPUT_DIM,), target_shape=(INPUT_DIM,)
    )
    model = CliffordTransformerModel(config, data_spec, jr.PRNGKey(0))
    # Batch with 2 objects
    # (B, 2 * (2 + 2))
    data = jr.normal(jr.PRNGKey(0), shape=(5, 2, INPUT_DIM))
    out = model(dict(input=data))
    assert out['logits'].shape == data.shape


def test_transformer_model_adjoint():
    config = CliffordTransformerModelConfig(
        linear_layer=CliffordAdjointLinear,
        num_blocks=2,
        num_heads=2,
        dim_in=TOKEN_CHANNELS,
        hidden_channels=TOKEN_CHANNELS,
        max_seq_len=16,
        embed=transformer_embed_clifford,
        extract=transformer_extract_clifford,
    )
    data_spec = DataSpec(
        input_shape=(INPUT_DIM,), output_shape=(INPUT_DIM,), target_shape=(INPUT_DIM,)
    )
    model = CliffordTransformerModel(config, data_spec, jr.PRNGKey(0))
    # Batch with 2 objects
    # (B, 2 * (2 + 2))
    data = jr.normal(jr.PRNGKey(0), shape=(5, 2, INPUT_DIM))
    out = model(dict(input=data))
    assert out['logits'].shape == data.shape


def test_transformer_model_mv_training():
    config = CliffordTransformerModelConfig(
        linear_layer=CliffordLinear,
        num_blocks=1,
        num_heads=1,
        dim_in=TOKEN_CHANNELS,
        hidden_channels=TOKEN_CHANNELS,
        max_seq_len=16,
        embed=transformer_embed_clifford,
        extract=transformer_extract_clifford,
        return_mv=True,
        skip_extract=True,
    )
    data_spec = DataSpec(
        input_shape=(INPUT_DIM,), output_shape=(INPUT_DIM,), target_shape=(INPUT_DIM,)
    )
    model = CliffordTransformerModel(config, data_spec, jr.PRNGKey(0))

    optim = optax.adamw(learning_rate=0.01, weight_decay=0.0)
    opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))

    inputs = jr.normal(jr.PRNGKey(1), shape=(1, 2, INPUT_DIM), dtype=jnp.float32)
    targets = jr.normal(jr.PRNGKey(2), shape=(1, 2, INPUT_DIM), dtype=jnp.float32)
    target_mv = config.embed(targets, model.basis)

    def loss_fn(m, x, targ_mv):
        mv_pred = m(dict(input=x))['mv_logits']
        return jnp.mean((mv_pred - targ_mv) ** 2)

    initial_loss = float(loss_fn(model, inputs, target_mv))

    for _ in range(50):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model, inputs, target_mv)
        updates, opt_state = optim.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)

    out = model(dict(input=inputs))
    assert 'logits' not in out
    mv_pred = out['mv_logits']
    mv_loss = float(loss_fn(model, inputs, target_mv))
    assert mv_loss < initial_loss * 0.2

    euclid_pred = config.extract(mv_pred, model.basis)
    assert euclid_pred.shape == targets.shape


def test_clifford_transformer_sequence_support():
    config = CliffordTransformerModelConfig(
        linear_layer=CliffordLinear,
        num_blocks=1,
        num_heads=1,
        dim_in=TOKEN_CHANNELS,
        hidden_channels=TOKEN_CHANNELS,
        max_seq_len=16,
        embed=transformer_embed_clifford,
        extract=transformer_extract_clifford,
    )
    data_spec = DataSpec(
        input_shape=(INPUT_DIM,), output_shape=(INPUT_DIM,), target_shape=(INPUT_DIM,)
    )
    model = CliffordTransformerModel(config, data_spec, jr.PRNGKey(42))

    batch = 2
    timesteps = 3
    inputs = jr.normal(jr.PRNGKey(7), shape=(batch, timesteps, INPUT_DIM), dtype=jnp.float32)
    tokens = TOKEN_LAYOUT.num_entities
    active = jnp.ones((batch, timesteps * tokens), dtype=bool)
    outputs = model(dict(input=inputs, active=active))['logits']
    assert outputs.shape == (batch, timesteps, INPUT_DIM)


def test_model_positional_embedding_applied_to_scalar():
    class _PassThrough(eqx.Module):
        def __call__(self, x, *args, **kwargs):
            return x

    config = CliffordTransformerModelConfig(
        linear_layer=CliffordLinear,
        num_blocks=0,
        num_heads=1,
        dim_in=TOKEN_CHANNELS,
        hidden_channels=TOKEN_CHANNELS,
        max_seq_len=8,
        inv_freq=20.0,
        embed=transformer_embed_clifford,
        extract=transformer_extract_clifford,
        return_mv=True,
        skip_extract=True,
    )
    data_spec = DataSpec(
        input_shape=(INPUT_DIM,), output_shape=(INPUT_DIM,), target_shape=(INPUT_DIM,)
    )
    model = CliffordTransformerModel(config, data_spec, jr.PRNGKey(123))

    batch = 2
    timesteps = 4
    inputs = jnp.zeros((batch, timesteps, INPUT_DIM), dtype=jnp.float32)

    # Make the inner transformer an identity so we can observe the embedding directly.
    model = eqx.tree_at(lambda m: m.model.expand_channels, model, _PassThrough())
    model = eqx.tree_at(lambda m: m.model.project_channels, model, _PassThrough())

    scalar_idx = model.basis[()]
    pe = sinusoidal_pe(config.max_seq_len, TOKEN_CHANNELS, inv_freq=config.inv_freq)[:timesteps]

    B, T = inputs.shape[0], inputs.shape[1]
    x_flat = inputs.reshape(B * T, -1)
    mv_tokens = jnp.asarray(model.config.embed(x_flat, model.basis))
    tokens_per_step, mv_channels, mv_width = mv_tokens.shape[1:]
    mv_tokens = mv_tokens.reshape(B, T, tokens_per_step, mv_channels, mv_width)
    expected_tokens = mv_tokens.at[..., scalar_idx].add(pe[None, :T, None, :])

    outputs = model(dict(input=inputs))['mv_logits']
    assert jnp.allclose(outputs, expected_tokens, atol=1e-6)


if __name__ == '__main__':
    test_attention()
    test_adjoint_learn_rotation()
    test_adjoint_learn_rotation_seq()
    test_attention_overfit_seq()
    test_transformer()
    test_transformer_overfit()
    test_transformer_model_linear()
    test_transformer_model_adjoint()
    test_transformer_model_mv_training()

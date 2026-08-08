from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import optax

from lib.jax.clifford.clifford import DataSpec
from lib.jax.models.transformer import (
    Attention,
    VanillaTransformerModelConfig,
    Embed,
    Debed,
    block_causal_mask,
)
from experiments.kinetix_entities_dataset import (
    DataKinetixEntitiesConfig,
    DataKinetixEntities,
)


def test_block_causal_mask_structure():
    mask = block_causal_mask(3, 2)
    expected = jnp.array(
        [
            [1, 1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=bool,
    )
    assert mask.shape == (6, 6)
    assert jnp.array_equal(mask, expected)


def test_embed_debed():
    data_cfg = DataKinetixEntitiesConfig(
        env_cfg=None,
        level_path=Path('src/experiments/envs/2rectangles.json').resolve().as_posix(),
        n_episodes=1,
        max_timesteps=128,
        rollout_unroll=1,
        batch_size=32,
        normalize='standardize',
        delta=True,
        seed=0,
        use_polygons=True,
        use_circles=True,
        use_joints=False,
        use_thrusters=False,
        reset_func=None,
        val_chunk_len=64,
        shuffle=False,
    )
    ds = DataKinetixEntities(data_cfg)

    class ED(eqx.Module):
        embed: eqx.Module
        debed: eqx.Module

        def __init__(self):
            self.embed = Embed(ds.shape_info, 512, key=jr.PRNGKey(0))
            self.debed = Debed(ds.shape_info, 512, key=jr.PRNGKey(1))

        def __call__(self, x):
            return self.debed(self.embed(x))

    model = ED()

    optim = optax.adamw(learning_rate=0.001, weight_decay=0.0)
    opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))

    dl = ds.get_dataloader()
    # inputs, targets, mask = next(iter(dl))

    def loss_fn(m, x, targ):
        pred = m(x)
        return jnp.mean((pred - targ) ** 2)

    for _ in range(50):
        losses = []
        for idx, (inputs, _, mask) in enumerate(dl):
            loss, grads = eqx.filter_value_and_grad(loss_fn)(model, inputs, inputs)
            updates, opt_state = optim.update(grads, opt_state, model)
            model = eqx.apply_updates(model, updates)
            losses.append(loss.item())

    assert np.array(losses).mean() < 1e-3


def test_transformer_model_training():
    data_cfg = DataKinetixEntitiesConfig(
        env_cfg=None,
        level_path=Path('src/experiments/envs/2rectangles.json').resolve().as_posix(),
        n_episodes=1,
        max_timesteps=128,
        rollout_unroll=1,
        batch_size=8,
        normalize='standardize',
        delta=True,
        seed=0,
        use_polygons=True,
        use_circles=True,
        use_joints=False,
        use_thrusters=False,
        reset_func=None,
        val_chunk_len=64,
    )
    ds = DataKinetixEntities(data_cfg)

    config = VanillaTransformerModelConfig(
        num_blocks=2,
        num_heads=2,
        dim_in=2,
        hidden_channels=2,
        max_seq_len=4,
        shape_info=ds.shape_info,
    )
    model = config.instantiate(ds.data_spec(), jr.PRNGKey(0))

    optim = optax.adamw(learning_rate=0.01, weight_decay=0.0)
    opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))

    dl = ds.get_dataloader()
    inputs, targets, mask = next(iter(dl))

    def loss_fn(m, x, targ):
        pred = m(dict(input=x))['logits']
        return jnp.mean((pred - targ) ** 2)

    for _ in range(100):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model, inputs, targets)
        updates, opt_state = optim.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)

    assert loss.item() < 1e-3


def test_attention_respects_block_causal_mask():
    embed_d = 4
    num_heads = 2
    T = 3
    K = 2
    S = T * K
    attn = Attention(jr.PRNGKey(0), embed_d=embed_d, num_heads=num_heads)
    attn_mask = block_causal_mask(T, K)
    active = jnp.ones((1, S), dtype=bool)
    x = jr.normal(jr.PRNGKey(1), (1, S, embed_d))

    for t in range(T):
        for entity in range(K):
            idx = t * K + entity

            def scalar_fn(inp):
                y = attn(inp, attn_mask=attn_mask, active=active)
                return jnp.sum(y[0, idx])

            grads = jax.jacrev(scalar_fn)(x)[0]
            future_tokens = grads[(t + 1) * K :]
            assert jnp.allclose(future_tokens, 0.0, atol=1e-6)
            if t > 0:
                past_tokens = grads[: t * K]
                assert jnp.any(jnp.abs(past_tokens) > 1e-6)


def test_transformer_model_sequence_forward():
    shape_info = dict(nP=1, Dp=2, nC=0, Dc=0, nJ=0, Dj=0, nT=0, Dt=0)
    batch = 3
    seq_len = 2
    flat_dim = 2

    config = VanillaTransformerModelConfig(
        num_blocks=1,
        num_heads=1,
        dim_in=2,
        hidden_channels=4,
        max_seq_len=seq_len,
        shape_info=shape_info,
    )
    data_spec = DataSpec(input_shape=(2,), output_shape=(2,), target_shape=(2,))
    model = config.instantiate(data_spec, jr.PRNGKey(42))

    inputs = jnp.arange(batch * seq_len * flat_dim, dtype=jnp.float32).reshape(
        batch, seq_len, flat_dim
    )
    outputs = model(dict(input=inputs))['logits']

    assert outputs.shape == (batch, seq_len, flat_dim)


def test_positional_embedding_contributes_to_loss():
    shape_info = dict(nP=1, Dp=2, nC=0, Dc=0, nJ=0, Dj=0, nT=0, Dt=0)
    config = VanillaTransformerModelConfig(
        num_blocks=1,
        num_heads=1,
        dim_in=2,
        hidden_channels=4,
        max_seq_len=8,
        shape_info=shape_info,
        position_embedding='learned',
    )
    data_spec = DataSpec(input_shape=(2,), output_shape=(2,), target_shape=(2,))
    model = config.instantiate(data_spec, jr.PRNGKey(0))

    batch = dict(
        input=jr.normal(jr.PRNGKey(1), (2, 3, 2)),
    )

    def loss_fn(m):
        return jnp.sum(m(batch)['logits'])

    _, grads = eqx.filter_value_and_grad(loss_fn)(model)
    pos_grad = grads.pos_embedding.weight
    assert jnp.any(jnp.abs(pos_grad) > 0)


def test_transformer_model_supports_sincos_positional_embedding():
    shape_info = dict(nP=1, Dp=2, nC=0, Dc=0, nJ=0, Dj=0, nT=0, Dt=0)
    config = VanillaTransformerModelConfig(
        num_blocks=1,
        num_heads=1,
        dim_in=2,
        hidden_channels=4,
        max_seq_len=8,
        shape_info=shape_info,
        position_embedding='sincos',
        inv_freq=50.0,
    )
    data_spec = DataSpec(input_shape=(2,), output_shape=(2,), target_shape=(2,))
    model = config.instantiate(data_spec, jr.PRNGKey(0))

    batch = dict(
        input=jr.normal(jr.PRNGKey(1), (2, 3, 2)),
    )
    outputs = model(batch)['logits']
    assert outputs.shape == (2, 3, 2)
    assert model.config.position_embedding == 'sincos'


def test_positional_embedding_contributes_to_forward_pass_sincos():
    shape_info = dict(nP=1, Dp=2, nC=0, Dc=0, nJ=0, Dj=0, nT=0, Dt=0)
    config = VanillaTransformerModelConfig(
        num_blocks=1,
        num_heads=1,
        dim_in=2,
        hidden_channels=4,
        max_seq_len=8,
        shape_info=shape_info,
        position_embedding='sincos',
    )
    data_spec = DataSpec(input_shape=(2,), output_shape=(2,), target_shape=(2,))
    model = config.instantiate(data_spec, jr.PRNGKey(0))

    batch = dict(
        input=jr.normal(jr.PRNGKey(1), (2, 3, 2)),
    )

    # Build a copy with zero positional encodings to verify they affect the logits.
    zero_pe = jnp.zeros_like(model.pos_embedding.pe)
    model_no_pos = eqx.tree_at(lambda m: m.pos_embedding.pe, model, zero_pe)

    logits = model(batch)['logits']
    logits_no_pos = model_no_pos(batch)['logits']
    # this tests that the logits are different when positional embeddings are removed, indicating they are contributing to the model forward
    assert not jnp.allclose(logits, logits_no_pos)


if __name__ == '__main__':
    test_embed_debed()
    test_transformer_model_training()

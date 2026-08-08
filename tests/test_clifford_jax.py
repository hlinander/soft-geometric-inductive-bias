import equinox as eqx
import optax
from jax import numpy as jnp
from jax import random as jr

from lib.jax.clifford.clifford import (
    _BLADES,
    _BASIS,
    CliffordAdjointLinear,
    CliffordModel,
    CliffordModelConfig,
    EquiLayerNorm,
    DataSpec,
    clifford_product,
    inverse,
    inner_product,
)


def test_clifford_inner_product():
    mv1 = jnp.array([[1, 1, 1, 1, 1, 1, 1, 1], [1, 0, 1, 1, 1, 1, 1, 1]])
    mv2 = jnp.array([[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 0, 1, 1, 1, 1, 1]])
    ips = inner_product(mv1, mv2)
    assert jnp.allclose(ips, jnp.array([[4], [2]]))


def test_equi_layer_norm():
    # Test that two equal multivectors gets unit normalized
    mv1 = jnp.array([[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]])
    ln = EquiLayerNorm()
    out = ln(mv1)
    assert jnp.allclose(inner_product(out, out), jnp.array([[1, 1]]))

    # Test that two equal multivectors gets unit normalized
    mv1 = jnp.array([[2, 2, 2, 2, 2, 2, 2, 2], [1, 1, 1, 1, 1, 1, 1, 1]])
    ln = EquiLayerNorm()
    out = ln(mv1)
    assert jnp.allclose(inner_product(out, out).mean(), jnp.array(1))


def test_clifford_basis():
    mv = jnp.array([[0] * 8])
    mv = mv.at[_BASIS[(3,)]].set(1)
    clifford_product(mv, mv)
    assert jnp.allclose(clifford_product(mv, mv), jnp.array([[0, 0, 0, 0, 0, 0, 0, 0]]))


def test_clifford_inverse():
    mv = jnp.array([[0, 1, 1, 0, 1, 0, 1, 0]])
    assert jnp.allclose(clifford_product(mv, inverse(mv)), jnp.array([[1, 0, 0, 0, 0, 0, 0, 0]]))


def get_ranks(mv):
    max_rank = max([len(x) for x in _BLADES])
    max_abs = [0.0] * (max_rank + 1)
    for idx, rank in enumerate([len(x) for x in _BLADES]):
        if abs(mv[idx].item()) > max_abs[rank]:
            max_abs[rank] = abs(mv[idx].item())

    return jnp.array(max_abs)


def test_adjoint():
    """Test that CliffordAdjointLinear preserves multivector ranks"""
    mv = jnp.array([[1, 1, 1, 2, 0, 0, 0, 0], [0, 1, 1, 2, 0, 1, 0, 0]])
    layer = CliffordAdjointLinear(2, 2, 1, key=jr.PRNGKey(0))
    layer_out = layer(mv[None, ...])
    assert jnp.all((get_ranks(mv[0]) > 1e-5) == (get_ranks(layer_out[0, 0]) > 1e-5))

    layer = CliffordAdjointLinear(2, 2, 1, key=jr.PRNGKey(0), use_reverse_sandwich=True)
    layer_out2 = layer(mv[None, ...])
    assert layer_out.shape == layer_out2.shape


def test_clifford_model():
    data_key, model_key = jr.split(jr.PRNGKey(0))
    config = CliffordModelConfig(widths=[64, 64], act_dim=1)
    model = CliffordModel(
        config,
        DataSpec(
            (
                100,
                2,
            ),
            (
                100,
                2,
            ),
            (
                100,
                2,
            ),
        ),
        key=model_key,
    )

    data = jr.uniform(data_key, shape=(10, 100, 2))
    out = model(dict(input=data))
    print(out['logits'].shape)
    print(out['predictions'].shape)


def test_train_clifford_overfit():
    # 1) Splitting RNGs
    data_key, model_key = jr.split(jr.PRNGKey(0))

    # 2) Build model
    config = CliffordModelConfig(widths=[128], act_dim=1)
    model = CliffordModel(
        config,
        DataSpec(
            (
                100,
                2,
            ),
            (
                100,
                2,
            ),
            (
                100,
                2,
            ),
        ),
        key=model_key,
    )
    # 3) Create dummy data, and split into data and target (batch size = 1 each)
    data, target = jnp.split(jr.uniform(data_key, shape=(2, 100, 2)), 2, axis=0)

    # 4) Set up Optax optimizer
    optim = optax.adamw(learning_rate=0.005, weight_decay=3e-6)
    opt_state = optim.init(eqx.filter(model, eqx.is_inexact_array))  # only train floats

    # 5) Define loss & update step
    def loss_fn(model, data, target):
        preds = model(dict(input=data))['logits']
        return jnp.mean(jnp.abs(preds - target))

    @eqx.filter_jit
    def step(model, opt_state, data, target):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model, data, target)
        updates, opt_state = optim.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss

    # 6) Compute initial loss
    loss_start = loss_fn(model, data, target)

    # 7) Training loop
    model_state, opt_state, loss = model, opt_state, loss_start
    for train_iter in range(100):
        model_state, opt_state, loss = step(model_state, opt_state, data, target)
        if train_iter % 10 == 0:
            print(f'Iteration {train_iter}, Loss: {loss:.4f}')

    # 8) Check overfit
    assert float(loss) / float(loss_start) < 0.1, (
        f'Did not overfit: final/initial={float(loss) / float(loss_start):.3f}'
    )


if __name__ == '__main__':
    # test_clifford_model()
    test_train_clifford_overfit()
    test_clifford_inverse()
    test_adjoint()

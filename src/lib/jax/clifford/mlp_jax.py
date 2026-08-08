import equinox as eqx
import jax
from jax import nn as jnn, random as jr
from dataclasses import dataclass
from typing import List
import numpy as np

# reuse DataSpec from your Clifford implementation
from lib.jax.clifford.clifford import DataSpec


@dataclass
class MLPConfig:
    widths: List[int]
    NAME: str = 'MLP'

    def instantiate(self, data_spec, key):
        return MLP(config=self, data_spec=data_spec, key=key)


class MLP(eqx.Module):
    """
    A simple fully-connected MLP baseline in Equinox built using eqx.nn.Sequential.

    Args:
        config: MLPConfig with hidden widths.
        data_spec: DataSpec describing input/output shapes.
        key: JAX PRNGKey for parameter initialization.
    """

    config: MLPConfig = eqx.field(static=True)
    data_spec: DataSpec = eqx.field(static=True)
    seq: eqx.nn.Sequential

    def __init__(self, config: MLPConfig, data_spec: DataSpec, *, key: jr.PRNGKey):
        self.config = config
        self.data_spec = data_spec

        # compute flat dims
        in_dim = int(np.prod(data_spec.input_shape))
        out_dim = int(np.prod(data_spec.output_shape))
        widths = config.widths

        # one key per linear
        num_linears = len(widths) + 1
        keys = jr.split(key, num_linears)

        layers = []
        # input -> first hidden
        layers.append(eqx.nn.Linear(in_dim, widths[0], use_bias=True, key=keys[0]))
        layers.append(eqx.nn.Lambda(jnn.relu))

        # hidden layers
        for i in range(len(widths) - 1):
            layers.append(eqx.nn.Linear(widths[i], widths[i + 1], use_bias=True, key=keys[i + 1]))
            layers.append(eqx.nn.Lambda(jnn.relu))

        # last linear -> output
        layers.append(eqx.nn.Linear(widths[-1], out_dim, use_bias=True, key=keys[-1]))
        # no activation after last

        self.seq = eqx.nn.Sequential(layers)

    def __call__(self, batch: dict) -> dict:
        """
        Forward pass: flattens input, vmaps entire sequential over batch, reshapes output.
        """
        x = batch['input']
        B = x.shape[0]
        # flatten features
        x_flat = x.reshape(B, -1)
        # apply entire seq via vmap to broadcast over batch
        x_out = jax.vmap(self.seq)(x_flat)
        # reshape back
        x_out = x_out.reshape(B, *self.data_spec.output_shape)
        return {'logits': x_out, 'predictions': x_out}


if __name__ == '__main__':
    # Example usage
    data_key, model_key = jr.split(jr.PRNGKey(0))
    config = MLPConfig(widths=[64, 64])
    data_spec = DataSpec(input_shape=(100, 2), output_shape=(100, 2), target_shape=(100, 2))
    model = MLP(config, data_spec, key=model_key)

    # Create dummy data
    B = 10  # batch size
    data = jr.uniform(data_key, shape=(10,) + data_spec.input_shape)
    out = model(dict(input=data))
    assert out['logits'].shape == (B, *data_spec.output_shape)
    assert out['predictions'].shape == (B, *data_spec.output_shape)

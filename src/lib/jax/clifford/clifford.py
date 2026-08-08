# src/lib/jax/clifford/clifford.py
import jax
from jax import numpy as jnp, random as jr
import equinox as eqx
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import List, Callable, Dict, Tuple
import json
import math
from jax import vmap

jax.config.update('jax_default_matmul_precision', 'float32')  # Use float32 for JAX matmul precision

# Helper to locate files relative to the script
_CURRENT_DIR = Path(__file__)

# load once, as a true Python constant
_STRUCTURE_CONST = jnp.array(
    np.load(Path(__file__).parent.parent.parent / 'clifford_110_structure.npz'), dtype=jnp.float32
)

_BLADES = json.loads(open(Path(__file__).parent.parent.parent / 'clifford_110_blades.json').read())
_BASIS = {tuple(key): idx for idx, key in enumerate(_BLADES)}
_RANKS_INDICES = [
    [idx for idx, blade in enumerate(_BASIS) if len(blade) == rank]
    for rank in range(max([len(blade) for blade in _BASIS]) + 1)
]


def equi_linear_basis():
    Ms = []
    for rank_indices in _RANKS_INDICES:
        M = jnp.zeros(shape=(8, 8))
        for index in rank_indices:
            M = M.at[index, index].set(1.0)
        Ms.append(M[None, ...])

    # e3 kills the highest grade, so only
    # loop until the second highest grade
    for rank_indices in _RANKS_INDICES[:-1]:
        M = jnp.zeros(shape=(8, 8))
        for index in rank_indices:
            # e_0 e_i = e_k
            k = jnp.argwhere(_STRUCTURE_CONST[4, index])
            M = M.at[index, k].set(1.0)
        Ms.append(M[None, ...])

    return jnp.concat(Ms, axis=0)


def grade_involution(mv, blades):
    grades = jnp.array([len(x) for x in blades])
    signs = jnp.pow(-1, grades)
    return signs * mv


def reverse(mv):
    grades = jnp.array([len(x) for x in _BLADES])
    signs = jnp.pow(-1, jnp.floor(grades * (grades - 1) / 2))
    return signs * mv


def conjugation(mv, blades):
    grades = jnp.array([len(x) for x in blades])
    signs = jnp.pow(-1, jnp.floor(grades * (grades + 1) / 2))
    return signs * mv


def inverse(mv):
    mvr = reverse(mv)
    mvgi = grade_involution(mv, _BLADES)
    mvc = conjugation(mv, _BLADES)
    nom = clifford_product(mvc, clifford_product(mvgi, mvr))
    s = clifford_product(mv, nom)
    inv = nom / s[0, 0]
    return inv


def inverse_nom(mv):
    mvr = reverse(mv)
    mvgi = grade_involution(mv, _BLADES)
    mvc = conjugation(mv, _BLADES)
    nom = clifford_product(mvc, clifford_product(mvgi, mvr))
    return nom


def clifford_product(mv1, mv2):
    return jnp.einsum('...j,jnr,...n->...r', mv1, _STRUCTURE_CONST, mv2)


def inner_product(mv1, mv2):
    """Inner product in Cl(2,0,1)"""
    bilinear_form = jnp.diag(jnp.array([1, 1, 1, 1, 0, 0, 0, 0]))
    return jnp.einsum('...i,ij,...j->...', mv1, bilinear_form, mv2)[..., None]


class EquiLayerNorm(eqx.Module):
    """Layer norm using Clifford inner product."""

    epsilon: eqx.field(static=True)

    def __init__(self, epsilon=0.01):
        self.epsilon = epsilon

    def __call__(self, x: jax.Array) -> jax.Array:
        squared_norms = inner_product(x, x)
        squared_norms = squared_norms.mean(axis=-2, keepdims=True)
        squared_norms = jnp.maximum(squared_norms, self.epsilon)
        return x / jnp.sqrt(squared_norms)


class CliffordAdjointLinear(eqx.Module):
    """
    An Equinox implementation of a Clifford Linear layer.

    This layer performs a linear transformation in the Clifford algebra space,
    followed by a gated activation mechanism.
    """

    a: jax.Array
    act_linear: eqx.nn.Linear
    use_reverse_sandwich: bool = eqx.field(static=True)
    dim_out: int = eqx.field(static=True)  # Output dimension, static for JIT efficiency
    dim_in: int = eqx.field(static=True)  # Input dimension, static for JIT efficiency
    einsum_path: object = eqx.field(static=True)

    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        act_dim: int,
        *,
        key: jr.PRNGKey,
        use_reverse_sandwich: bool = False,
    ):
        """
        Initializes the CliffordLinear layer.

        Args:
            dim_in: Input dimension.
            dim_out: Output dimension.
            act_dim: Dimension for the activation function's linear projection.
            key: JAX random key for parameter initialization.
        """
        a_key, act_key = jr.split(key)
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.use_reverse_sandwich = use_reverse_sandwich

        # Initialize the 'a' parameter with a normal distribution
        self.a = jr.normal(a_key, (dim_out, dim_in, 8), dtype=jnp.float32) * math.sqrt(
            1.0 / (8 * dim_in)
        )

        # Linear layer for the gating mechanism in the activation
        self.act_linear = eqx.nn.Linear(8, act_dim, use_bias=False, key=act_key)
        ainvnom = reverse(self.a)
        x_mock = jax.random.normal(jr.PRNGKey(0), shape=(128, dim_in, 8))
        self.einsum_path, _ = jnp.einsum_path(
            'ijk,bjl,ijm,kln,nmo->bio', self.a, x_mock, ainvnom, _STRUCTURE_CONST, _STRUCTURE_CONST
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        """
        Forward pass for the CliffordLinear layer.

        Args:
            x: The input multivector of shape (batch, dim_in, 8).

        Returns:
            The output multivector of shape (batch, dim_out, 8).
        """
        # Geometric product implemented via einsum
        # a^{ml}x^{l} = a^{mli}x^{lj}e_i * e_j
        #             = a^{mli}x^{lj}f_{ij}^k e_k

        # $a^{ijk} x_{jl} (a^{ij})^{- 1}_m f_{kln} f^{nmo} e_o$
        # arev = reverse(self.a)
        if self.use_reverse_sandwich:
            ainvnom = reverse(self.a)
        else:
            ainvnom = inverse_nom(self.a)

        y = jnp.einsum(
            'ijk,...jl,ijm,kln,nmo->...io',
            self.a,
            x,
            ainvnom,
            _STRUCTURE_CONST,
            _STRUCTURE_CONST,  # , optimize=self.einsum_path
        )
        # Gated activation function
        # NOTE: Unlike in the torch implementation which handles arbitrary batching in the leading axes,
        # for equinox we have to reshape `y` with leading dimensions (batch_size, dim_out) into a single leading axis
        # of shape (batch_size * dim_out,) in order to vmap the Linear layer __call__ over it
        orig_shape = y.shape
        act = vmap(self.act_linear)(y.reshape(-1, 8))
        act = jax.nn.sigmoid(act).reshape(*orig_shape[:-1], 1)
        y = act * y
        return y


class CliffordLinear(eqx.Module):
    """
    An Equinox implementation of a Clifford Linear layer.

    This layer performs a linear transformation in the Clifford algebra space,
    followed by a gated activation mechanism.
    """

    a: jax.Array
    act_linear: eqx.nn.Linear
    dim_out: int = eqx.field(static=True)  # Output dimension, static for JIT efficiency
    dim_in: int = eqx.field(static=True)  # Input dimension, static for JIT efficiency

    def __init__(self, dim_in: int, dim_out: int, act_dim: int, *, key: jr.PRNGKey):
        """
        Initializes the CliffordLinear layer.

        Args:
            dim_in: Input dimension.
            dim_out: Output dimension.
            act_dim: Dimension for the activation function's linear projection.
            key: JAX random key for parameter initialization.
        """
        a_key, act_key = jr.split(key)
        self.dim_in = dim_in
        self.dim_out = dim_out

        # Initialize the 'a' parameter with a normal distribution
        self.a = jr.normal(a_key, (dim_out, dim_in, 8), dtype=jnp.float32) * math.sqrt(
            1.0 / (8 * dim_in)
        )

        # Linear layer for the gating mechanism in the activation
        self.act_linear = eqx.nn.Linear(8, act_dim, use_bias=False, key=act_key)

    def __call__(self, x: jax.Array) -> jax.Array:
        """
        Forward pass for the CliffordLinear layer.

        Args:
            x: The input multivector of shape (batch, dim_in, 8).

        Returns:
            The output multivector of shape (batch, dim_out, 8).
        """
        # Geometric product implemented via einsum
        y = jnp.einsum('mlj,jnr,...ln->...mr', self.a, _STRUCTURE_CONST, x)

        # Gated activation function
        orig_shape = y.shape
        act = vmap(self.act_linear)(y.reshape(-1, 8))
        act = jax.nn.sigmoid(act).reshape(*orig_shape[:-1], 1)
        y = act * y
        return y


class CliffordEquiLinear(eqx.Module):
    """
    An Equinox implementation of a Clifford Linear layer.

    This layer performs a linear transformation in the Clifford algebra space,
    followed by a gated activation mechanism.
    """

    w: jax.Array
    basis: jax.Array
    act_linear: eqx.nn.Linear
    dim_out: int = eqx.field(static=True)  # Output dimension, static for JIT efficiency
    dim_in: int = eqx.field(static=True)  # Input dimension, static for JIT efficiency

    def __init__(self, dim_in: int, dim_out: int, act_dim: int, *, key: jr.PRNGKey):
        """
        Initializes the CliffordLinear layer.

        Args:
            dim_in: Input dimension.
            dim_out: Output dimension.
            act_dim: Dimension for the activation function's linear projection.
            key: JAX random key for parameter initialization.
        """
        w_key, act_key = jr.split(key, 2)
        self.dim_in = dim_in
        self.dim_out = dim_out

        # Initialize the 'a' parameter with a normal distribution
        self.w = jr.normal(w_key, (dim_out, dim_in, 4 + 3), dtype=jnp.float32) * math.sqrt(
            1.0 / (7.0 * dim_in)
        )
        self.basis = equi_linear_basis()

        # Linear layer for the gating mechanism in the activation
        self.act_linear = eqx.nn.Linear(8, act_dim, use_bias=False, key=act_key)

    def __call__(self, x: jax.Array) -> jax.Array:
        """
        Forward pass for the CliffordLinear layer.

        Args:
            x: The input multivector of shape (batch, dim_in, 8).

        Returns:
            The output multivector of shape (batch, dim_out, 8).
        """
        y = jnp.einsum('dew,wjk,...ek->...dj', self.w, self.basis, x)

        # Gated activation function
        orig_shape = y.shape
        act = vmap(self.act_linear)(y.reshape(-1, 8))
        act = jax.nn.sigmoid(act).reshape(*orig_shape[:-1], 1)
        y = act * y
        return y


@dataclass
class DataSpec:
    """Specification of input/output data shapes."""

    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    target_shape: Tuple[int, ...]


def embed_clifford(
    points: jax.Array, basis: Dict[Tuple[int, ...], int], type='vector'
) -> jax.Array:
    """
    Embeds Euclidean points into the Clifford algebra Cl(2,0).

    Args:
        points: A JAX array of points of shape (batch, num_points, 2).
        basis: A dictionary mapping basis blade tuples to indices.

    Returns:
        A JAX array of multivectors of shape (batch, num_points, 8).
    """
    embedding = jnp.zeros((8, 2), dtype=jnp.float32)

    if type == 'vector':
        blade_ids = [basis[(1,)], basis[(2,)]]
        fixed_blade_id = basis[(3,)]
    elif type == 'bivector':
        blade_ids = [basis[(1, 3)], basis[(2, 3)]]
        fixed_blade_id = basis[(1, 2)]

    for i, bl_idx in enumerate(blade_ids):
        embedding = embedding.at[bl_idx, i].set(1.0)
    clifford_points = jnp.einsum('ij,bnj->bni', embedding, points)
    clifford_points = clifford_points.at[..., fixed_blade_id].set(1.0)

    return clifford_points


def extract_clifford(
    cl_points: jax.Array, basis: Dict[Tuple[int, ...], int], type='vector'
) -> jax.Array:
    """
    Extracts Euclidean points from multivectors in the Clifford algebra.

    Args:
        cl_points: A JAX array of multivectors of shape (batch, num_points, 8).
        basis: A dictionary mapping basis blade tuples to indices.

    Returns:
        A JAX array of points of shape (batch, num_points, 2).
    """
    if type == 'vector':
        blade_ids = [basis[(1,)], basis[(2,)]]
    elif type == 'bivector':
        blade_ids = [basis[(1, 3)], basis[(2, 3)]]

    debedding = jnp.zeros((2, 8), dtype=jnp.float32)

    for i, bl_idx in enumerate(blade_ids):
        debedding = debedding.at[i, bl_idx].set(1.0)
    points = jnp.einsum('ij,bnj->bni', debedding, cl_points)
    return points


@dataclass
class CliffordModelConfig:
    """Configuration for Clifford neural network models."""

    widths: List[int]
    act_dim: int
    embed: Callable = embed_clifford
    extract: Callable = extract_clifford
    linear_layer: Callable = CliffordLinear
    layer_norm: bool = False
    return_mv: bool = True
    skip_extract: bool = False
    NAME: str = 'CliffordModel'

    def instantiate(self, data_spec: DataSpec, key: jr.PRNGKey):
        return CliffordModel(config=self, data_spec=data_spec, key=key)


class CliffordModel(eqx.Module):
    """
    A sequential model composed of CliffordLinear layers.

    This model embeds input points into Clifford algebra space,
    processes them through multiple CliffordLinear layers,
    and extracts the result back to Euclidean space.
    """

    config: CliffordModelConfig = eqx.field(static=True)
    basis: Dict[Tuple[int, ...], int] = eqx.field(static=True)
    cl_in: CliffordLinear
    cmlps: List[CliffordLinear]
    cl_out: CliffordLinear

    def __init__(self, config: CliffordModelConfig, data_spec: DataSpec, *, key: jr.PRNGKey):
        self.config = config

        # Load clifford blade basis mapping
        with open(_CURRENT_DIR.parent.parent.parent / 'clifford_110_blades.json', 'r') as f:
            clifford_blades = json.load(f)
        self.basis = {tuple(k): i for i, k in enumerate(clifford_blades)}

        # Determine input dimension after embedding
        test_data = jnp.zeros((1, *data_spec.input_shape))
        embedded_test_data = config.embed(test_data, self.basis)

        # Split keys for all layers
        keys = jr.split(key, 2 + len(config.widths) - 1)

        # Input layer
        self.cl_in = config.linear_layer(
            embedded_test_data.shape[1], config.widths[0], config.act_dim, key=keys[0]
        )

        # Hidden layers
        in_out = list(zip(config.widths[:-1], config.widths[1:]))
        self.cmlps = [
            config.linear_layer(in_dim, out_dim, config.act_dim, key=k)
            for (in_dim, out_dim), k in zip(in_out, keys[1:-1])
        ]

        # Output layer
        self.cl_out = config.linear_layer(
            config.widths[-1], embedded_test_data.shape[1], config.act_dim, key=keys[-1]
        )

    def __call__(self, batch: Dict[str, jax.Array]) -> Dict[str, jax.Array]:
        """
        Forward pass for the CliffordModel.

        Args:
            batch: Dictionary containing 'input' key with data.

        Returns:
            Dictionary with 'logits' and 'predictions' keys.
        """
        x = batch['input']
        cl_x = self.config.embed(x, self.basis)

        y = self.cl_in(cl_x)
        for cl in self.cmlps:
            y = cl(y)
        y = self.cl_out(y)
        out = {}
        if self.config.return_mv:
            out['mv_logits'] = y  # (B, N*, 8) multivectors
        if not self.config.skip_extract:
            y_extracted = self.config.extract(y, self.basis)
            out['logits'] = y_extracted  # (B, D)
            out['predictions'] = y_extracted
        return out

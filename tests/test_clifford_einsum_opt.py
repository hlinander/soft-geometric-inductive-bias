import jax
import time
import jax.numpy as jnp
import jax.random as jr

from lib.jax.clifford.clifford import _STRUCTURE_CONST


def test_einsum_path():
    x_mock = jr.normal(jr.PRNGKey(0), shape=(128, 16, 8))
    a = jr.normal(jr.PRNGKey(0), shape=(128, 16, 8))
    ainvnom = jr.normal(jr.PRNGKey(0), shape=(128, 16, 8))
    einsum_path, _ = jnp.einsum_path(
        'ijk,bjl,ijm,kln,nmo->bio',
        a,
        x_mock,
        ainvnom,
        _STRUCTURE_CONST,
        _STRUCTURE_CONST,
        # , optimize="optimal"
    )
    key = jr.PRNGKey(0)
    sum = 0
    for _ in range(100):
        key, _ = jr.split(key)
        x = jr.normal(key, shape=(128, 16, 8))
        out = jnp.einsum(
            'ijk,bjl,ijm,kln,nmo->bio',
            a,
            x,
            ainvnom,
            _STRUCTURE_CONST,
            _STRUCTURE_CONST,
            optimize=einsum_path,
        )
        sum += jnp.sum(out)
    t = time.time()
    for _ in range(500):
        key, _ = jr.split(key)
        x = jr.normal(key, shape=(128, 16, 8))
        out = jnp.einsum(
            'ijk,bjl,ijm,kln,nmo->bio',
            a,
            x,
            ainvnom,
            _STRUCTURE_CONST,
            _STRUCTURE_CONST,
            optimize=einsum_path,
        )
        sum += jnp.sum(out)
    jax.block_until_ready(sum)
    print(f'einsum path {time.time() - t}')

    t = time.time()
    sum = 0
    for _ in range(500):
        key, _ = jr.split(key)
        x = jr.normal(key, shape=(128, 16, 8))
        out = jnp.einsum(
            'ijk,bjl,ijm,kln,nmo->bio',
            a,
            x,
            ainvnom,
            _STRUCTURE_CONST,
            _STRUCTURE_CONST,
        )
        sum += jnp.sum(out)
    jax.block_until_ready(sum)
    print(f'einsum {time.time() - t}')


if __name__ == '__main__':
    test_einsum_path()

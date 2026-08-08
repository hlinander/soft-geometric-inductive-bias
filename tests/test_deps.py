import importlib.util, pytest


def _has(mod):
    return importlib.util.find_spec(mod) is not None


def test_jax_present():
    assert _has('jax')

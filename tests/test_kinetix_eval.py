from pathlib import Path
import jax.numpy as jnp
import jax.random as jr
import jax

from experiments.train_and_eval_kinetix import Config, rollout
from experiments.kinetix_entities_dataset import (
    DataKinetixEntities,
    DataKinetixEntitiesConfig,
)
from lib.jax.clifford.mlp_jax import MLPConfig, MLP
from experiments import plot


def test_rollout():
    config = Config(
        model=MLPConfig(widths=[2, 2]),
        data=DataKinetixEntitiesConfig(
            level_path=Path('src/experiments/envs/2balls.json').resolve().as_posix(),
            n_episodes=1,
            batch_size=1,
            max_timesteps=100,
            val_chunk_len=20,
            use_polygons=False,
            use_circles=True,
            use_joints=False,
            use_thrusters=False,
            delta=True,
        ),
    )
    ds = DataKinetixEntities(config.data)
    spec = ds.data_spec()
    model = MLP(config.model, spec, key=jr.PRNGKey(0))
    frames, targets, mask = rollout(ds, model, config, n_frames=19)
    fig, axes = plot.plot_rollout(frames, targets, mask)
    fig.savefig('test.png')


if __name__ == '__main__':
    jax.config.update('jax_compilation_cache_dir', '/tmp/jax_cache')
    jax.config.update('jax_persistent_cache_min_entry_size_bytes', -1)
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 0)
    jax.config.update(
        'jax_persistent_cache_enable_xla_caches', 'xla_gpu_per_fusion_autotune_cache_dir'
    )
    # with jax.profiler.trace('/tmp/jax-trace', create_perfetto_link=True):
    test_rollout()

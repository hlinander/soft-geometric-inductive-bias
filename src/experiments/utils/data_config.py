import jax.numpy as jnp
import jax.random as jr
from pathlib import Path

from kinetix.environment.env_state import EnvState

from experiments.kinetix_entities_dataset import DataKinetixEntitiesConfig


def make_multi_rectangle_data_config(
    *,
    n_episodes: int,
    n_rectangles: int,
    batch_size: int = 128,
    data_seed: int = 0,
    level_dir: Path | None = None,
) -> DataKinetixEntitiesConfig:
    level_base = level_dir or Path('src/experiments/envs')
    level_path = (level_base / f'{n_rectangles}rectangles.json').resolve().as_posix()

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

    return DataKinetixEntitiesConfig(
        env_cfg=None,
        level_path=level_path,
        n_episodes=n_episodes,
        max_timesteps=128,
        rollout_unroll=1,
        batch_size=batch_size,
        normalize='standardize',
        delta=True,
        seed=data_seed,
        use_polygons=True,
        use_circles=False,
        use_joints=False,
        use_thrusters=False,
        reset_func=reset_func,
        val_chunk_len=128,
    )

import itertools
from typing import Callable, Dict


def get_config_grid(create_config: Callable, values_dict: Dict):
    """Creates a list of configs with all possible combinations

    >>> get_config_grid(create_config, dict(a=[1, 2], b=['a', 'b']))
    [
        create_config(a=1, b="a"),
        create_config(a=1, b="b"),
        create_config(a=2, b="a"),
        create_config(a=2, b="b")
    ]
    """
    combinations = itertools.product(*values_dict.values())
    kwarg_names = list(values_dict.keys())
    configs = []
    for values in combinations:
        kwargs = {name: val for name, val in zip(kwarg_names, values)}
        config = lambda kwargs=kwargs: create_config(**kwargs)
        configs.append(config)

    return configs

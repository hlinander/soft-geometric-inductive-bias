from tools.module import get_module_from_source_path
import argparse


def run_config(sweep_source: str, config_idx: int):
    sweep_module = get_module_from_source_path(sweep_source)

    all_configs = sweep_module.create_configs()
    sweep_module.run(all_configs[config_idx]())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sweep_source', type=str)
    ap.add_argument('config_idx', type=int)
    args = ap.parse_args()
    run_config(args.sweep_source, args.config_idx)


if __name__ == '__main__':
    main()

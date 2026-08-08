import json
import wandb

PROJECT = 'soft_equivariance_kinetix'
GROUPS = [
    'multi_rectangle_results_nonequi',
]

api = wandb.Api(timeout=1000)

for group in GROUPS:
    filters = {
        'group': group,
    }

    runs = api.runs(PROJECT, filters=filters)

    all_runs_metrics = {}
    print(f"Found {len(runs)} runs in group '{group}'. Fetching metrics...")

    for run in runs:
        print(run)
        try:
            for artifact in run.logged_artifacts():
                if artifact.type == 'wandb-history':
                    local_path = artifact.download()
                    print(local_path)
                    with open(f'{local_path}/config.json', 'w') as f:
                        json.dump(run.config, f, indent=2)
        except Exception as e:
            print(e)

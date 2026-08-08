import json
import wandb

PROJECT = 'soft_equivariance_kinetix'
GROUPS = ['multi_ball_results']

api = wandb.Api(timeout=10000)

for group in GROUPS:
    filters = {
        'group': group,
    }

    runs = api.runs(PROJECT, filters=filters)

    all_runs_metrics = {}
    print(f"Found {len(runs)} runs in group '{group}'. Fetching metrics...")

    for run in runs:
        try:
            art_path = f'{run.entity}/{run.project}/run-{run.id}-history:v0'
            art = api.artifact(art_path)
            local_path = art.download()
            with open(f'{local_path}/config.json', 'w') as f:
                json.dump(run.config, f, indent=2)
            print(local_path)
        except Exception as e:
            print(e)

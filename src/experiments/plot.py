import jax.numpy as jnp
import matplotlib.pyplot as plt
import seaborn as sns
import math


def plot_rollout(frames, targets, mask=None, labels=None, max_cols=6):
    """
    Plot predicted vs target time-series.

    Args:
        frames:  (T, D) predictions
        targets: (T, D) targets
        mask:    (D,) or (T, D) optional mask (unused here; kept for API compat)
        labels:  Optional list[str] of length D giving semantic names per trace
        max_cols: cap the number of subplot columns (for readability)
    """
    sns.set_theme(style='whitegrid')

    T, D = frames.shape
    num_variables = D if labels is None else len(labels)

    # A compact grid that stays readable
    ncols = min(max_cols, max(1, int(math.ceil(math.sqrt(num_variables)))))
    nrows = int(math.ceil(num_variables / ncols))

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(ncols * 4, nrows * 3), sharex=True)
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    time_steps = range(T)
    for i in range(num_variables):
        ax = axes[i]
        ax.plot(time_steps, frames[:, i], marker='o', linewidth=1.5, label='Pred')
        ax.plot(
            time_steps, targets[:, i], marker='x', linestyle='--', linewidth=1.0, label='Target'
        )
        title = labels[i] if (labels is not None and i < len(labels)) else f'Var {i + 1}'
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Value')
        ax.legend(loc='best', fontsize=7, frameon=True)

    # Hide any unused slots
    for j in range(num_variables, len(axes)):
        axes[j].axis('off')

    fig.tight_layout()
    return fig, axes

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

def draw_hyperbolic_reservoir(positions: np.ndarray, W: np.ndarray, save_path: str = "Figures/hyper_graph.png"):
    """Plot nodes inside unit disk and draw edges with alpha by weight."""
    pos = np.asarray(positions)
    N = pos.shape[0]
    fig, ax = plt.subplots(figsize=(6,6))
    circle = Circle((0,0), 1.0, fill=False, linewidth=1.5, color="black")
    ax.add_patch(circle)

    # edges
    vmax = np.max(np.abs(W)) if W.size else 1.0
    for i in range(N):
        for j in range(N):
            if i != j and W[i, j] != 0.0:
                x = [pos[i,0], pos[j,0]]
                y = [pos[i,1], pos[j,1]]
                a = np.clip(abs(W[i,j]) / (vmax + 1e-12), 0.05, 0.9)
                ax.plot(x, y, alpha=a, linewidth=0.5, zorder=1)

    # nodes
    ax.scatter(pos[:,0], pos[:,1], s=12, c="tab:blue", zorder=2)
    ax.set_aspect("equal")
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("HypER: Poincaré Disk Embedding")
    fig.tight_layout()
    if save_path:
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, ax

"""
Visualize the category-affinity network.

Renders the graph described in affinity_network.py:
    node size   -> category sales volume
    node colour -> Louvain community (the natural floor "zones")
    edge width  -> association strength (lift)

The figure is the artefact a merchandiser actually reads: communities suggest
zones, anchors suggest where to start, and strong edges suggest adjacencies.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless / repo-friendly
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def plot_affinity_network(
    g: nx.Graph,
    out_path: str = "outputs/affinity_network.png",
    title: str = "Category-Affinity Network — store layout decision support",
    seed: int = 42,
) -> str:
    if g.number_of_nodes() == 0:
        raise ValueError("Graph is empty — loosen min_lift / min_support.")

    # higher k spreads disconnected components apart for readability
    pos = nx.spring_layout(
        g, weight="weight", seed=seed, k=1.6, iterations=400, scale=2.0
    )

    sales = np.array([d["sales"] for _, d in g.nodes(data=True)], dtype=float)
    # scale node area to sales, with a readable floor
    smin, smax = sales.min(), sales.max()
    node_sizes = 400 + 3600 * (sales - smin) / (smax - smin + 1e-9)

    comms = [d.get("community", 0) for _, d in g.nodes(data=True)]
    n_comm = max(comms) + 1 if comms else 1
    cmap = plt.cm.get_cmap("tab10", max(n_comm, 1))
    node_colors = [cmap(c) for c in comms]

    weights = np.array([d["weight"] for _, _, d in g.edges(data=True)], dtype=float)
    if len(weights):
        wmin, wmax = weights.min(), weights.max()
        edge_widths = 0.6 + 4.0 * (weights - wmin) / (wmax - wmin + 1e-9)
    else:
        edge_widths = []

    fig, ax = plt.subplots(figsize=(14, 10))

    nx.draw_networkx_edges(
        g, pos, width=edge_widths, edge_color="#9aa0a6", alpha=0.55, ax=ax
    )
    nx.draw_networkx_nodes(
        g,
        pos,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="white",
        linewidths=1.5,
        alpha=0.95,
        ax=ax,
    )
    labels = {n: d["label"] for n, d in g.nodes(data=True)}
    # offset labels slightly above each node to reduce collision with circles
    label_pos = {n: (x, y + 0.10) for n, (x, y) in pos.items()}
    nx.draw_networkx_labels(
        g, label_pos, labels, font_size=8.5, font_color="#202124", ax=ax
    )

    ax.set_title(title, fontsize=15, fontweight="bold", pad=16)
    ax.text(
        0.5,
        -0.04,
        "Node size = category sales   •   Edge width = association strength (lift)   "
        "•   Colour = natural community (suggested zone)",
        transform=ax.transAxes,
        ha="center",
        fontsize=9.5,
        color="#5f6368",
    )
    ax.axis("off")
    fig.tight_layout()

    import os

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path

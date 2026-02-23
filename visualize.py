"""Visualization for unit-distance graphs."""

import numpy as np


def plot_graph(graph, coloring=None, title=None, filename=None):
    """Plot a unit-distance graph with optional vertex coloring.

    Args:
        graph: UnitDistanceGraph instance.
        coloring: optional list of color indices per vertex.
        title: optional plot title.
        filename: if provided, save to file instead of showing.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    # Draw edges
    for e in graph.edges:
        u, v = tuple(e)
        ax.plot([graph.positions[u, 0], graph.positions[v, 0]],
                [graph.positions[u, 1], graph.positions[v, 1]],
                'k-', linewidth=0.8, alpha=0.6)

    # Draw vertices
    color_map = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
    if coloring is not None:
        colors = [color_map[(c - 1) % len(color_map)] for c in coloring]
    else:
        colors = ['#333333'] * graph.num_vertices

    ax.scatter(graph.positions[:, 0], graph.positions[:, 1],
               c=colors, s=120, zorder=5, edgecolors='black', linewidths=1.0)

    # Label vertices
    for i in range(graph.num_vertices):
        ax.annotate(str(i), graph.positions[i], fontsize=8,
                    ha='center', va='center', color='white', fontweight='bold')

    ax.set_aspect('equal')
    ax.set_title(title or f"UDG: {graph.num_vertices} vertices, {len(graph.edges)} edges")
    ax.grid(True, alpha=0.3)

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved to {filename}")
    else:
        plt.show()
    plt.close()


def find_coloring(graph, k=3):
    """Find a single proper k-coloring, or return None if impossible."""
    adj = graph.adjacency_list()
    n = graph.num_vertices
    colors = [0] * n

    def backtrack(v):
        if v == n:
            return True
        used = {colors[u] for u in adj[v] if colors[u] != 0}
        for c in range(1, k + 1):
            if c not in used:
                colors[v] = c
                if backtrack(v + 1):
                    return True
                colors[v] = 0
        return False

    if backtrack(0):
        return colors
    return None

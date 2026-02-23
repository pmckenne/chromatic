"""Entry point for MCTS-based unit-distance graph search."""

import argparse
import numpy as np
from graph import make_single_edge, DIST_TOL
from coloring import count_colorings
from mcts import MCTS


def verify_graph(graph):
    """Verify that all edges are unit distance and report coloring count."""
    print(f"\n{'='*50}")
    print(f"Verification")
    print(f"{'='*50}")
    print(f"Vertices: {graph.num_vertices}")
    print(f"Edges: {len(graph.edges)}")

    # Check all edges are unit distance
    all_unit = True
    for e in graph.edges:
        u, v = tuple(e)
        d = np.linalg.norm(graph.positions[u] - graph.positions[v])
        if abs(d - 1.0) > DIST_TOL:
            print(f"  WARNING: edge ({u},{v}) has distance {d:.10f}")
            all_unit = False
    print(f"All edges unit distance: {all_unit}")

    # Count colorings independently
    cc = count_colorings(graph, k=3)
    print(f"3-colorings: {cc}")
    cc4 = count_colorings(graph, k=4)
    print(f"4-colorings: {cc4}")
    print(f"Chromatic number: {'> 3' if cc == 0 else '<= 3'}")

    # Print adjacency
    adj = graph.adjacency_list()
    print(f"\nAdjacency list:")
    for v in range(graph.num_vertices):
        print(f"  {v}: {sorted(adj[v])}")

    print(f"\nVertex positions:")
    for i, pos in enumerate(graph.positions):
        print(f"  {i}: ({pos[0]:.6f}, {pos[1]:.6f})")

    return cc == 0


def main():
    parser = argparse.ArgumentParser(description="MCTS search for non-3-chromatic UDGs")
    parser.add_argument('--iterations', type=int, default=5000,
                        help='Number of MCTS iterations')
    parser.add_argument('--max-vertices', type=int, default=15,
                        help='Maximum vertices per graph')
    parser.add_argument('--ucb-c', type=float, default=1.41,
                        help='UCB1 exploration constant')
    parser.add_argument('--victory-bonus', type=float, default=10.0,
                        help='Bonus for finding non-3-chromatic graph')
    parser.add_argument('--rollout-depth', type=int, default=5,
                        help='Random rollout depth per MCTS iteration')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--visualize', action='store_true',
                        help='Visualize the best graph found')
    args = parser.parse_args()

    if args.seed is not None:
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)

    root = make_single_edge()
    print(f"Starting MCTS search")
    print(f"  Iterations: {args.iterations}")
    print(f"  Max vertices: {args.max_vertices}")
    print(f"  UCB constant: {args.ucb_c}")
    print(f"  Rollout depth: {args.rollout_depth}")
    print(f"  Seed: {args.seed}")
    print()

    mcts = MCTS(
        root,
        c=args.ucb_c,
        max_vertices=args.max_vertices,
        victory_bonus=args.victory_bonus,
        rollout_depth=args.rollout_depth,
    )

    best = mcts.search(args.iterations)

    print(f"\n{'='*50}")
    print(f"Best graph found: {best.state}")
    print(f"3-colorings: {best.coloring_count}")
    print(f"{'='*50}")

    success = verify_graph(best.state)

    if success:
        print(f"\nSUCCESS: Found a non-3-chromatic unit-distance graph!")
    else:
        print(f"\nSearch did not find a non-3-chromatic graph in {args.iterations} iterations.")
        print("Try increasing --iterations or --max-vertices.")

    if args.visualize:
        from visualize import plot_graph, find_coloring
        coloring = find_coloring(best.state, k=4) if success else find_coloring(best.state, k=3)
        title = f"{'Non-3-chromatic' if success else 'Best'} UDG: {best.state.num_vertices}v, {len(best.state.edges)}e"
        plot_graph(best.state, coloring=coloring, title=title, filename="best_graph.png")


if __name__ == '__main__':
    main()

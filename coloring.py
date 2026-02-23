"""Graph coloring via backtracking search."""


def count_colorings(graph, k=3):
    """Count the number of proper k-colorings of the graph.

    Uses backtracking with forward checking (prune when a vertex has
    no available colors). Sufficient for graphs up to ~20 vertices.

    Returns integer count (0 means not k-colorable).
    """
    adj = graph.adjacency_list()
    n = graph.num_vertices
    if n == 0:
        return 1

    colors = [0] * n  # 0 = unassigned, colors are 1..k
    count = [0]

    def backtrack(v):
        if v == n:
            count[0] += 1
            return

        # Determine which colors are used by already-colored neighbors
        used = set()
        for u in adj[v]:
            if colors[u] != 0:
                used.add(colors[u])

        for c in range(1, k + 1):
            if c in used:
                continue
            colors[v] = c

            # Forward check: ensure all uncolored neighbors still have options
            feasible = True
            for u in adj[v]:
                if colors[u] != 0:
                    continue
                neighbor_used = set()
                for w in adj[u]:
                    if colors[w] != 0:
                        neighbor_used.add(colors[w])
                if len(neighbor_used) >= k:
                    feasible = False
                    break

            if feasible:
                backtrack(v + 1)

            colors[v] = 0

    backtrack(0)
    return count[0]

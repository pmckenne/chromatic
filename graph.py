"""Unit-distance graph representation."""

import numpy as np
from itertools import combinations


DIST_TOL = 1e-9


class UnitDistanceGraph:
    """A graph where all edges connect vertices at unit distance in the plane."""

    def __init__(self, positions, edges=None):
        """
        Args:
            positions: (n, 2) numpy array of vertex coordinates.
            edges: set of frozenset pairs, or None to auto-detect from positions.
        """
        self.positions = np.array(positions, dtype=np.float64)
        if edges is not None:
            self.edges = set(edges)
        else:
            self.edges = set()
            self._detect_unit_edges(range(len(self.positions)))

    @property
    def num_vertices(self):
        return len(self.positions)

    def _detect_unit_edges(self, new_indices):
        """Add edges between new vertices and all others at unit distance."""
        n = len(self.positions)
        for i in new_indices:
            for j in range(n):
                if i == j:
                    continue
                d = np.linalg.norm(self.positions[i] - self.positions[j])
                if abs(d - 1.0) < DIST_TOL:
                    self.edges.add(frozenset((i, j)))

    def adjacency_list(self):
        """Return adjacency list as dict of sets."""
        adj = {i: set() for i in range(self.num_vertices)}
        for e in self.edges:
            u, v = e
            adj[u].add(v)
            adj[v].add(u)
        return adj

    def get_actions(self):
        """Return valid actions: new vertex positions from unit-circle intersections.

        For each pair (i, j) with 0 < dist < 2, compute the two intersection
        points of unit circles centered at i and j. Skip points that coincide
        with existing vertices.

        Returns list of (new_position,) tuples.
        """
        actions = []
        n = self.num_vertices
        for i, j in combinations(range(n), 2):
            pi, pj = self.positions[i], self.positions[j]
            d = np.linalg.norm(pj - pi)
            if d < DIST_TOL or d > 2.0 - DIST_TOL:
                continue

            # Intersection of two unit circles
            # Midpoint + offset perpendicular to the line connecting centers
            mid = (pi + pj) / 2.0
            # Half-distance between intersection points along perpendicular
            h = np.sqrt(1.0 - (d / 2.0) ** 2)
            # Unit vector along pi->pj and perpendicular
            uvec = (pj - pi) / d
            perp = np.array([-uvec[1], uvec[0]])

            for sign in (1.0, -1.0):
                new_pos = mid + sign * h * perp
                # Skip if too close to an existing vertex
                if self._is_duplicate(new_pos):
                    continue
                actions.append(new_pos)

        return actions

    def _is_duplicate(self, pos):
        """Check if pos is within tolerance of any existing vertex."""
        if self.num_vertices == 0:
            return False
        dists = np.linalg.norm(self.positions - pos, axis=1)
        return np.any(dists < DIST_TOL)

    def apply_action(self, new_pos):
        """Return a new graph with the added vertex and all unit-distance edges."""
        new_positions = np.vstack([self.positions, new_pos])
        new_edges = set(self.edges)
        new_idx = len(self.positions)
        # Detect unit edges from new vertex to all existing
        for j in range(new_idx):
            d = np.linalg.norm(new_positions[new_idx] - new_positions[j])
            if abs(d - 1.0) < DIST_TOL:
                new_edges.add(frozenset((new_idx, j)))
        return UnitDistanceGraph(new_positions, new_edges)

    def canonical_hash(self):
        """Hash based on sorted degree sequence and sorted adjacency structure.

        This is a heuristic for graph isomorphism — not perfect, but cheap.
        """
        adj = self.adjacency_list()
        n = self.num_vertices
        degrees = sorted(len(adj[i]) for i in range(n))
        # Sorted edge set (normalized)
        sorted_edges = tuple(sorted(tuple(sorted(e)) for e in self.edges))
        return hash((tuple(degrees), sorted_edges))

    def __repr__(self):
        return f"UnitDistanceGraph(vertices={self.num_vertices}, edges={len(self.edges)})"


def make_single_edge():
    """Create the simplest unit-distance graph: two vertices at distance 1."""
    positions = np.array([[0.0, 0.0], [1.0, 0.0]])
    edges = {frozenset((0, 1))}
    return UnitDistanceGraph(positions, edges)

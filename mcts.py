"""Monte Carlo Tree Search for unit-distance graph construction."""

import math
import random
from coloring import count_colorings


class MCTSNode:
    """A node in the MCTS tree."""

    def __init__(self, state, parent=None, action=None):
        self.state = state
        self.parent = parent
        self.action = action
        self.children = []
        self.visits = 0
        self.value = 0.0
        self._untried_actions = None
        self._coloring_count = None

    @property
    def coloring_count(self):
        if self._coloring_count is None:
            self._coloring_count = count_colorings(self.state)
        return self._coloring_count

    def untried_actions(self):
        if self._untried_actions is None:
            self._untried_actions = list(self.state.get_actions())
            random.shuffle(self._untried_actions)
        return self._untried_actions

    def is_fully_expanded(self):
        return len(self.untried_actions()) == 0

    def is_terminal(self, max_vertices):
        return self.coloring_count == 0 or self.state.num_vertices >= max_vertices

    def ucb1(self, c):
        if self.visits == 0:
            return float('inf')
        exploitation = self.value / self.visits
        exploration = c * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploitation + exploration

    def best_child(self, c):
        return max(self.children, key=lambda ch: ch.ucb1(c))

    def expand(self):
        action = self.untried_actions().pop()
        new_state = self.state.apply_action(action)
        child = MCTSNode(new_state, parent=self, action=action)
        self.children.append(child)
        return child

    def __repr__(self):
        return (f"MCTSNode(state={self.state}, visits={self.visits}, "
                f"value={self.value:.2f}, colorings={self.coloring_count})")


class MCTS:
    """Monte Carlo Tree Search for finding non-3-chromatic unit-distance graphs."""

    def __init__(self, root_state, c=1.41, max_vertices=15,
                 normalization=100.0, vertex_penalty=0.01,
                 victory_bonus=100.0, rollout_depth=5):
        self.root = MCTSNode(root_state)
        self.c = c
        self.max_vertices = max_vertices
        self.normalization = normalization
        self.vertex_penalty = vertex_penalty
        self.victory_bonus = victory_bonus
        self.rollout_depth = rollout_depth
        self.best_node = self.root
        self.best_coloring_count = self.root.coloring_count

    def reward(self, state):
        """reward(graph) = -count_colorings(graph, k=3) / normalization
                           - vertex_penalty * num_vertices
        With a large bonus when coloring count hits 0.
        """
        cc = count_colorings(state)
        n = state.num_vertices
        if cc == 0:
            return self.victory_bonus - self.vertex_penalty * n
        return -cc / self.normalization - self.vertex_penalty * n

    def _rollout(self, state):
        """Random rollout from state up to rollout_depth steps."""
        current = state
        for _ in range(self.rollout_depth):
            if current.num_vertices >= self.max_vertices:
                break
            if count_colorings(current) == 0:
                break
            actions = current.get_actions()
            if not actions:
                break
            current = current.apply_action(random.choice(actions))
        return self.reward(current)

    def _select(self, node):
        while not node.is_terminal(self.max_vertices):
            if not node.is_fully_expanded():
                return node
            node = node.best_child(self.c)
        return node

    def _expand(self, node):
        if node.is_terminal(self.max_vertices) or node.is_fully_expanded():
            return node
        return node.expand()

    def _backpropagate(self, node, reward):
        while node is not None:
            node.visits += 1
            node.value += reward
            node = node.parent

    def _update_best(self, node):
        cc = node.coloring_count
        if cc < self.best_coloring_count:
            self.best_coloring_count = cc
            self.best_node = node
        elif (cc == self.best_coloring_count and
              node.state.num_vertices < self.best_node.state.num_vertices):
            self.best_node = node

    def search(self, iterations, verbose=True):
        for i in range(iterations):
            node = self._select(self.root)
            child = self._expand(node)
            self._update_best(child)
            r = self._rollout(child.state)
            self._backpropagate(child, r)

            if verbose and (i + 1) % 200 == 0:
                best = self.best_node
                print(f"Iter {i+1}/{iterations}: "
                      f"best cc={self.best_coloring_count} "
                      f"v={best.state.num_vertices} e={len(best.state.edges)} "
                      f"root_visits={self.root.visits}")

            if self.best_coloring_count == 0:
                if verbose:
                    print(f"Found non-3-chromatic graph at iteration {i+1}!")
                break

        return self.best_node

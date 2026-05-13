# gnn_ppo_env.py

import gymnasium as gym
import numpy as np
from gymnasium import spaces
import torch
import networkx as nx
from collections import Counter


class GraphColoringGNNEnv(gym.Env):
    """
    PPO environment for graph coloring on top of a frozen GNN encoder.

    Framing: each step is one subproblem in a DP-like iteration. DSATUR ordering
    sequences the subproblems, the slot window bounds the per-step choice set,
    the policy is the greedy pick. RL learns to compose the small encoder-grounded
    subgraph decisions into a full coloring.

    Sliding window (use_slot_window=True) is the main mechanic. Policy sees a
    fixed visible color space of slot_window_size slots (5, 7, 9 tested). Each step
    the env remaps those slots to the current best valid global colors, ordered
    by reuse. Policy stays in a small action space while the global palette can
    grow, the shift is what counteracts the explosion. Full notes in DESIGN.md.
    """

    metadata = {"render.modes": ["human"]}

    MAX_GLOBAL_COLORS = 128

    def __init__(self, pyg_graph, gnn_model, num_colors, max_nodes, use_slot_window=False, slot_window_size=7,
                 node_window_size=8, nodes_per_batch=1):
        super().__init__()

        self.graph = pyg_graph
        self.num_nodes = pyg_graph.num_nodes
        self.max_nodes = max_nodes
        self.use_slot_window = use_slot_window
        self.slot_window_size = slot_window_size
        # node_window_size / nodes_per_batch: look at next N uncolored by DSATUR, color the most constraining ones
        # tested 2-3 nodes_per_batch, underperformed single-node; kept for reproducibility
        self.node_window_size = node_window_size
        self.nodes_per_batch = min(max(1, nodes_per_batch), node_window_size)
        # when using slot window the policy interface is fixed at slot_window_size regardless of actual palette size
        self.num_colors = self.slot_window_size if use_slot_window else num_colors

        # freeze gnn and compute embeddings
        # encoder stays fixed so ppo only learns the coloring policy, not the graph representation
        self.gnn = gnn_model
        self.gnn.eval()
        self.embed_dim = self.gnn.hidden_channels

        for p in self.gnn.parameters():
            p.requires_grad = False

        with torch.no_grad():
            assert hasattr(self.graph, "x"), "ERROR: graph has no node features!"
            assert self.graph.x.dim() == 2, f"graph.x must be 2D, got {self.graph.x.dim()}"
            assert self.graph.x.size(1) == 3, f"Expected 3 input features, got {self.graph.x.size(1)}"

            emb = self.gnn.encode(self.graph).detach().cpu().numpy()

        self.embeddings = emb
        self.hidden_dim = emb.shape[1]

        # build neighbor map and structural features
        # degrees/core normalized so they're on the same scale as embeddings
        G_nx = nx.Graph()
        G_nx.add_nodes_from(range(self.num_nodes))
        edges = self.graph.edge_index.t().tolist()
        G_nx.add_edges_from(edges)
        self.G = G_nx

        self.edges = edges
        self.neighbors = {i: set() for i in range(self.num_nodes)}
        for u, v in edges:
            self.neighbors[u].add(v)
            self.neighbors[v].add(u)

        self.degrees = np.array([len(self.neighbors[i]) for i in range(self.num_nodes)], dtype=np.float32)
        self.clustering = np.array([nx.clustering(G_nx, i) for i in range(self.num_nodes)], dtype=np.float32)
        self.core = np.array([nx.core_number(G_nx)[i] for i in range(self.num_nodes)], dtype=np.float32)

        self.degrees /= (self.degrees.max() + 1e-6)
        self.core = self.core / (self.core.max() + 1e-6)

        # define action and observation spaces
        # action 0 is always invalid (shifted space so ppo cant accidentally pick it)
        self.action_space = spaces.Discrete(self.num_colors + 1)

        # obs layout: embedding + 3 structural + one-hot color + next-node flag + padding flag
        self.obs_dim = self.embed_dim + 3 + self.num_colors + 2

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.max_nodes, self.obs_dim),
            dtype=np.float32,
        )

        self.slot_to_global = None
        self.current_batch = []
        self.reset()

    def _update_slot_to_global(self):
        """Map the N visible slots to the best valid global colors for current_node.

        Slots are ordered by reuse frequency so the policy is incentivized to reuse
        existing colors before opening new ones. This is called every step so the
        mapping stays current as the palette grows.
        """
        k = self.slot_window_size
        if self.current_node is None:
            self.slot_to_global = [0] * k
            return

        # collect colors already used by neighbors (cant reuse these)
        neighbor_colors = {
            self.coloring[nb] for nb in self.neighbors[self.current_node]
            if self.coloring[nb] != -1
        }

        # valid = existing palette minus neighbor colors, plus one new color if under cap
        valid = [c for c in range(self.colors_used) if c not in neighbor_colors]
        if self.colors_used < self.MAX_GLOBAL_COLORS:
            valid.append(self.colors_used)

        # sort by reuse frequency so slots bias toward existing colors
        counts = Counter(int(self.coloring[v]) for v in range(self.num_nodes) if self.coloring[v] >= 0)
        valid_sorted = sorted(valid, key=lambda c: -counts.get(c, 0))

        slot_to_global = list(valid_sorted[:k])
        while len(slot_to_global) < k:
            slot_to_global.append(self.colors_used)
        self.slot_to_global = slot_to_global[:k]

    def _saturation(self, v):
        # number of distinct colors used by neighbors, dsatur ordering key
        return len({self.coloring[u] for u in self.neighbors[v] if self.coloring[u] != -1})

    def _get_next_batch(self):
        # dsatur ordering sequences the subproblems for the dp-like iteration
        # pick the most constrained uncolored nodes to color next
        # saturation first, degree as tiebreak
        if not self.uncolored:
            return []
        key = lambda v: (self._saturation(v), len(self.neighbors[v]))
        candidates = sorted(self.uncolored, key=key, reverse=True)[:self.node_window_size]
        return list(candidates[:self.nodes_per_batch])

    def _select_next_node(self):
        batch = self._get_next_batch()
        return batch[0] if batch else None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        # fresh coloring state
        self.coloring = np.full(self.num_nodes, -1, dtype=np.int32)
        self.uncolored = set(range(self.num_nodes))
        self.colors_used = 0

        # initialize node order and first batch
        self.node_order = list(range(self.num_nodes))
        self.current_batch = self._get_next_batch()
        self.current_node = self.current_batch[0] if self.current_batch else None

        # recompute embeddings per episode so reset is clean
        with torch.no_grad():
            emb = self.gnn.encode(self.graph).detach().cpu().numpy()
        self.embeddings = emb

        # initialize slot mapping before first observation
        if self.use_slot_window:
            self._update_slot_to_global()

        obs = self._get_state()
        action_mask = self.get_valid_actions()

        return obs, {"action_mask": action_mask}

    def get_valid_actions(self):
        mask = np.zeros(self.num_colors + 1, dtype=np.float32)

        if self.current_node is None:
            return mask

        if self.use_slot_window:
            # all slots are valid - slot_to_global was already built from legal options only
            mask[1:] = 1.0
            return mask

        # valid = colors in existing palette not used by neighbors + one new color
        allowed = np.zeros(self.num_colors, dtype=np.float32)
        neighbor_colors = {self.coloring[nb] for nb in self.neighbors[self.current_node] if self.coloring[nb] != -1}
        for c in range(min(self.colors_used + 1, self.num_colors)):
            if c not in neighbor_colors:
                allowed[c] = 1.0
        mask[1:] = allowed
        mask[0] = 0.0
        return mask

    def step(self, action):
        valid = self.get_valid_actions()

        # if ppo picks an invalid action, penalize and force the first legal one
        # force_new_color handles the edge case where no existing color is valid
        force_new_color = False
        if valid[action] == 0.0:
            reward = -10.0
            legal = np.where(valid == 1.0)[0]
            if len(legal) == 0:
                force_new_color = True
                action = 1
            else:
                action = int(legal[0])
        else:
            reward = 1.0

        # map slot action to global color index
        # slot window keeps the policy interface fixed; actual color applied may be much higher
        if self.use_slot_window:
            a = int(self.slot_to_global[action - 1])
        elif force_new_color:
            a = int(self.colors_used)
        else:
            a = action - 1

        node = self.current_node
        if node is None:
            return self._get_state(), 0.0, True, False, {"action_mask": valid}

        # apply color and update palette size
        self.coloring[node] = a
        self.colors_used = max(self.colors_used, a + 1)
        self.uncolored.remove(node)

        # penalize any conflicts introduced by this assignment
        conflicts = sum(1 for nb in self.neighbors[node] if self.coloring[nb] == a)
        reward -= 5.0 * conflicts

        # advance to next node - exhaust current batch before pulling a new one
        if not self.uncolored:
            done = True
            self.current_node = None
        else:
            done = False
            self.current_batch = [n for n in self.current_batch if n != node]
            if self.current_batch:
                self.current_node = self.current_batch[0]
            else:
                self.current_batch = self._get_next_batch()
                self.current_node = self.current_batch[0] if self.current_batch else None
            if self.use_slot_window:
                self._update_slot_to_global()

        # end of episode reward shaping
        # bonus for valid coloring, penalty scales with number of colors used
        if done:
            total_conflicts = sum(
                1 for u, v in self.edges if self.coloring[u] == self.coloring[v]
            )
            colors_used = len({c for c in self.coloring if c != -1})

            if total_conflicts == 0:
                reward += 50.0

            reward -= 0.5 * colors_used

            return self._get_state(), float(reward), True, False, {
                "conflicts": int(total_conflicts),
                "colors_used": int(colors_used),
                "action_mask": self.get_valid_actions()
            }

        return self._get_state(), float(reward), False, False, {
            "action_mask": self.get_valid_actions()
        }

    def _get_state(self):
        """
        Build observation matrix of shape (max_nodes, obs_dim).
        Layout per row: [gnn embedding | degree, clustering, core | one-hot color | next-node flag | padding flag]
        Structural dims are computed at init and left as zeros here since ppo doesnt use them directly.
        """
        embed_dim = self.embed_dim
        k = self.num_colors
        OBS_DIM = self.obs_dim

        # invert slot_to_global for obs encoding when using window
        if self.use_slot_window and self.slot_to_global is not None:
            global_to_slot = {int(g): i for i, g in enumerate(self.slot_to_global)}
        else:
            global_to_slot = None

        obs = np.zeros((self.max_nodes, OBS_DIM), dtype=np.float32)
        limit = min(self.num_nodes, self.max_nodes)

        for i in range(limit):
            v = self.node_order[i]
            c = self.coloring[v]

            row = np.zeros(OBS_DIM, dtype=np.float32)
            row[:embed_dim] = self.embeddings[v]

            base = embed_dim + 3  # offset past structural dims

            # one-hot color: map global color to slot index if using window
            if global_to_slot is not None:
                if c >= 0 and c in global_to_slot:
                    row[base + global_to_slot[c]] = 1.0
            elif 0 <= c < k:
                row[base + c] = 1.0

            row[base + k] = 1.0 if v == self.current_node else 0.0
            row[base + k + 1] = 0.0  # padding flag (0 = real node)

            obs[i] = row

        return obs

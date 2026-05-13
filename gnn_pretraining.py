import os
import networkx as nx


# dimacs loading
def load_dimacs_graph(path):
    G = nx.Graph()
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("c") or line.startswith("p"):
                continue

            # accept both lowercase 'e' and uppercase 'E' edge lines
            if line.lower().startswith("e"):
                parts = line.split()
                if len(parts) < 3:
                    continue
                _, u, v = parts
                # dimacs vertices are 1-based, convert to 0-based for python
                u = int(u) - 1
                v = int(v) - 1
                G.add_edge(u, v)

    # add isolated nodes back in so range 0..n-1 is always present
    if len(G.nodes) > 0:
        n = max(G.nodes) + 1
        G.add_nodes_from(range(n))
    return G


# load all .col graphs in a folder with <= max_nodes nodes
def load_small_graphs(folder, max_nodes=49):
    graphs = []
    for fname in os.listdir(folder):
        if not fname.endswith(".col"):
            continue
        path = os.path.join(folder, fname)
        G = load_dimacs_graph(path)
        if G.number_of_nodes() <= max_nodes:
            graphs.append((fname, G))
    return graphs



# cp-sat optimal coloring
from ortools.sat.python import cp_model
from networkx.algorithms.coloring import greedy_color


# returns: (node_colors: dict node -> color_index, num_colors)
def solve_optimal_coloring(G):
    n = G.number_of_nodes()
    if n == 0:
        return {}, 0

    # use dsatur as the upper bound on number of colors needed
    # tightens the cp-sat search space significantly
    dsatur_colors = greedy_color(G, strategy="saturation_largest_first")
    ub = max(dsatur_colors.values()) + 1

    model = cp_model.CpModel()

    # x[v,c] = 1 if node v takes color c
    x = {}
    for v in G.nodes():
        for c in range(ub):
            x[(v, c)] = model.NewBoolVar(f"x_{v}_{c}")

        # exactly one color per vertex
        model.Add(sum(x[(v, c)] for c in range(ub)) == 1)

    # adjacent vertices cant share a color
    for u, v in G.edges():
        for c in range(ub):
            model.Add(x[(u, c)] + x[(v, c)] <= 1)

    # y[c] = 1 if color c is used by any node, lets us minimize palette size
    y = [model.NewBoolVar(f"y_{c}") for c in range(ub)]
    for v in G.nodes():
        for c in range(ub):
            model.Add(x[(v, c)] <= y[c])

    # objective: minimize number of distinct colors
    model.Minimize(sum(y))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 30.0  # cap so training doesnt hang
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError("No feasible coloring found")

    # extract the chosen color per vertex
    node_colors = {}
    for v in G.nodes():
        for c in range(ub):
            if solver.BooleanValue(x[(v, c)]):
                node_colors[v] = c
                break

    used_colors = {node_colors[v] for v in G.nodes()}
    return node_colors, len(used_colors)


# canonicalize cp-sat color ids so they match dsatur appearance order
# without this, the same coloring can have arbitrary color labels across graphs
def normalize_colors_with_dsatur(G, cp_sat_colors):
    """
      1. run dsatur to get a node ordering
      2. for each node in that order, record the first time each cp-sat color appears
      3. assign normalized ids 0,1,2... based on appearance order
      4. remap colors
    returns:
        normalized_colors: dict(node -> canonical_color_id)
    """
    # dsatur ordering, dict preserves insertion order in py3.7+
    dsatur_raw = greedy_color(G, strategy="saturation_largest_first")
    dsatur_order = list(dsatur_raw.keys())

    # walk the order and assign each cp-sat color a canonical id on first sight
    seen = {}
    next_color_id = 0

    for v in dsatur_order:
        c = cp_sat_colors[v]
        if c not in seen:
            seen[c] = next_color_id
            next_color_id += 1

    # apply the remap
    normalized_colors = {v: seen[cp_sat_colors[v]] for v in G.nodes()}

    return normalized_colors



# pyg conversion + dataset

import torch
from torch_geometric.data import Data, InMemoryDataset


def graph_to_pyg(G, node_colors):
    """
    Convert a networkx graph to a PyG Data object with 3 node features:
    degree, clustering coefficient, core number.
    """

    # canonical 0..n-1 ordering so feature/edge indices line up
    nodes = sorted(G.nodes())
    node_index = {v: i for i, v in enumerate(nodes)}

    # structural features used by the gnn
    degrees = dict(G.degree())
    clustering = nx.clustering(G)
    core = nx.core_number(G)

    # build feature matrix
    x_list = []
    for v in nodes:
        x_list.append([
            float(degrees.get(v, 0.0)),
            float(clustering.get(v, 0.0)),
            float(core.get(v, 0.0)),
        ])

    x = torch.tensor(x_list, dtype=torch.float32)

    # shape guard, gnn assumes (n, 3)
    if x.dim() != 2 or x.size(1) != 3:
        raise ValueError(
            f"Bad x shape {x.shape} for nodes {nodes}. "
            f"x_list={x_list}"
        )

    # edge index needs both directions for an undirected graph
    edges = []
    for u, v in G.edges():
        ui = node_index[u]
        vi = node_index[v]
        edges.append([ui, vi])
        edges.append([vi, ui])

    if len(edges) > 0:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    # labels for supervised gnn (ppo doesnt use these)
    y = torch.tensor([node_colors[v] for v in nodes], dtype=torch.long)

    return Data(x=x, edge_index=edge_index, y=y)


class ColoringDataset(InMemoryDataset):
    def __init__(self, graph_tuples, transform=None, pre_transform=None):
        """graph_tuples: list of (name, networkx graph, node_colors_dict)"""
        self.graph_tuples = graph_tuples
        super().__init__(".", transform, pre_transform)
        self.data, self.slices = self.collate(
            [graph_to_pyg(G, colors) for _, G, colors in graph_tuples]
        )


# build (name, G, normalized_colors) tuples from dimacs at most max_nodes nodes
def build_coloring_dataset(folder, max_nodes=49):
    graphs = load_small_graphs(folder, max_nodes=max_nodes)

    graph_tuples = []
    for name, G in graphs:
        colors_raw, _ = solve_optimal_coloring(G)
        colors = normalize_colors_with_dsatur(G, colors_raw)
        graph_tuples.append((name, G, colors))

    return graph_tuples


# total number of distinct color classes across all graphs (drives gnn output size)
def get_num_colors_from_graph_tuples(graph_tuples):
    max_color = 0
    for _, _, colors in graph_tuples:
        if colors:
            max_color = max(max_color, max(colors.values()))
    return max_color + 1  # colors are 0-indexed



# gnn model

import torch.nn as nn
from torch_geometric.nn import GCNConv


class GNNColoringModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_colors):
        super().__init__()
        # 2 layers is deliberate, keeps the receptive field at the small subgraph scale
        # where cp-sat can actually give optimal labels. global composition is the rls job.
        # encoder + linear classifier for supervised pretraining; ppo only uses encode()
        # so the classifier head gets stripped on load
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.out = nn.Linear(hidden_channels, num_colors)

        self.hidden_channels = hidden_channels
        self.num_colors = num_colors


    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = self.conv2(x, edge_index)
        x = x.relu()
        x = self.out(x)
        return x  # [num_nodes, num_colors]

    # hidden node embeddings, used by ppo env as input features
    def encode(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = self.conv2(x, edge_index)
        x = x.relu()
        return x  # [num_nodes, hidden_channels]



# supervised training entry point

from torch_geometric.loader import DataLoader


def train_supervised(dataset, num_colors, hidden=32, epochs=50, batch_size=1, lr=1e-3):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = GNNColoringModel(
        in_channels=dataset.num_node_features,
        hidden_channels=hidden,
        num_colors=num_colors,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total_nodes = 0
        correct = 0

        for batch in loader:
            optimizer.zero_grad()
            out = model(batch)  # [total_nodes_in_batch, num_colors]
            loss = criterion(out, batch.y)
            loss.backward()
            optimizer.step()

            total_loss += float(loss) * batch.num_nodes
            total_nodes += batch.num_nodes

            preds = out.argmax(dim=-1)
            correct += int((preds == batch.y).sum())

        avg_loss = total_loss / total_nodes if total_nodes > 0 else 0.0
        acc = correct / total_nodes if total_nodes > 0 else 0.0
        print(f"Epoch {epoch+1}: loss={avg_loss:.4f}, acc={acc:.4f}")

    return model



# main: supervised gnn training entry point

if __name__ == "__main__":
    from config import PRETRAIN_MAX_NODES

    DIMACS_DIR = "dimacs_all/instances"

    # only pretrain on graphs small enough for cp-sat to finish reliably
    small_graphs = load_small_graphs(DIMACS_DIR, max_nodes=PRETRAIN_MAX_NODES)
    print(f"Found {len(small_graphs)} graphs (<= {PRETRAIN_MAX_NODES} nodes) for pretraining")

    # cp-sat labels; skip the ones it times out on
    graph_tuples = []
    skipped = 0
    for name, G in small_graphs:
        try:
            colors_raw, _ = solve_optimal_coloring(G)
            colors = normalize_colors_with_dsatur(G, colors_raw)
            graph_tuples.append((name, G, colors))
        except Exception as e:
            skipped += 1
            print(f"  Skip {name} (CP-SAT failed: {e})")
    if skipped:
        print(f"Skipped {skipped} graphs; using {len(graph_tuples)} for pretraining.")

    num_colors = get_num_colors_from_graph_tuples(graph_tuples)
    print(f"Num distinct canonical colors across dataset: {num_colors}")

    dataset = ColoringDataset(graph_tuples)

    # train supervised gnn
    model = train_supervised(
        dataset,
        num_colors=num_colors,
        hidden=32,
        epochs=50,
        batch_size=1,
        lr=1e-3,
    )

    # save encoder weights for ppo to consume later
    torch.save(model.state_dict(), "gnn_small.pt")
    print("\nSaved new supervised GNN -> gnn_small.pt")

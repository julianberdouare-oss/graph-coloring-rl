# train_ppo.py
#
# Train PPO on graph coloring with a frozen GNN encoder + GraphColoringGNNEnv.
# Training teaches the policy to compose the encoder-grounded subgraph decisions
# into a globally consistent coloring across the dp-like step sequence.
#
# Usage:
#   python train_ppo.py                    # slot window W=7, MAX_NODES from config
#   python train_ppo.py --no-slot-window   # legacy fixed palette
#   python train_ppo.py --window-size 9 --timesteps 300000

import argparse
import os
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import DummyVecEnv

from config import MAX_NODES
from gnn_pretraining import (
    load_small_graphs,
    solve_optimal_coloring,
    normalize_colors_with_dsatur,
    get_num_colors_from_graph_tuples,
    graph_to_pyg,
    GNNColoringModel,
)

from gnn_ppo_env import GraphColoringGNNEnv


def build_graph_data(dimacs_dir, max_nodes):
    """
    Load DIMACS graphs (<= max_nodes) and compute canonical colorings via CP-SAT.
    Graphs where CP-SAT fails (timeout or infeasible) are skipped so training
    set is only instances we could solve exactly.
    """
    small_graphs = load_small_graphs(dimacs_dir, max_nodes=max_nodes)
    print(f"Loaded {len(small_graphs)} graphs (<= {max_nodes} nodes)")

    # cp-sat with a wall-time cap; skip anything that doesnt return optimal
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
        print(f"Skipped {skipped} graphs; training on {len(graph_tuples)}.")

    num_colors = get_num_colors_from_graph_tuples(graph_tuples)
    print(f"Max number of canonical colors across training graphs: {num_colors}")

    # convert to pyg data for the gnn encoder
    pyg_graphs = []
    for name, G, colors in graph_tuples:
        data = graph_to_pyg(G, colors)
        pyg_graphs.append((name, G, colors, data))

    return pyg_graphs, num_colors


def make_vec_env(pyg_graphs, gnn_model, num_colors, max_nodes, use_slot_window=False, slot_window_size=7,
                 node_window_size=8, nodes_per_batch=1):
    """Create a vectorized env with one env per DIMACS graph."""
    def make_env_fn(pyg_data):
        def _thunk():
            return GraphColoringGNNEnv(
                pyg_graph=pyg_data,
                gnn_model=gnn_model,
                num_colors=num_colors,
                max_nodes=max_nodes,
                use_slot_window=use_slot_window,
                slot_window_size=slot_window_size,
                node_window_size=node_window_size,
                nodes_per_batch=nodes_per_batch,
            )
        return _thunk

    env_fns = []
    for (name, G, colors, data) in pyg_graphs:
        env_fns.append(make_env_fn(data))

    vec_env = DummyVecEnv(env_fns)
    return vec_env


def main():
    parser = argparse.ArgumentParser(description="Train PPO for graph coloring.")
    parser.add_argument("--no-slot-window", action="store_true", help="Disable sliding window (default: use slot window).")
    parser.add_argument("--window-size", type=int, default=7, choices=[5, 6, 7, 8, 9], help="Slot window size (5-9).")
    parser.add_argument("--node-window-size", type=int, default=8, help="Node window: next N uncolored by DSATUR to pick from.")
    parser.add_argument("--nodes-per-batch", type=int, default=1, choices=[1, 2, 3], help="Color this many most-constraining nodes per batch (2-3 = new batching).")
    parser.add_argument("--timesteps", type=int, default=200_000, help="Total PPO timesteps.")
    args = parser.parse_args()
    use_slot_window = not args.no_slot_window

    DIMACS_DIR = "dimacs_all/instances"
    HIDDEN_DIM = 32      # must match gnn_pretraining
    IN_CHANNELS = 3      # [degree, clustering, core] as in gnn_pretraining
    GNN_WEIGHTS_PATH = "gnn_small.pt"
    if use_slot_window:
        PPO_SAVE_PATH = f"ppo_gnn_model_w{args.window_size}"
    else:
        PPO_SAVE_PATH = "ppo_gnn_model"

    # max_nodes from config drives obs padding; train only on graphs cp-sat solves
    print(f"MAX_NODES = {MAX_NODES} (from config)")

    # build training graphs + pyg data + num_colors
    pyg_graphs, num_colors = build_graph_data(DIMACS_DIR, MAX_NODES)

    if len(pyg_graphs) == 0:
        raise RuntimeError("No training graphs found. Check DIMACS_DIR and files.")

    # load frozen gnn encoder (or untrained if weights missing)
    # strip classifier head so pretrained num_colors can differ from current one
    gnn = GNNColoringModel(
        in_channels=IN_CHANNELS,
        hidden_channels=HIDDEN_DIM,
        num_colors=max(num_colors, args.window_size if use_slot_window else num_colors),
    )
    if os.path.isfile(GNN_WEIGHTS_PATH):
        state_dict = torch.load(GNN_WEIGHTS_PATH, map_location="cpu")
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith("out.")}
        gnn.load_state_dict(state_dict, strict=False)
        print(f"Loaded GNN encoder from {GNN_WEIGHTS_PATH}")
    else:
        print(f"Warning: {GNN_WEIGHTS_PATH} not found. Using untrained GNN.")
    gnn.eval()
    for p in gnn.parameters():
        p.requires_grad = False

    # vectorized env, one env per training graph
    vec_env = make_vec_env(
        pyg_graphs, gnn, num_colors, MAX_NODES,
        use_slot_window=use_slot_window,
        slot_window_size=args.window_size,
        node_window_size=args.node_window_size,
        nodes_per_batch=args.nodes_per_batch,
    )

    # define ppo
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
    )

    # train
    TOTAL_TIMESTEPS = args.timesteps
    print(f"Starting PPO training for {TOTAL_TIMESTEPS} timesteps (slot_window={use_slot_window}, size={args.window_size})...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    print("PPO training complete.")

    # save policy weights
    model.save(PPO_SAVE_PATH)
    print(f"Saved PPO model to: {PPO_SAVE_PATH}.zip")


if __name__ == "__main__":
    main()

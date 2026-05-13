"""
Compare PPO with sliding window sizes 5, 7, and 9.

Trains one model per window size (if not already present), then evaluates each
on the same DIMACS graphs and prints a comparison table.

Usage:
  python compare_window_sizes.py              # eval only (requires existing ppo_gnn_model_w5.zip etc.)
  python compare_window_sizes.py --train      # train 5, 7, 9 then compare (long)
  python compare_window_sizes.py --train --timesteps 50000   # shorter training for quick comparison
"""

import argparse
import os
import subprocess
import sys

from config import MAX_NODES
from evaluate_ppo import (
    load_encoder,
    evaluate_one_graph,
    dsatur_baseline,
    DIMACS_DIR,
)
from gnn_pretraining import load_dimacs_graph as load_dimacs
from stable_baselines3 import PPO

DEVICE = "cpu"


def get_graph_list():
    """Graphs with <= MAX_NODES (must match policys obs shape; from config)."""
    files = sorted(
        f for f in os.listdir(DIMACS_DIR)
        if f.endswith(".col") or f.endswith(".txt")
    )
    graphs = []
    for filename in files:
        path = os.path.join(DIMACS_DIR, filename)
        G = load_dimacs(path)
        if G.number_of_nodes() > MAX_NODES:
            continue
        graphs.append((filename, G))
    return graphs


def run_eval_for_window(model_path, slot_window_size, graphs, gnn):
    """Run evaluation for one window size; return list of (filename, ppo_colors, valid)."""
    if not os.path.isfile(model_path):
        return None
    model = PPO.load(model_path, device=DEVICE)
    results = []
    for filename, G in graphs:
        try:
            res = evaluate_one_graph(
                model, gnn, G, filename,
                slot_window_size=slot_window_size,
                verbose=False,
                max_nodes=MAX_NODES,
            )
            results.append((filename, res["colors"], res["valid"]))
        except Exception as e:
            # skip any graph the env errors on so the rest of the sweep finishes
            results.append((filename, -1, False))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="Train models for 5, 7, 9 before comparing.")
    parser.add_argument("--timesteps", type=int, default=100_000, help="PPO timesteps per model when --train.")
    args = parser.parse_args()

    WINDOW_SIZES = [5, 7, 9]

    # optionally train each window size first (skips if .zip already exists)
    if args.train:
        for w in WINDOW_SIZES:
            path = f"ppo_gnn_model_w{w}.zip"
            if os.path.isfile(path):
                print(f"[skip] {path} exists.")
                continue
            print(f"\n>>> Training window size {w} ({args.timesteps} timesteps)...")
            subprocess.run([
                sys.executable, "train_ppo.py",
                "--use-slot-window", "--window-size", str(w),
                "--timesteps", str(args.timesteps),
            ], check=True, cwd=os.path.dirname(os.path.abspath(__file__)))

    # eval graph set, capped at MAX_NODES so obs padding matches the policy
    graphs = get_graph_list()
    if not graphs:
        print(f"No graphs found with <= {MAX_NODES} nodes (check DIMACS_DIR and config.MAX_NODES).")
        return
    print(f"Evaluating on {len(graphs)} graphs (<= {MAX_NODES} nodes).")

    # dsatur baseline, same across window sizes so compute once
    dsatur = {}
    for filename, G in graphs:
        n_colors, _ = dsatur_baseline(G)
        dsatur[filename] = n_colors

    print("Loading GNN encoder...")
    gnn = load_encoder()

    # eval each window; fallback to legacy ppo_gnn_model.zip for W=7 if w7 missing
    all_results = {}
    for w in WINDOW_SIZES:
        path = f"ppo_gnn_model_w{w}.zip"
        if w == 7 and not os.path.isfile(path) and os.path.isfile("ppo_gnn_model.zip"):
            path = "ppo_gnn_model.zip"
        r = run_eval_for_window(path, w, graphs, gnn)
        all_results[w] = r

    # print comparison table
    print("\n" + "=" * 80)
    print("COMPARISON: colors used (lower is better; all colorings valid by construction)")
    print("=" * 80)
    col_w = 10
    header = f"{'Graph':<22} {'W=5':>{col_w}} {'W=7':>{col_w}} {'W=9':>{col_w}} {'DSATUR':>{col_w}}"
    print(header)
    print("-" * (22 + 4 * col_w))

    for filename, G in graphs:
        row = [filename[:22].ljust(22)]
        for w in WINDOW_SIZES:
            r = all_results.get(w)
            if r is None:
                row.append("--")
            else:
                entry = next(((c, v) for n, c, v in r if n == filename), (None, None))
                if entry[0] is None:
                    row.append("err")
                else:
                    colors = entry[0]
                    row.append(str(colors) if colors >= 0 else "err")
        row.append(str(dsatur[filename]))
        line = row[0] + "".join(f"{str(p):>{col_w}}" for p in row[1:])
        print(line)

    print("-" * (22 + 4 * col_w))

    # summary: tie-or-win and strict win vs dsatur, plus mean color delta
    print("\n--- Vs DSATUR ---")
    for w in WINDOW_SIZES:
        r = all_results.get(w)
        if r is None:
            print(f"  W={w}: no model")
            continue
        tie_or_win = sum(1 for (name, ppo_c, _) in r if ppo_c >= 0 and ppo_c <= dsatur[name])
        strict_win = sum(1 for (name, ppo_c, _) in r if ppo_c >= 0 and ppo_c < dsatur[name])
        diffs = [ppo_c - dsatur[name] for (name, ppo_c, _) in r if ppo_c >= 0]
        mean_diff = sum(diffs) / len(diffs) if diffs else 0.0
        print(f"  W={w}: PPO <= DSATUR (tie or win): {tie_or_win}/{len(graphs)}  |  PPO < DSATUR (strict win): {strict_win}/{len(graphs)}  |  mean(PPO - DSATUR): {mean_diff:+.2f}")

    print("\n(Goal: usable results in the regime where exact solvers are infeasible; tie/beat DSATUR.)")


if __name__ == "__main__":
    main()

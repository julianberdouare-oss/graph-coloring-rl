"""
Evaluate PPO graph coloring policy on DIMACS instances.

What this does:
  - Runs the trained policy on every DIMACS file in DIMACS_DIR.
  - Skips graphs larger than the policys obs padding (silent failure if not).
  - Reports per-graph + summary stats vs DSATUR baseline.

Two goals to keep in mind:
  1. Always produce a valid coloring. Env enforces this (invalid -> first valid or new color).
  2. Ideally beat DSATUR. The architecture has a real shot at this because the
     encoder is grounded in cp-sat optimal labels at the small subgraph scale
     and the rl learns to compose those into a full coloring. DSATUR has no
     such grounding, so on graphs past the exact-solver regime this can pull ahead.

CLI report flags (optional):
  --markdown-out PATH   markdown report (summary + density bins + per-graph table)
  --excel-out PATH      .xlsx with PerGraph, Summary, ByDensityBin sheets (needs openpyxl)

Sliding window notes (mainly so I dont forget):
  - Policy always sees N slots, env maps them to a growing global palette.
  - Valid options ordered by reuse so the policy biases toward reusing colors.
  - Lets the same fixed-size policy scale past the original 7-color cap without
    action-space explosion. Full reasoning in DESIGN.md.
"""
import csv
import os
from datetime import datetime, timezone
import statistics
import torch
import networkx as nx
from stable_baselines3 import PPO

from config import MAX_NODES
from gnn_pretraining import graph_to_pyg, load_dimacs_graph, GNNColoringModel
from gnn_ppo_env import GraphColoringGNNEnv

DEVICE = "cpu"

MODEL_PATH = "ppo_gnn_model.zip"
GNN_PATH = "gnn_small.pt"
DIMACS_DIR = "dimacs_all/instances"

NUM_COLORS = 7          # slot window size when using window (obs_dim = 32+3+7+2)


# load encoder weights, dropping the classifier head
# classifier was trained for a specific num_colors that wont match here
def load_encoder():
    print("Loading pretrained GNN encoder...")

    gnn = GNNColoringModel(
        in_channels=3,
        hidden_channels=32,
        num_colors=NUM_COLORS
    )

    if os.path.isfile(GNN_PATH):
        state = torch.load(GNN_PATH, map_location=DEVICE)
        # filter out 'out.*' (classifier) so encoder layers load cleanly
        filtered = {k: v for k, v in state.items() if not k.startswith("out")}
        missing, unexpected = gnn.load_state_dict(filtered, strict=False)
        print("Missing keys when loading encoder:", missing)
        print("Unexpected keys:", unexpected)
    else:
        print(f"Warning: {GNN_PATH} not found. Using untrained GNN (run gnn_pretraining.py first for real results).")

    gnn.to(DEVICE)
    gnn.eval()
    for p in gnn.parameters():
        p.requires_grad = False

    return gnn


# evaluate ppo on a single graph
def evaluate_one_graph(model, gnn, G, filename, slot_window_size=7, verbose=True, max_nodes=None,
                       node_window_size=8, nodes_per_batch=1):
    if verbose:
        print("\n=== Evaluating:", filename, "===")
    max_nodes = max_nodes if max_nodes is not None else MAX_NODES
    # dummy colors just to satisfy graph_to_pyg; env replaces them with its own coloring
    dummy_colors = {v: 0 for v in G.nodes()}
    pyg_graph = graph_to_pyg(G, dummy_colors)

    # env calls gnn.encode on pyg_graph directly, so keep tensors on the same device
    pyg_graph.x = pyg_graph.x.to(DEVICE)
    pyg_graph.edge_index = pyg_graph.edge_index.to(DEVICE)

    # build env, batching params must match what the policy was trained with
    env = GraphColoringGNNEnv(
        pyg_graph=pyg_graph,
        gnn_model=gnn,
        num_colors=slot_window_size,
        max_nodes=max_nodes,
        use_slot_window=True,
        slot_window_size=slot_window_size,
        node_window_size=node_window_size,
        nodes_per_batch=nodes_per_batch,
    )

    obs, info = env.reset()
    done = False
    step_count = 0

    # roll out the episode deterministically
    while not done:
        # model.predict expects a single observation, sb3 adds the batch dim internally
        action, _ = model.predict(obs, deterministic=True)

        # normalize action to plain int (predict can return arrays or numpy scalars)
        if isinstance(action, (list, tuple)):
            action = action[0]
        try:
            action = int(action)
        except TypeError:
            action = int(action.item())

        obs, reward, done, truncated, info = env.step(action)
        step_count += 1

    # final coloring after episode terminates
    coloring = env.coloring  # np.array length num_nodes, entries in {-1, 0..num_colors-1}

    # count edges where both endpoints got the same color
    conflicts = sum(
        1 for u, v in env.edges
        if env.coloring[u] != -1 and env.coloring[u] == env.coloring[v]
    )

    # palette size (ignore -1 = uncolored, shouldnt happen after a full episode)
    used_colors = {c for c in coloring if c != -1}
    colors_used = len(used_colors)

    if verbose:
        print("Nodes:", env.num_nodes)
        print("Steps taken:", step_count)
        print("Colors used by PPO:", colors_used)
        print("Conflicts:", conflicts)
        print("Valid coloring:", conflicts == 0)
        print("Final PPO coloring (node: color_index):")
        for node_idx, c in enumerate(coloring):
            print(f"  {node_idx}: {c}")

    return {
        "nodes": env.num_nodes,
        "colors": colors_used,
        "conflicts": conflicts,
        "valid": conflicts == 0,
        "coloring": coloring,
        "steps": step_count,
    }


# dsatur baseline for comparison
def dsatur_baseline(G):
    coloring = nx.coloring.greedy_color(G, strategy="saturation_largest_first")
    colors_used = len(set(coloring.values()))
    return colors_used, coloring


def _graph_density(n, m):
    if n < 2:
        return 0.0
    return 2.0 * m / (n * (n - 1))


def _avg_degree(n, m):
    if n <= 0:
        return 0.0
    return 2.0 * m / n


def build_result_rows(files, dimacs_dir, model, gnn, max_nodes_policy, slot_window_size, verbose,
                      node_window_size, nodes_per_batch):
    """One row per DIMACS file: evaluated PPO or skipped with baseline DSATUR only."""
    rows = []
    for filename in files:
        path = os.path.join(dimacs_dir, filename)
        G = load_dimacs_graph(path)
        n = G.number_of_nodes()
        m = G.number_of_edges()
        rho = _graph_density(n, m)
        dbar = _avg_degree(n, m)
        ds_colors, _ = dsatur_baseline(G)

        # skip graphs larger than the policys obs padding, dsatur still reported
        if n > max_nodes_policy:
            if verbose:
                print(
                    f"Skipping {filename} (nodes={n} > policy max_nodes={max_nodes_policy})"
                )
            rows.append(
                {
                    "graph": filename,
                    "nodes": n,
                    "edges": m,
                    "density": rho,
                    "avg_degree": dbar,
                    "ppo_colors": None,
                    "dsatur_colors": ds_colors,
                    "delta_ppo_minus_dsatur": None,
                    "ppo_steps": None,
                    "conflicts": None,
                    "valid": None,
                    "status": "skipped (n > policy_max_nodes)",
                }
            )
            continue

        ppo_res = evaluate_one_graph(
            model,
            gnn,
            G,
            filename,
            slot_window_size=slot_window_size,
            verbose=verbose,
            max_nodes=max_nodes_policy,
            node_window_size=node_window_size,
            nodes_per_batch=nodes_per_batch,
        )
        if verbose:
            print("DSATUR colors used:", ds_colors)

        ppo_c = ppo_res["colors"]
        rows.append(
            {
                "graph": filename,
                "nodes": n,
                "edges": m,
                "density": rho,
                "avg_degree": dbar,
                "ppo_colors": ppo_c,
                "dsatur_colors": ds_colors,
                "delta_ppo_minus_dsatur": ppo_c - ds_colors,
                "ppo_steps": ppo_res["steps"],
                "conflicts": ppo_res["conflicts"],
                "valid": ppo_res["valid"],
                "status": "evaluated",
            }
        )
    return rows


def summarize_evaluated(rows):
    """Aggregate stats for rows with status == 'evaluated'."""
    ev = [x for x in rows if x["status"] == "evaluated"]
    if not ev:
        return {
            "n_evaluated": 0,
            "n_skipped": sum(1 for x in rows if x["status"] != "evaluated"),
            "wins": 0,
            "ties": 0,
            "losses": 0,
            "valid_count": 0,
            "conflict_count": 0,
            "mean_ppo_colors": None,
            "mean_dsatur_colors": None,
            "mean_delta": None,
            "median_delta": None,
            "stdev_delta": None,
            "mean_density": None,
            "mean_avg_degree": None,
            "mean_steps": None,
        }
    deltas = [x["delta_ppo_minus_dsatur"] for x in ev]
    ppo_cols = [x["ppo_colors"] for x in ev]
    ds_cols = [x["dsatur_colors"] for x in ev]
    return {
        "n_evaluated": len(ev),
        "n_skipped": sum(1 for x in rows if x["status"] != "evaluated"),
        "wins": sum(1 for x in ev if x["delta_ppo_minus_dsatur"] < 0),
        "ties": sum(1 for x in ev if x["delta_ppo_minus_dsatur"] == 0),
        "losses": sum(1 for x in ev if x["delta_ppo_minus_dsatur"] > 0),
        "valid_count": sum(1 for x in ev if x["valid"]),
        "conflict_count": sum(1 for x in ev if x["conflicts"] > 0),
        "mean_ppo_colors": statistics.fmean(ppo_cols),
        "mean_dsatur_colors": statistics.fmean(ds_cols),
        "mean_delta": statistics.fmean(deltas),
        "median_delta": statistics.median(deltas),
        "stdev_delta": statistics.pstdev(deltas) if len(deltas) > 1 else 0.0,
        "mean_density": statistics.fmean(x["density"] for x in ev),
        "mean_avg_degree": statistics.fmean(x["avg_degree"] for x in ev),
        "mean_steps": statistics.fmean(x["ppo_steps"] for x in ev),
    }


def summarize_by_density_bin(rows, bin_edges=None):
    """bin_edges: list of (lo, hi, label), hi exclusive except last interval closing at 1."""
    if bin_edges is None:
        bin_edges = [
            (0.0, 0.05, "[0, 0.05)"),
            (0.05, 0.15, "[0.05, 0.15)"),
            (0.15, 0.35, "[0.15, 0.35)"),
            (0.35, 0.55, "[0.35, 0.55)"),
            (0.55, 1.01, "[0.55, 1]"),
        ]
    ev = [x for x in rows if x["status"] == "evaluated"]
    out = []
    for lo, hi, label in bin_edges:
        if hi >= 1.0:
            bucket = [x for x in ev if lo <= x["density"] <= 1.0]
        else:
            bucket = [x for x in ev if lo <= x["density"] < hi]
        if not bucket:
            out.append(
                {
                    "bin": label,
                    "count": 0,
                    "mean_ppo": None,
                    "mean_dsatur": None,
                    "mean_delta": None,
                }
            )
            continue
        out.append(
            {
                "bin": label,
                "count": len(bucket),
                "mean_ppo": statistics.fmean(x["ppo_colors"] for x in bucket),
                "mean_dsatur": statistics.fmean(x["dsatur_colors"] for x in bucket),
                "mean_delta": statistics.fmean(x["delta_ppo_minus_dsatur"] for x in bucket),
            }
        )
    return out


def markdown_report_lines(rows, model_label, policy_max_nodes, slot_window_size, title="PPO evaluation report"):
    """Yield lines of a markdown report (header, summary, density bins, detail table)."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    yield f"# {title}"
    yield ""
    yield f"- **Generated:** {ts}"
    yield f"- **Model:** `{model_label}`"
    yield f"- **Policy obs pad (max_nodes):** {policy_max_nodes}"
    yield f"- **Slot window size:** {slot_window_size}"
    yield ""
    yield "## Summary (evaluated graphs)"
    s = summarize_evaluated(rows)
    if s["n_evaluated"] == 0:
        yield "*No graphs were evaluated (all skipped or empty set).*"
    else:
        yield f"- **Evaluated:** {s['n_evaluated']}  |  **Skipped (node cap):** {s['n_skipped']}"
        yield (
            f"- **PPO vs DSATUR (fewer colors is better for PPO):** "
            f"PPO wins: **{s['wins']}**, ties: **{s['ties']}**, PPO losses: **{s['losses']}**"
        )
        yield f"- **Valid colorings:** {s['valid_count']} / {s['n_evaluated']}  |  **With conflicts:** {s['conflict_count']}"
        yield (
            f"- **Mean colors:** PPO **{s['mean_ppo_colors']:.3f}**, DSATUR **{s['mean_dsatur_colors']:.3f}** "
            f"(mean delta PPO-DSATUR **{s['mean_delta']:+.3f}**, median **{s['median_delta']:+.1f}**, "
            f"stdev delta **{s['stdev_delta']:.3f}**)"
        )
        yield (
            f"- **Mean graph stats (evaluated):** density **{s['mean_density']:.4f}**, "
            f"avg degree **{s['mean_avg_degree']:.3f}**, mean PPO steps **{s['mean_steps']:.1f}**"
        )
    yield ""
    yield "## By edge-density bin"
    yield ""
    yield "| density bin | n | mean PPO colors | mean DSATUR colors | mean delta (PPO-DSAT) |"
    yield "| :--- | ---: | ---: | ---: | ---: |"
    for b in summarize_by_density_bin(rows):
        mp = "" if b["mean_ppo"] is None else f"{b['mean_ppo']:.3f}"
        md = "" if b["mean_dsatur"] is None else f"{b['mean_dsatur']:.3f}"
        mz = "" if b["mean_delta"] is None else f"{b['mean_delta']:+.3f}"
        yield f"| {b['bin']} | {b['count']} | {mp} | {md} | {mz} |"
    yield ""
    yield "## Per-graph results"
    yield ""
    headers = (
        "| graph | |V| | |E| | density | avg deg | PPO colors | DSATUR colors | delta | "
        "steps | conflicts | valid | status |"
    )
    sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
    yield headers
    yield sep
    for r in rows:
        g = r["graph"].replace("|", "\\|")
        ppo = "" if r["ppo_colors"] is None else str(r["ppo_colors"])
        delta = "" if r["delta_ppo_minus_dsatur"] is None else str(r["delta_ppo_minus_dsatur"])
        steps = "" if r["ppo_steps"] is None else str(r["ppo_steps"])
        conf = "" if r["conflicts"] is None else str(r["conflicts"])
        ok = "" if r["valid"] is None else ("yes" if r["valid"] else "no")
        rho = f"{r['density']:.4f}"
        dbar = f"{r['avg_degree']:.3f}"
        yield (
            f"| {g} | {r['nodes']} | {r['edges']} | {rho} | {dbar} | {ppo} | {r['dsatur_colors']} | "
            f"{delta} | {steps} | {conf} | {ok} | {r['status']} |"
        )
    if s["n_evaluated"]:
        yield ""
        yield (
            f"*Head-to-head:* {s['wins']} graphs with fewer colors than DSATUR, "
            f"{s['ties']} ties, {s['losses']} worse."
        )


def write_results_markdown_file(path, rows, model_label, policy_max_nodes, slot_window_size, title=None):
    title = title or "PPO graph coloring evaluation"
    lines = list(
        markdown_report_lines(rows, model_label, policy_max_nodes, slot_window_size, title=title)
    )
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def write_results_excel_file(path, rows, model_label, policy_max_nodes, slot_window_size):
    # openpyxl is an optional dependency, only needed if --excel-out is used
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
    except ImportError as e:
        raise ImportError(
            "Writing Excel requires openpyxl. Install with: pip install openpyxl"
        ) from e

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    wb = Workbook()

    # sheet: per-graph results
    ws = wb.active
    ws.title = "PerGraph"
    hdr = [
        "graph",
        "nodes",
        "edges",
        "density",
        "avg_degree",
        "policy_max_nodes",
        "slot_window",
        "model",
        "ppo_colors",
        "dsatur_colors",
        "delta_ppo_minus_dsatur",
        "ppo_steps",
        "conflicts",
        "valid",
        "status",
    ]
    ws.append(hdr)
    for c in range(1, len(hdr) + 1):
        ws.cell(row=1, column=c).font = Font(bold=True)
    for r in rows:
        ws.append(
            [
                r["graph"],
                r["nodes"],
                r["edges"],
                round(r["density"], 6),
                round(r["avg_degree"], 6),
                policy_max_nodes,
                slot_window_size,
                model_label,
                r["ppo_colors"] if r["ppo_colors"] is not None else "",
                r["dsatur_colors"],
                r["delta_ppo_minus_dsatur"] if r["delta_ppo_minus_dsatur"] is not None else "",
                r["ppo_steps"] if r["ppo_steps"] is not None else "",
                r["conflicts"] if r["conflicts"] is not None else "",
                r["valid"] if r["valid"] is not None else "",
                r["status"],
            ]
        )

    # sheet: summary stats
    ws2 = wb.create_sheet("Summary")
    s = summarize_evaluated(rows)
    meta = [
        ("model", model_label),
        ("policy_max_nodes", policy_max_nodes),
        ("slot_window_size", slot_window_size),
        ("generated_utc", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")),
        ("n_evaluated", s["n_evaluated"]),
        ("n_skipped", s["n_skipped"]),
        ("ppo_wins_fewer_colors", s["wins"]),
        ("ties", s["ties"]),
        ("ppo_losses", s["losses"]),
        ("valid_colorings", s["valid_count"]),
        ("graphs_with_conflicts", s["conflict_count"]),
    ]
    if s["n_evaluated"]:
        meta.extend(
            [
                ("mean_ppo_colors", round(s["mean_ppo_colors"], 6)),
                ("mean_dsatur_colors", round(s["mean_dsatur_colors"], 6)),
                ("mean_delta_ppo_minus_dsatur", round(s["mean_delta"], 6)),
                ("median_delta", s["median_delta"]),
                ("stdev_delta", round(s["stdev_delta"], 6)),
                ("mean_density", round(s["mean_density"], 6)),
                ("mean_avg_degree", round(s["mean_avg_degree"], 6)),
                ("mean_ppo_steps", round(s["mean_steps"], 6)),
            ]
        )
    ws2.append(["metric", "value"])
    ws2["A1"].font = Font(bold=True)
    ws2["B1"].font = Font(bold=True)
    for k, v in meta:
        ws2.append([k, v])

    # sheet: density bin breakdown
    ws3 = wb.create_sheet("ByDensityBin")
    ws3.append(["density_bin", "count", "mean_ppo_colors", "mean_dsatur_colors", "mean_delta"])
    for c in range(1, 6):
        ws3.cell(row=1, column=c).font = Font(bold=True)
    for b in summarize_by_density_bin(rows):
        ws3.append(
            [
                b["bin"],
                b["count"],
                b["mean_ppo"] if b["mean_ppo"] is not None else "",
                b["mean_dsatur"] if b["mean_dsatur"] is not None else "",
                b["mean_delta"] if b["mean_delta"] is not None else "",
            ]
        )

    wb.save(path)


def print_results_markdown(rows, model_label, policy_max_nodes, slot_window_size):
    """Print a wide markdown table for spreadsheets or papers."""
    print("\n### Detailed results")
    print(f"- **Model:** `{model_label}`")
    print(f"- **Policy obs pad (max_nodes):** {policy_max_nodes}")
    print(f"- **Slot window size:** {slot_window_size}")
    print()
    s = summarize_evaluated(rows)
    if s["n_evaluated"]:
        print(
            f"- **Summary:** {s['n_evaluated']} evaluated, "
            f"PPO wins / ties / losses (vs DSATUR): **{s['wins']}** / **{s['ties']}** / **{s['losses']}**; "
            f"mean delta **{s['mean_delta']:+.3f}** (median **{s['median_delta']:+.1f}**)."
        )
    headers = (
        "| graph | |V| | |E| | density | avg deg | PPO colors | DSATUR colors | delta | "
        "steps | conflicts | valid | status |"
    )
    sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
    print(headers)
    print(sep)
    for r in rows:
        g = r["graph"].replace("|", "\\|")
        ppo = "" if r["ppo_colors"] is None else str(r["ppo_colors"])
        delta = "" if r["delta_ppo_minus_dsatur"] is None else str(r["delta_ppo_minus_dsatur"])
        steps = "" if r["ppo_steps"] is None else str(r["ppo_steps"])
        conf = "" if r["conflicts"] is None else str(r["conflicts"])
        ok = "" if r["valid"] is None else ("yes" if r["valid"] else "no")
        rho = f"{r['density']:.4f}"
        dbar = f"{r['avg_degree']:.3f}"
        print(
            f"| {g} | {r['nodes']} | {r['edges']} | {rho} | {dbar} | {ppo} | {r['dsatur_colors']} | "
            f"{delta} | {steps} | {conf} | {ok} | {r['status']} |"
        )
    evaluated = [x for x in rows if x["status"] == "evaluated"]
    if evaluated:
        wins = sum(1 for x in evaluated if x["delta_ppo_minus_dsatur"] < 0)
        ties = sum(1 for x in evaluated if x["delta_ppo_minus_dsatur"] == 0)
        losses = sum(1 for x in evaluated if x["delta_ppo_minus_dsatur"] > 0)
        print()
        print(
            f"*Evaluated graphs:* {len(evaluated)} - PPO better (fewer colors): **{wins}**, "
            f"tie: **{ties}**, PPO worse: **{losses}**."
        )
    skipped_n = sum(1 for x in rows if x["status"] != "evaluated")
    print(f"*Skipped (policy node cap):* **{skipped_n}**.")


def write_results_csv(rows, path, policy_max_nodes):
    fieldnames = [
        "graph",
        "nodes",
        "edges",
        "density",
        "avg_degree",
        "policy_max_nodes",
        "ppo_colors",
        "dsatur_colors",
        "delta_ppo_minus_dsatur",
        "ppo_steps",
        "conflicts",
        "valid",
        "status",
    ]
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "graph": r["graph"],
                    "nodes": r["nodes"],
                    "edges": r["edges"],
                    "density": f"{r['density']:.6f}",
                    "avg_degree": f"{r['avg_degree']:.6f}",
                    "policy_max_nodes": policy_max_nodes,
                    "ppo_colors": "" if r["ppo_colors"] is None else r["ppo_colors"],
                    "dsatur_colors": r["dsatur_colors"],
                    "delta_ppo_minus_dsatur": (
                        "" if r["delta_ppo_minus_dsatur"] is None else r["delta_ppo_minus_dsatur"]
                    ),
                    "ppo_steps": "" if r["ppo_steps"] is None else r["ppo_steps"],
                    "conflicts": "" if r["conflicts"] is None else r["conflicts"],
                    "valid": "" if r["valid"] is None else r["valid"],
                    "status": r["status"],
                }
            )


# match env padding to the policy checkpoint
# obs is Box shape (max_nodes, obs_dim); mismatched padding silently breaks predict()
def _max_nodes_from_policy(model):
    space = model.observation_space
    if hasattr(space, "shape") and len(space.shape) >= 1:
        return int(space.shape[0])
    return MAX_NODES


def main(
    model_path=None,
    slot_window_size=7,
    verbose=True,
    node_window_size=8,
    nodes_per_batch=1,
    csv_path=None,
    markdown_out=None,
    excel_out=None,
    no_markdown=False,
):
    model_path = model_path or MODEL_PATH
    print("Loading PPO model from", model_path, "...")
    model = PPO.load(model_path, device=DEVICE)

    # pick env padding from the saved policy, not from config
    # avoids the silent failure where train/eval max_nodes disagree
    max_nodes_policy = _max_nodes_from_policy(model)
    if max_nodes_policy != MAX_NODES:
        print(
            f"Note: policy was trained with max_nodes={max_nodes_policy} "
            f"(config.MAX_NODES={MAX_NODES}); using {max_nodes_policy} for env obs shape."
        )

    gnn = load_encoder()

    files = sorted(
        f for f in os.listdir(DIMACS_DIR)
        if f.endswith(".col") or f.endswith(".txt")
    )

    # build result rows for every dimacs file (evaluated or skipped)
    rows = build_result_rows(
        files,
        DIMACS_DIR,
        model,
        gnn,
        max_nodes_policy,
        slot_window_size,
        verbose,
        node_window_size,
        nodes_per_batch,
    )

    if not no_markdown:
        print_results_markdown(rows, model_path, max_nodes_policy, slot_window_size)
    if csv_path:
        write_results_csv(rows, csv_path, max_nodes_policy)
        print(f"\nWrote CSV: {csv_path}")
    if markdown_out:
        write_results_markdown_file(
            markdown_out, rows, model_path, max_nodes_policy, slot_window_size
        )
        print(f"Wrote markdown report: {markdown_out}")
    if excel_out:
        try:
            write_results_excel_file(
                excel_out, rows, model_path, max_nodes_policy, slot_window_size
            )
            print(f"Wrote Excel workbook: {excel_out}")
        except ImportError as err:
            print(f"Excel export skipped: {err}")

    # compact recap for evaluated instances only
    print("\n=== SUMMARY (evaluated only) ===")
    for r in rows:
        if r["status"] != "evaluated":
            continue
        print(
            f"{r['graph']}: |V|={r['nodes']} |E|={r['edges']} "
            f"PPO={r['ppo_colors']} DSATUR={r['dsatur_colors']} "
            f"delta={r['delta_ppo_minus_dsatur']} steps={r['ppo_steps']} "
            f"conflicts={r['conflicts']} valid={r['valid']}"
        )
    return rows


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None, help="Path to PPO .zip (default: ppo_gnn_model.zip)")
    p.add_argument("--window-size", type=int, default=7, choices=[5, 6, 7, 8, 9], help="Slot window size for env.")
    p.add_argument("--node-window-size", type=int, default=8, help="Node window (match training).")
    p.add_argument("--nodes-per-batch", type=int, default=1, choices=[1, 2, 3], help="Nodes per batch (match training).")
    p.add_argument("--quiet", action="store_true", help="Less per-graph output.")
    p.add_argument("--csv", default=None, help="Write full per-graph table to this CSV path.")
    p.add_argument(
        "--markdown-out",
        default=None,
        metavar="PATH",
        help="Write full markdown report (summary + density bins + table) to PATH.",
    )
    p.add_argument(
        "--excel-out",
        default=None,
        metavar="PATH",
        help="Write .xlsx with PerGraph, Summary, ByDensityBin sheets (needs: pip install openpyxl).",
    )
    p.add_argument("--no-markdown", action="store_true", help="Skip markdown table (CSV only if --csv set).")
    a = p.parse_args()
    main(
        model_path=a.model,
        slot_window_size=a.window_size,
        verbose=not a.quiet,
        node_window_size=a.node_window_size,
        nodes_per_batch=a.nodes_per_batch,
        csv_path=a.csv,
        markdown_out=a.markdown_out,
        excel_out=a.excel_out,
        no_markdown=a.no_markdown,
    )

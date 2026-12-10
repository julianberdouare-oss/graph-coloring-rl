# Graph coloring with PPO and a frozen GNN encoder

Reinforcement learning approach to graph coloring on DIMACS benchmark instances. PPO policy sits on top of a frozen GNN encoder pretrained against CP-SAT optimal colorings.

## What it does

Colors graphs one node at a time, picking colors via a learned policy. Every assignment is valid by construction (env masks illegal actions and falls back to a new color if needed). Trained on small graphs where CP-SAT can produce optimal labels, evaluated against DSATUR on the full DIMACS set up to 128 nodes.

## Approach

The whole idea is basically DP iteration, but on a problem where the subproblems dont enumerate cleanly. DSATUR ordering walks the graph one node at a time so each step is a local decision, the slot window gives each step a bounded set of choices (kinda like a DP state with limited transitions), and the learned policy is the greedy / optimality pick at each step.

Part of why I think this can work is that in dense parts of a graph the subproblems MIGHT actually overlap, since the neighborhoods of adjacent nodes share a lot of structure. Thats the kind of shared state DP relies on. The GNN picks up that overlap at the local scale because it aggregates over a small k-hop neighborhood, so adjacent nodes in a dense region get embeddings that already reflect their shared structure. Thats the part the encoder handles. Stitching those local pieces together at the global scale is the RLs job, the GCN intentionally doesnt see far enough to do that itself.

The GCN is deliberately small (2 layers) for that reason. I only wanted the encoder to see the smallest subsections of structure where CP-SAT can actually give optimal labels, so the supervised pretraining stays grounded in known-optimal coloring patterns. The RL on top then has to do the actual composition, treating the full graph as a bunch of overlapping small optimal subgraphs.

The hope is that by stitching together a bunch of locally-optimal sub-colorings you can land on something better than the best known greedy, on graphs past the regime where exact solvers run. DSATUR is the best greedy heuristic for that regime so thats what im trying to beat. Might adapt to GRPO instead of PPO since coming across it, as it seems to outperform PPO on these more combinatorical problems from what ive read. 

## How it works

Three pieces stacked:

1. **GNN encoder** (`gnn_pretraining.py`) — 2-layer GCN trained supervised on optimal colorings from CP-SAT. Encoder stays frozen after pretraining, only the embeddings are used downstream.
2. **PPO environment** (`gnn_ppo_env.py`) — DSATUR-ordered node selection, frozen embeddings + structural features as obs, shifted action space (action 0 always invalid).
3. **Sliding slot window** - the core trick. Policy always sees a fixed-size visible color space (5, 7, or 9 slots). Env remaps those slots to the current best valid global colors each step, ordered by reuse frequency. Lets the policy stay conservative in a small action space while the global palette can grow up to 128 colors. Full reasoning in [DESIGN.md](DESIGN.md).

## Results

CSV outputs in repo (`eval_ppo_w5.csv` through `eval_ppo_w9.csv`, plus `eval_ppo_legacy.csv`). Window size 7 was the sweet spot in the ablation: it ties DSATUR on 6 of 7 graphs and uses one extra color on queen8_8. No run beats DSATUR on any graph yet, and the 128-node run (W=8) loses on all 21 graphs. Full table and caveats in [NOTES.md](NOTES.md) and [APPROACHES.md](APPROACHES.md).

Window size ablation results live in the CSVs. `compare_window_sizes.py` reproduces the head-to-head table.

## Files

```
config.py              shared MAX_NODES / PRETRAIN_MAX_NODES knobs
gnn_pretraining.py     gcn encoder + supervised training against cp-sat
gnn_ppo_env.py         gym env with sliding slot window and dsatur ordering
train_ppo.py           ppo training entry point (cli args for window size, timesteps)
evaluate_ppo.py        eval harness with csv/markdown/excel outputs
compare_window_sizes.py  head-to-head W=5/7/9 vs dsatur
DESIGN.md              architecture notes on the slot window
APPROACHES.md          decision log: every approach tried or considered, why, and what happened
NOTES.md               dec 2026 status review and grpo plan
dimacs_all/            dimacs benchmark instances
eval_ppo_w*.csv        evaluation results per window size
```

## Running

```
pip install torch torch-geometric stable-baselines3 gymnasium networkx ortools
```

```
# 1. pretrain the gnn encoder
python gnn_pretraining.py

# 2. train ppo (default: slot window W=7, 200k timesteps)
python train_ppo.py

# 3. evaluate
python evaluate_ppo.py
```

Trained weights are checked in, so evaluation runs without retraining: `gnn_small.pt` (pretrained encoder), `ppo_gnn_model.zip` (legacy fixed palette) and `ppo_gnn_model_w{5,7,8,9}.zip` (slot window runs). The training scripts dont set seeds yet, so retraining wont reproduce these exactly.

See [NOTES.md](NOTES.md) for a Dec 2026 status review and the GRPO plan, and [APPROACHES.md](APPROACHES.md) for the reasoning behind each design decision and what was tested.

## Notes

- `MAX_NODES = 128` in `config.py` drives obs padding for both train and eval. Train and eval have to agree on this.
- `PRETRAIN_MAX_NODES = 64` keeps cp-sat tractable for label generation. Encoder still generalizes to bigger graphs at eval, doesnt need to have seen them.
- Original version was capped at ~50 nodes with a fixed 7-color palette. Slot window fixed that. See DESIGN.md for the full reasoning on why 7 wasnt a hard limit once the meaning of "7" was allowed to shift per step.

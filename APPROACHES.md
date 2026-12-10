# Approaches and decision log

This is where I'm keeping the reasoning behind the project: every approach I tried or considered, what it was supposed to fix, why I went with it or didn't, whether it actually got tested, and how it turned out.

Related docs:

- [README.md](README.md): overview of the code and how to run it.
- [DESIGN.md](DESIGN.md): the sliding slot window in detail.
- [NOTES.md](NOTES.md): the December 2026 status review, why PPO seems to be stuck, and the plan to move to GRPO.

Numbers here are recomputed from the `eval_ppo_*.csv` files in the repo unless noted otherwise.

## Status labels

Each approach in the decision log has one of these:

| label | meaning |
|---|---|
| **Kept** | Tested, and part of the current pipeline. |
| **Tested, dropped** | Tried, then abandoned. |
| **Tested, no saved results** | Tried, but the outcome only exists as a note. No results file in the repo. |
| **Reasoned only** | Considered and ruled out on paper, never implemented. |
| **Planned** | Next on the list, not implemented yet. |
## The central idea

The whole approach is basically DP iteration, applied to a problem whose subproblems don't enumerate cleanly. DSATUR ordering walks the graph one node at a time, so each step is a local decision. The slot window gives each step a small, bounded set of choices, which plays the role of a DP state with a limited number of transitions. The learned policy then makes the pick at each step.

Part of why I think this can work is that in dense regions of a graph the subproblems may actually overlap, since adjacent nodes share most of their neighborhoods. That's the kind of shared state DP relies on. The GNN picks up that overlap at the local scale because it aggregates over a small k-hop neighborhood, so adjacent nodes in a dense region end up with embeddings that already reflect their shared structure.

The GCN is deliberately small (2 layers) for that reason. I only wanted the encoder to see the smallest pieces of structure where CP-SAT can still give optimal labels, so the supervised pretraining stays grounded in colorings that are known to be optimal. Stitching those local pieces together at the global scale is the RL's job; the encoder intentionally doesn't see far enough to do that on its own.

The hope is that by stitching together locally optimal sub-colorings, the policy can land on something better than the best known greedy heuristic, on graphs past the point where exact solvers are practical. DSATUR is the strongest greedy heuristic in that regime, so that's the baseline I'm trying to beat.

The weak point is the stitching itself. Coloring doesn't have optimal substructure in the strict DP sense: two overlapping subgraphs can each be colored optimally and still force extra colors where they meet. So the composition step is where the real difficulty is, and right now it's also the step the setup gives the least information to, with static embeddings and a flattened MLP policy. NOTES.md goes into this further.

## The pipeline today

1. **Encoder.** 2-layer GCN with 32 hidden units, trained supervised to predict each node's color in a CP-SAT optimal coloring. The training graphs are the DIMACS instances CP-SAT can solve within 30 seconds. After pretraining the encoder is frozen, and only its node embeddings are used downstream.
2. **Environment.** Nodes are colored one at a time in DSATUR order. The observation has one row per node, padded to a fixed size: the 32-dim embedding, 3 structural features (currently left at zero), a one-hot for which of the 7 slots the node is using, and 2 flags (next node to color, padding row).
3. **Actions.** The policy picks one of 7 slots. Each step, the env refills the slots with colors that are valid for the current node, ordered by reuse frequency, and pads any leftover slots with "new color".
4. **Policy and training.** SB3 PPO with the default `MlpPolicy`, 200k timesteps.
5. **Evaluation.** One deterministic rollout per graph, compared against DSATUR (networkx `saturation_largest_first`).

## Decision log

| # | approach | why | status | evidence |
|---|---|---|---|---|
| 1 | Supervised GCN pretraining on CP-SAT optima | Ground the representation in known-optimal colorings; RL alone has no structural prior | Kept | Comparison with an untrained GNN is a note in DESIGN.md, no CSV |
| 2 | Keep the GCN at 2 layers | Encoder should only see neighborhoods small enough to have exact labels; composition is the RL's job | Kept | Reasoned, no depth ablation |
| 3 | Wider GCN (64+ hidden) | Might help on bigger graphs | Reasoned only | DESIGN.md: "didnt try it" |
| 4 | Canonical relabeling of CP-SAT colors by DSATUR first appearance | Color IDs are arbitrary; without this, the supervised labels are inconsistent across graphs | Kept | Needed for the pretraining loss to make sense |
| 5 | Freeze the encoder during RL | Keep PPO learning only the coloring policy | Kept | Not ablated |
| 6 | DSATUR node ordering | Each step becomes a local decision on the most constrained node, which is the DP-like sequencing of subproblems | Kept | Not ablated against other orders |
| 7 | Fixed global palette of 7 colors ("legacy") | Simplest discrete action space | Tested, dropped | `eval_ppo_legacy.csv`: 0 wins, 2 ties, 4 losses, mean +3.17 |
| 8 | Sliding slot window | Keep a small fixed action space while the real palette grows; fixes the dead end where colors beyond 7 couldn't be reused | Kept | W=7 is the best run (below) |
| 9 | Window on at eval only, trained without it | Cheap test of whether the window helps by itself | Tested, no saved results | DESIGN.md: better on queen6/queen7, worse on easy graphs |
| 10 | Window size 5 / 7 / 9 | Trade-off between choice and simplicity | Kept W=7 | W=5: 0/0/7, mean +3.14. W=7: 0/6/1, mean +0.14. W=9: 0/3/4, mean +1.71 |
| 11 | Raise padding to 128 nodes (W=8 run) | Evaluate where CP-SAT is no longer practical | Tested, failed | `eval_ppo_w8.csv`: loses on all 21 graphs, mean +7.19 |
| 12 | Color 2–3 most-constrained nodes per step (node batching) | Coarser steps, fewer decisions per episode | Tested, dropped | Code comment: underperformed single-node. No CSV |
| 13 | Fixed large palette (20+ colors, masked) | Obvious fix for the 7-color cap | Reasoned only | Too large an action space; same reuse problem in a slower form |
| 14 | Hierarchical policy (reuse vs new, then which) | Separate the two decisions | Reasoned only | Two policies or a composite action space; too much work for the expected gain |
| 15 | Pointer network / attention over colors | Size-independent choice over the current palette | Reasoned only | Needs a custom SB3 policy class. Comes back as step 3 of the GRPO plan |
| 16 | "Smallest valid color index" actions | Action set shrinks or grows with the valid options | Reasoned only | Basically the window with extra steps |
| 17 | Per-color scores with argmax over valid colors | Policy scores colors, env picks the best | Reasoned only | Not standard discrete-action PPO |
| 18 | Switch PPO to GRPO | Critic-free group baseline suits one sparse end-of-episode reward | Planned | NOTES.md, GRPO plan |
| 19 | Slot-scoring policy shared across slots | Size-independent; makes stitching explicit | Planned | NOTES.md, GRPO plan step 3 |
| 20 | Train on generated graphs, DIMACS for eval only | RL needs no CP-SAT labels; fixes the tiny training set and the train/eval overlap | Planned | NOTES.md, GRPO plan step 4 |
## How the reasoning went

**Why a policy on top instead of just the GNN.** A GNN that predicts every color in one pass has to resolve all conflicts at once, and it can't handle a graph that needs more colors than it saw in training. Coloring node by node keeps every step valid, and it puts the policy in charge of the decision that actually matters: reuse an existing color now, or open a new one and hope it saves colors later.

**Why 7 colors stopped being a hard limit.** With a fixed palette of 7, the policy had no way to reuse an 8th color because it wasn't in the action space, which was a dead end. The fix was to keep 7 actions but let their meaning shift each step, so slot 1 is always the most-used valid color. The full argument and the alternatives are in DESIGN.md.

**Why 7 slots and not 5 or 9.** 7 did best of the three on the same 7 graphs. My guess is that with 5 slots the color worth reusing often isn't in the window, and with 9 the choice gets harder to learn in 200k steps. I haven't tested that, and it's 7 graphs with one training run per window size, so it's a weak comparison.

**What the results actually show.** No run beats DSATUR on any graph. The best run (7 slots) ties on 6 of 7. Always taking slot 1 behaves almost exactly like DSATUR and would give the same ties, so it's possible the policy just learned to imitate DSATUR. Beating it means learning when *not* to take slot 1, and the current reward gives that decision almost no signal. More on this in NOTES.md.

**Why GRPO next.** The only part of the reward that actually varies is the final color count, and it only comes once, at the end of the episode. PPO has to learn from that through a critic that predicts it across graphs of different sizes. GRPO samples a group of colorings of the same graph and scores each one against the group average, so the constant parts of the reward cancel out and there's no critic to train. From what I've read it also tends to do better than PPO on combinatorial problems like this, which is part of why I'm switching.

## Caveats

These limit how much the current numbers can be trusted:

- **Training and eval graphs overlap.** PPO trains on the small DIMACS graphs CP-SAT can solve and gets evaluated on DIMACS graphs in the same size range, so a lot of graphs show up in both. Nothing so far is on unseen graphs.
- **The W=8 run changed two things at once.** The window went from 7 to 8 and the padding from 70 to 128 nodes, so I can't pin the failure on either one. Padding is the more likely cause, since the MLP reads the whole padded table as one fixed-size input.
- **Everything was trained once and evaluated once.** One training run per setting, one deterministic rollout per graph, and no seeds set in the scripts. A one-color difference could easily be noise.
- **Some claims are notes, not data.** The untrained-GNN comparison (row 1), the window-at-eval-only test (row 9) and node batching (row 12) don't have results files in the repo.
- **Earlier docs overstated the results.** Until December 2026, README.md and DESIGN.md said PPO beats DSATUR on some graphs. The CSVs don't back that up, and both have been corrected.

## Open questions

Things I haven't figured out yet:

1. Is the policy learning anything beyond DSATUR, or is it just taking slot 1 every time? Comparing it against an always-slot-1 baseline would answer that directly.
2. Is the bottleneck the algorithm or the policy architecture? Running GRPO on the current env, unchanged, against PPO W=7 should separate the two.
3. Does a size-independent policy hold up past 128 nodes, where the W=8 run fell apart?
4. How far does the DP framing actually go? Coloring doesn't have true optimal substructure, so it's worth pinning down what exactly is being composed, and whether the extra colors forced at subgraph boundaries can be measured.
5. Which benchmark graphs are the right ones to make claims on? DSATUR is already optimal on most small DIMACS graphs, so the real gaps are on the queen graphs and the larger le450 family.

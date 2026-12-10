# Design notes: scaling to larger graphs and the shifting 7-slot window

Notes on what works for scaling past the original ~50-node cap, and why the slot window ended up being the answer.

`config.py` defines `MAX_NODES` (obs shape, used by both train and eval) and `PRETRAIN_MAX_NODES` (GNN supervised pretraining only). Settled on 128 / 64 so eval runs in the regime where CP-SAT is infeasible but pretraining stays solvable.

---

## 1. Outperforming DSATUR on larger graphs

Feasible, but only with a few changes stacked:

| Change | Why it mattered |
|--------|--------|
| Raised `MAX_NODES` | Original 49 was the hard cap. PPO + GNN handle variable graph size via padding anyway, so the cap was artificial. |
| Sliding 7-slot window | Lets the policy keep a small fixed action space while the global palette grows. This was the actual bottleneck, not graph size. |
| Train with the window on | Policy has to learn the slot semantics ("reuse among these 7"), not "pick from fixed 7 global colors." Trained without it, the policy doesnt know what to do with the slot mapping. |
| Pretrained GNN | Embeddings carrying structure helps a lot on larger graphs. Untrained GNN works but loses the structural prior. |

Didnt need more GNN depth. 2-hop is fine for local coloring decisions, the bottleneck wasnt receptive field. Wider hidden units (64+) might help on bigger graphs but didnt try it.

---

## 2. Why 7 isnt actually a problem

7 was a hard limit when it meant "7 global colors." The whole trick is letting the meaning of "7" shift per step.

Before: policy had 7 global color indices. Once the graph needed more than 7, env had to add "new color" but the policy never saw those new colors in its action space, so it couldnt reuse them. Dead end.

Idea: keep the policy interface fixed at 7 options, but let the env decide which 7 those are each step. Policy always sees a small stable visible space, the range of 7 shifts to dodge explosion.

How the sliding window works:

- Global palette: 0, 1, 2, ... up to `colors_used`, can grow up to `MAX_GLOBAL_COLORS = 128`.
- Each step, env picks the "current 7" for the active node:
  - Must be valid (not used by any neighbor).
  - Ordered by reuse frequency, most-used first, so reusing is the natural pick.
  - Padded with "new color" so theres always a fallback.
- Policy still has 8 actions (invalid + 7 slots). Only ever chooses among the 7.
- Env maps slot -> global color on apply, global -> slot when building the obs (7-dim one-hot = "which of the current 7 is this node using").

Net result: policy stays conservative in a 7-option space, the shift is what kills the explosion. No need to bloat the action space to 20+ actions.

Code touchpoints in `gnn_ppo_env.py`:

- `num_colors` forced to 7 (window size) when `use_slot_window=True`.
- `_update_slot_to_global()` rebuilds the 7-option list every step (valid, reuse-ordered, padded).
- `get_valid_actions()` returns all 7 slots valid (they were chosen to be valid).
- `step(action)` applies global color `slot_to_global[action - 1]`.
- `_get_state()` one-hot is over the 7 slots (global -> slot via current `slot_to_global`).

Eval observations:

- Window on at eval, trained without it: on hard graphs (queen6/7) got fewer colors than fixed 7 (11 and 14 vs 12 and 20). The window keeps offering reuse options. But on easier graphs the same policy did worse, because slot semantics werent learned.
- Training with window on: policy actually learns "slot 1 = most reused valid color, ..." and stays valid while matching DSATUR on most small instances (W=7 ties on 6 of 7). It doesnt beat DSATUR on any graph yet, see NOTES.md and APPROACHES.md. This is the version that ships.

---

## 3. Bottom line

- Larger graphs: doable. Bigger `MAX_NODES`, sliding window, train with it, keep pretrained GNN.
- 7 as visible space: fine design. Shift which 7 (valid + reuse-ordered) so the global palette grows without blowing up the policy. Window size is configurable (5, 7, 9 tested).

---

## 4. Alternatives considered

Other things that would solve the same problem, kept here as notes in case the window stops being enough:

| Alternative | Idea | Why I didnt go with it |
|-------------|------|------------------------|
| Fixed large palette | `num_colors = 20+` no window, env masks invalid. | Action/obs space too big, policy struggles to learn reuse, same explosion in slower form. |
| Hierarchical policy | High-level reuse-vs-new, low-level which color. | Either two policies or composite action space, much more work for marginal gain. |
| Pointer network / attention over colors | Policy attends over current palette, output is dist over valid colors. | Needs a custom policy class, not drop-in for SB3 PPO. |
| Action = "smallest valid color index" | Env exposes 1..K where K = valid options, K shifts per step. | Basically the window with extra steps. |
| Greedy fallback | Policy outputs per-color scores, env picks argmax over valid. | Not standard discrete-action PPO, would need a custom policy or score-consuming env. |

The sliding window won because: small fixed interface, env handles the shift, drops into standard PPO with no policy class changes. Alternatives are on the table if I hit limits where the fixed-N window isnt enough.

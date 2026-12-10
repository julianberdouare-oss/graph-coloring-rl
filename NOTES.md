# Status review and GRPO plan (Dec 10, 2026)

Where the project stands, written down so work can pick up from another machine. Every number here is recomputed from the `eval_ppo_*.csv` files in this repo.

## What's in the repo

The code is the same as the April 2026 version (desktop copy under `foundations of AI/research paper variations/RESEARCH_PAPER_70`). Only comments and docs differ.

Trained weights are now checked in:

| file | what it is | eval results |
|---|---|---|
| `gnn_small.pt` | pretrained 2-layer GCN encoder | n/a |
| `ppo_gnn_model.zip` | legacy fixed 7-color palette, 49-node padding | `eval_ppo_legacy.csv` |
| `ppo_gnn_model_w5.zip`, `_w7`, `_w9` | slot window 5 / 7 / 9, 70-node padding | `eval_ppo_w5.csv`, `_w7`, `_w9` |
| `ppo_gnn_model_w8.zip` | slot window 8, 128-node padding | `eval_ppo_w8.csv` |

Re-run an eval with, for example:

```
python evaluate_ppo.py --model ppo_gnn_model_w7.zip --window-size 7
```

## Results so far

Delta is PPO colors minus DSATUR colors, so positive means PPO used more colors.

| run | padding (max nodes) | graphs evaluated | PPO wins | ties | PPO losses | mean delta |
|---|---|---|---|---|---|---|
| legacy | 49 | 6 | 0 | 2 | 4 | +3.17 |
| W=5 | 70 | 7 | 0 | 0 | 7 | +3.14 |
| W=7 | 70 | 7 | 0 | 6 | 1 | +0.14 |
| W=8 | 128 | 21 | 0 | 0 | 21 | +7.19 |
| W=9 | 70 | 7 | 0 | 3 | 4 | +1.71 |

No run beats DSATUR on any graph. W=7 is the best: it ties on 6 of 7 graphs and is one color worse on queen8_8. The only run that goes up to 128 nodes (W=8) loses on all 21 graphs.

The README's results paragraph says more than this. These are the numbers to go by. The training scripts also don't set any seeds yet.

## Where DSATUR can actually be beaten

On most small DIMACS graphs DSATUR is already optimal, so a tie is the best any method can do there. Of the 21 graphs in the W=8 run, DSATUR already hits the known chromatic number on 14:

david (11), games120 (9), huck (11), jean (10), miles250 (8), miles500 (20), miles750 (31), miles1000 (42), miles1500 (73), myciel3 (4), myciel4 (5), myciel5 (6), myciel6 (7), queen5_5 (5).

The room to win is all on the queen graphs:

| graph | nodes | known chromatic number | DSATUR | room |
|---|---|---|---|---|
| queen6_6 | 36 | 7 | 9 | 2 |
| queen7_7 | 49 | 7 | 11 | 4 |
| queen8_8 | 64 | 9 | 11 | 2 |
| queen9_9 | 81 | 10 | 13 | 3 |
| queen8_12 | 96 | 12 | 14 | 2 |
| queen10_10 | 100 | 11 | 15 | 4 |
| queen11_11 | 121 | 11 | 15 | 4 |

Past 128 nodes the le450 family also has a gap, for example le450_5a (DSATUR 10, chromatic number 5) and le450_15a (17 vs 15). Any "beats DSATUR" claim has to come from graphs like these. The chromatic numbers above are the standard published values; worth checking them against the literature before quoting them.

## Why PPO is stuck, apart from PPO itself

1. **A tie means "always pick slot 1".** Nodes come in DSATUR order and slot 1 is the most-used valid color, so always taking slot 1 is basically a DSATUR variant. Beating DSATUR means learning when to skip slot 1, which is the decision with the weakest signal.
2. **The reward is almost constant.** With the window on, every action is valid, so the +1 per step and the +50 for no conflicts are the same in every episode. The only part that varies is -0.5 x colors used at the end: one sparse number per episode, spread over up to 128 steps through a critic that has to predict it across graphs of different sizes.
3. **The policy is tied to graph size.** SB3 `MlpPolicy` reads a flattened max_nodes x 44 matrix (32 embedding dims, 3 structural dims that are left at zero, 7 slot one-hot, 2 flags) in fixed node index order. That fits the W=8 run falling apart at 128 nodes.
4. **The GNN embeddings are static.** They are computed once from structure and never see the coloring in progress. The policy only sees coloring state through each node's slot one-hot, relative to the current node's window.
5. **The training set is tiny.** Only DIMACS graphs under the padding size that CP-SAT can solve.
6. **Each eval is a single deterministic rollout.**

## GRPO plan

What GRPO changes: for each graph, sample a group of G complete colorings with the current policy, score each one, and give every action in a rollout the advantage (score - group mean) / group std. There is no critic. The clipped policy update is the same as PPO. This suits a single end-of-episode reward, and constant reward terms cancel out on their own. GRPO comes from DeepSeekMath (Shao et al., 2024). The closest prior work in combinatorial optimization is POMO (Kwon et al., NeurIPS 2020), which uses a shared baseline over multiple rollouts for TSP and vehicle routing. Cite it as related work.

Steps, in order:

1. **Reward = -(colors used).** For ties on color count, a small secondary term such as the sum of squared color class sizes favors lopsided classes, which tend to free up a color later. Johnson et al. (1991) used this in their simulated annealing study of graph coloring.
2. **`train_grpo.py` on the current env, unchanged.** The first comparison should isolate the algorithm: GRPO vs PPO W=7 on the same 7 graphs with the same padding.
3. **A slot-scoring policy instead of the flattened MLP.** For each of the 7 slots, compute a score with one small shared network from the current node's embedding plus features of that color: class size, how many of the node's 2-hop neighbors use it, mean embedding of nodes already in that class, and a new-color flag. Softmax over the slots. This works at any graph size and makes the "stitching local pieces together" step from the README explicit.
4. **Generated training graphs.** Random G(n,p), random geometric, queen boards of different sizes, Mycielski graphs. RL only needs the color count as reward, so no CP-SAT labels are needed. Keep DIMACS for evaluation only.
5. **A fair eval protocol.**
   - Greedy (argmax) rollout vs DSATUR.
   - Best of K sampled rollouts vs DSATUR with K random tie-breaking restarts, so both sides get the same number of tries.
   - TabuCol or HEA results as a reference ceiling.
   - Report against known chromatic numbers and focus claims on graphs where DSATUR is above them.
   - Fixed seeds, mean over at least 3 training seeds.

## For the discussion with the prof

- **The DP framing is worth making precise.** Coloring doesn't have optimal substructure in the usual DP sense. Restricting an optimal coloring of G to a subgraph H gives a valid coloring of H that can use more than chi(H) colors, and gluing optimal colorings of overlapping subgraphs can force extra colors where they meet. So the composition step is where all the hardness sits, and it's the part the current setup gives the least information to (static embeddings, flattened MLP). Expect a mathematician to push on exactly that.
- **The link to genetic algorithms.** One of the strongest classical coloring heuristics is a genetic algorithm: the Hybrid Evolutionary Algorithm of Galinier and Hao (Journal of Combinatorial Optimization, 1999). It keeps a population of colorings, combines parents with Greedy Partition Crossover (the child inherits whole color classes alternately from each parent), then improves each child with TabuCol local search. GRPO's group of sampled colorings works like a population with selection but no crossover. A natural hybrid is to use the learned policy to build the starting population, or to recolor the leftover nodes after crossover. That second option is close to the "stitch together locally good pieces" idea.

## Housekeeping

- The README results paragraph should be brought in line with the table above.
- `dimacs_all/` contains a Journal of Combinatorial Optimization paper PDF. Check whether it's open access before keeping it in a public repo; if it isn't, swap it for a link.
- Older copies of this code are still on the desktop under `foundations of AI/research paper variations/` and were not uploaded. They are superseded by this repo.

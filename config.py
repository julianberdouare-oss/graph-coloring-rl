"""
Shared scaling knobs for the GNN+PPO graph coloring setup.

MAX_NODES drives obs shape (max_nodes, obs_dim). Train and eval have to agree
on this or the policy silently breaks. 128 lets eval run in the regime where
CP-SAT is infeasible.

PRETRAIN_MAX_NODES gates which graphs get optimal labels from CP-SAT for the
GNN supervised pretraining. Kept lower (64) so CP-SAT actually finishes.
Encoder still generalizes to bigger graphs at eval, doesnt need to have seen them.
"""
MAX_NODES = 128
PRETRAIN_MAX_NODES = 64

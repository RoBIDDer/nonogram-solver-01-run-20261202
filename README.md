# Nonogram solver

From-scratch nonogram solver in one file (Node 22, no dependencies):
exact per-line DP propagation, bounded full probing, then DFS on the
most-constrained line. Work is budgeted in line solves, never the
clock, so two runs are byte-identical. Practice set: 6/10 solved,
10/10 answered, ~9 s of the 60 s budget.

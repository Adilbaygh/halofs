"""Recompute the small numerical verification example and its table (Supplementary Table S3)."""
from _common import ROOT  # noqa: F401

from fractions import Fraction

import numpy as np

from halofs.optimization import (regret_upper_bound, separate_difference, solve_maximin,
                                 solve_midpoint, solve_minimax_regret)
from halofs.optimization.brute_force import brute_regrets

L = np.array([[0.4, 0.3, 0.7], [0.5, 0.1, 0.6], [0.6, 0.7, 0.1]])
U = np.array([[0.5, 0.5, 0.8], [1.0, 0.6, 1.0], [0.9, 0.9, 0.5]])
w = np.full(3, 1 / 3)
k = 2

res = solve_minimax_regret(L, U, w, k, keep_matrix=True)
names = ["{" + ", ".join(str(g + 1) for g in S) + "}" for S in res.sets]
frac = np.vectorize(lambda v: str(Fraction(v).limit_denominator(1000)))
print("D(S,T) matrix (Supplementary Table S3):")
for n, row in zip(names, frac(res.D)):
    print(f"  {n:8s}", "  ".join(f"{x:>6s}" for x in row))
print("\nDecision     Worst score     Midpoint   Max regret R(S)")
for n, a, b, r in zip(names, res.worst_scores, res.mid_scores, res.regrets):
    print(f"{n:8s}  {a:14.4f}  {b:11.4f}  {r:16.4f}")
print(f"\nMinimax regret: {names[res.best_index]}, R* = {res.best_regret:.4f}, Gamma = {res.certificate:.4f}")
one = lambda S: "{" + ", ".join(str(g + 1) for g in S) + "}"
print("Maximin rule:", one(solve_maximin(L, w, k)[0]), " Midpoint:", one(solve_midpoint(L, U, w, k)[0]))
print("Separate (conservative) bound, S13 vs S23:", round(separate_difference((0, 2), (1, 2), L, U, w), 4))
print("Check over the 2^9 = 512 vertices:", np.round(brute_regrets(L, U, w, k), 4))
print("Bound of eq. (12): 2*eps_bar =", round(regret_upper_bound(L, U, w), 4))

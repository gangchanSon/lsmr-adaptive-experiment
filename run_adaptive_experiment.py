import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded, solveh_banded
from scipy.optimize import brentq

from trace_adaptive_experiment import ATOL, CASES, EXPERIMENT, matrix_and_target


EPSILON_LIMIT = 0.05


class ProjectedProblem:
    """Two residuals in one Golub–Kahan subspace, using the bidiagonal QR."""

    def __init__(self, steps):
        self.diagonal = steps[:, 2]
        self.off_diagonal = steps[:-1, 3]
        self.q_rhs = steps[:, 4]
        self.r_lsqr = steps[-1, 5]
        self.tau = steps[-1, 0] * steps[-1, 1]
        self.y_last = self.q_rhs[-1] / self.diagonal[-1]
        self.g_lsqr = abs(self.tau * self.y_last)

        # H = R.T @ R. Only its main and adjacent diagonals are nonzero.
        h_diagonal = self.diagonal**2
        h_diagonal[1:] += self.off_diagonal**2
        h_off_diagonal = self.diagonal[:-1] * self.off_diagonal
        self.h = np.zeros((2, len(steps)))
        self.h[0] = h_diagonal
        self.h[1, :-1] = h_off_diagonal

        q = np.zeros(len(steps))
        q[-1] = 1
        self.upper = np.zeros_like(self.h)
        self.upper[0, 1:] = self.off_diagonal
        self.upper[1] = self.diagonal
        lower = np.zeros_like(self.h)
        lower[0] = self.diagonal
        lower[1, :-1] = self.off_diagonal
        self.h_inverse_last = self.solve_upper(solve_banded((1, 0), lower, q))

    def solve_upper(self, rhs):
        return solve_banded((0, 1), self.upper, rhs, check_finite=False)

    def evaluate(self, weight, coordinates=False):
        if weight == 0:
            solution = self.solve_upper(self.q_rhs) if coordinates else None
            return self.r_lsqr, self.g_lsqr, solution

        # Minimizing R^2 + lambda*G^2 differs from LSQR by a rank-one correction.
        # shift is 1/lambda when weight = lambda/(1+lambda).
        shift = (1 - weight) / weight
        shifted = self.h.copy()
        shifted[0] += shift
        direction = solveh_banded(shifted, self.h_inverse_last, lower=True, check_finite=False)
        coefficient = self.tau**2 * self.y_last / (1 + self.tau**2 * direction[-1])
        correction = coefficient * direction
        r_correction = self.diagonal * correction
        r_correction[:-1] += self.off_diagonal * correction[1:]
        g_correction = self.diagonal * r_correction
        g_correction[1:] += self.off_diagonal * r_correction[:-1]
        r = np.hypot(self.r_lsqr, np.linalg.norm(r_correction))
        g = np.hypot(np.linalg.norm(g_correction), self.tau * (self.y_last - correction[-1]))
        solution = self.solve_upper(self.q_rhs) - correction if coordinates else None
        return r, g, solution


def first_true(values):
    indices = np.flatnonzero(values)
    return int(indices[0]) if indices.size else None


def experiment(rows, initial_g, residual_goal, maximum_epsilon):
    qr_r = np.r_[1, rows[:, 5]]
    mr_r = np.r_[1, rows[:, 6]]
    mr_g = np.r_[initial_g, rows[:, 7]]
    norms_a = np.r_[rows[0, 8], rows[:, 8]]
    qr_g = np.r_[initial_g, np.abs(rows[:, 3] * rows[:, 4])]
    r, g = mr_r.copy(), mr_g.copy()
    weights = np.ones_like(r)
    required_epsilons = np.full_like(r, np.nan)
    fallback_count = 0
    for k in range(1, len(r)):
        if not qr_r[k] <= residual_goal < mr_r[k] or maximum_epsilon == 0:
            continue

        problem = ProjectedProblem(rows[:k])
        projected_r, projected_g, _ = problem.evaluate(1)
        if not np.allclose([projected_r, projected_g], [mr_r[k], mr_g[k]], rtol=2e-6, atol=1e-12):
            raise RuntimeError(f"Projected residuals disagree with the LSMR recurrence at k={k}")

        goal_weight = brentq(lambda w: problem.evaluate(w)[0] - residual_goal, 0, 1, xtol=1e-15)
        goal_g = problem.evaluate(goal_weight)[1]
        required_epsilons[k] = goal_g / mr_g[k] - 1
        cap = min((1 + maximum_epsilon) * mr_g[k], g[k - 1])
        if goal_g <= cap:
            weights[k] = goal_weight
        elif cap > max(mr_g[k], projected_g) * (1 + 1e-10):
            weights[k] = brentq(lambda w: problem.evaluate(w)[1] - cap, goal_weight, 1, xtol=1e-15)
        else:
            fallback_count += 1

        if weights[k] < 1:
            r[k], g[k], _ = problem.evaluate(weights[k])
        if g[k] > cap * (1 + 1e-8) + 1e-14:
            raise RuntimeError(f"The normal-residual cap was exceeded at iteration {k}")

    # The tolerances below allow floating-point error when a constraint is active.
    hits_r = [first_true(values <= residual_goal * (1 + 1e-10)) for values in (qr_r, mr_r, r)]
    s2_target = ATOL * norms_a
    passes_s2 = [normal <= s2_target * ordinary for ordinary, normal in ((qr_r, qr_g), (mr_r, mr_g), (r, g))]
    hits_s2 = list(map(first_true, passes_s2))
    hits_both = [first_true(passes & (values <= residual_goal * (1 + 1e-10)))
                 for passes, values in zip(passes_s2, (qr_r, mr_r, r), strict=True)]
    monotonic_violations = int(np.count_nonzero(g[1:] > g[:-1] * (1 + 1e-8) + 1e-14))
    epsilon = np.divide(g, mr_g, out=np.ones_like(g), where=mr_g > 0) - 1
    protected_s2 = hits_s2[2]
    use_baseline_at_s2 = hits_s2[1] is not None and (protected_s2 is None or hits_s2[1] < protected_s2)
    if use_baseline_at_s2:
        protected_s2 = hits_s2[1]

    return dict(r=r, g=g, weights=weights, required_epsilons=required_epsilons, epsilon=epsilon,
                r_hits=hits_r, s2_hits=hits_s2, both_hits=hits_both, monotonic_violations=monotonic_violations,
                s2_protected=protected_s2, s2_protection_used=use_baseline_at_s2,
                baseline_steps_no_headroom=fallback_count)


def validate_returned_vectors(name, rows, saved):
    """Replay only to verify the solution at reported target hits in original coordinates."""
    candidates = {}
    for goal, result in saved.items():
        k = result["r_hits"][2]
        if k is not None and k > 0:
            weight = result["weights"][k]
            problem = ProjectedProblem(rows[:k])
            _, _, coordinates = problem.evaluate(weight, coordinates=True)
            candidates[goal] = (k, coordinates)
    if not candidates:
        return

    matrix, target = matrix_and_target(name)
    transpose = matrix.T.tocsr()
    left = target / np.linalg.norm(target)
    right = transpose @ left
    alpha = np.linalg.norm(right)
    right *= 1 / alpha
    solutions = {goal: np.zeros_like(right) for goal in candidates}
    last = max(k for k, _ in candidates.values())

    for k in range(1, last + 1):
        for goal, (hit, coordinates) in candidates.items():
            if k <= hit:
                solutions[goal] += coordinates[k - 1] * right
        if k == last:
            break
        next_alpha, beta = rows[k - 1, :2]
        left *= -alpha
        left += matrix @ right
        left *= 1 / beta
        right *= -beta
        right += transpose @ left
        right *= 1 / next_alpha
        alpha = next_alpha

    for goal, (k, _) in candidates.items():
        residual = target - matrix @ solutions[goal]
        r, g = np.linalg.norm(residual), np.linalg.norm(transpose @ residual)
        np.testing.assert_allclose(r, saved[goal]["r"][k], rtol=1e-8, atol=0)
        np.testing.assert_allclose(g, saved[goal]["g"][k], rtol=2e-7, atol=0)
        if r > goal * (1 + 1e-8) or g > saved[goal]["g"][k - 1] * (1 + 2e-7):
            raise RuntimeError(f"Direct residual validation failed at k={k}, target={goal:g}")
        print(f"  replay k={k} goal={goal:g}: direct R={r:.12g} G={g:.12g}, "
              f"projected R={saved[goal]['r'][k]:.12g} G={saved[goal]['g'][k]:.12g}", flush=True)
        saved[goal]["direct_hit"] = (r, g)


def main(name, maximum_epsilon, targets):
    path = EXPERIMENT / "results" / f"{name}_trace.npz"
    with np.load(path) as source:
        rows, initial_g = source["trace"], float(source["initial_g"])
    saved = {}
    for goal in targets:
        result = experiment(rows, initial_g, goal, maximum_epsilon)
        saved[goal] = result
        print(f"{name} goal={goal:g}: R hits {result['r_hits']}; S2 hits {result['s2_hits']}; "
              f"both {result['both_hits']}; G violations {result['monotonic_violations']}; "
              f"max epsilon {max(result['epsilon']):.6%}; protected S2 {result['s2_protected']}; "
              f"fallback {result['s2_protection_used']}", flush=True)
    validate_returned_vectors(name, rows, saved)
    output = EXPERIMENT / "results" / f"{name}_adaptive_{maximum_epsilon:g}.npz"
    np.savez(output, goals=list(targets), rows=rows, initial_g=initial_g, **{
        f"{index}_{key}": value for index, result in enumerate(saved.values()) for key, value in result.items()
        if value is not None
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix", choices=CASES)
    parser.add_argument("--target", type=float, action="append", help="User-specified R target in the scaled problem")
    parser.add_argument("--max-epsilon", type=float, default=EPSILON_LIMIT)
    args = parser.parse_args()
    if not np.isfinite(args.max_epsilon) or args.max_epsilon < 0:
        parser.error("The epsilon cap must be finite and nonnegative")
    goals = args.target if args.target is not None else CASES[args.matrix][1]
    if len(goals) != len(set(goals)) or any(not 0 < goal < 1 for goal in goals):
        parser.error("Targets must be distinct and lie between 0 and 1")
    main(args.matrix, args.max_epsilon, goals)

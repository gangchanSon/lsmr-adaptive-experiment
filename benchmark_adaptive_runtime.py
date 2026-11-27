import argparse
import gc
import inspect
import json
from statistics import median
from time import perf_counter

import numpy as np
from scipy.optimize import brentq
from scipy.sparse.linalg import lsmr

from run_adaptive_experiment import EPSILON_LIMIT, ProjectedProblem
from trace_adaptive_experiment import CASES, EXPERIMENT, fast_operator, matrix_and_target


BASIS_CACHE_LIMIT = 64 * 2**20
TARGET_MARGIN = 1e-9
FINAL_INTERPOLATION_MARGIN = 1e-7


def build_adaptive_driver():
    source = inspect.getsource(lsmr)
    initialization = "    # Main iteration loop.\n"
    anchor = "        normar = abs(zetabar)\n        normx = norm(x)\n"
    if source.count(initialization) != 1 or source.count(anchor) != 1:
        raise RuntimeError("Could not find the two SciPy LSMR observer locations")
    source = source.replace(initialization, "    observer.initial(v, alpha, beta)\n" + initialization)
    source = source.replace(
        anchor,
        anchor + "        if observer.step(itn, alpha, beta, rho, thetanew, betahat, "
        "abs(betadd), normr, normar, v):\n            istop = 1\n            break\n",
    )
    return compile(source, "lsmr_with_adaptive_residual_target", "exec")


class TargetObserver:
    def __init__(self, dimension, maxiter, goal):
        self.goal = goal
        self.rows = np.empty((maxiter, 6))
        self.basis = (np.empty((maxiter + 1, dimension))
                      if (maxiter + 1) * dimension * 8 <= BASIS_CACHE_LIMIT else None)
        self.weight = 1.0
        self.last_problem = None
        self.epsilon_time = 0.0
        self.epsilon_steps = 0

    def initial(self, direction, alpha, beta):
        self.initial_direction = direction.copy()
        self.initial_alpha = alpha
        self.initial_beta = beta
        self.previous_g = alpha * beta
        if self.basis is not None:
            self.basis[0] = direction

    def step(self, k, alpha, beta, rho, theta, phi, qr_r, mr_r, mr_g, direction):
        self.rows[k - 1] = alpha, beta, rho, theta, phi, qr_r
        if self.basis is not None:
            self.basis[k] = direction

        if mr_r <= self.goal:
            return True
        if qr_r > self.goal:
            self.previous_g = mr_g
            return False

        started = perf_counter()
        self.epsilon_steps += 1
        cap = min((1 + EPSILON_LIMIT) * mr_g, self.previous_g)
        r, g = mr_r, mr_g
        if cap > mr_g * (1 + 1e-10):
            problem = ProjectedProblem(self.rows[:k])
            projected_mr_g = problem.evaluate(1)[1]
            if cap <= projected_mr_g:
                self.epsilon_time += perf_counter() - started
                self.previous_g = g
                return False
            # Try the allowed cap first. If even that misses the target,
            # there is no need to solve a second problem for an infeasible epsilon.
            weight = 0.0 if problem.g_lsqr <= cap else brentq(
                lambda w: problem.evaluate(w)[1] - cap, 0, 1, xtol=1e-15
            )
            r, g, _ = problem.evaluate(weight)
            if r <= self.goal:
                guarded_goal = self.goal * (1 - FINAL_INTERPOLATION_MARGIN)
                self.weight = weight
                if r < guarded_goal:
                    self.weight = brentq(
                        lambda w: problem.evaluate(w)[0] - guarded_goal, weight, 1, xtol=1e-15
                    )
                r, g, _ = problem.evaluate(self.weight)
                self.last_problem = problem
                self.final_cap = cap
            if g > cap * (1 + 2e-7) + 1e-14:
                raise RuntimeError(f"The normal residual exceeded its cap at k={k}")

        self.previous_g = g
        self.epsilon_time += perf_counter() - started
        return self.last_problem is not None

    def solution(self, operator, target, iteration, baseline_solution):
        if self.last_problem is None:
            return baseline_solution
        _, _, coordinates = self.last_problem.evaluate(self.weight, coordinates=True)
        if self.basis is not None:
            return coordinates @ self.basis[:iteration]

        # Regenerate the directions using saved coefficients, keeping O(m+n+k) space.
        left = target * (1 / self.initial_beta)
        right = self.initial_direction.copy()
        alpha = self.initial_alpha
        solution = coordinates[0] * right
        for k in range(iteration - 1):
            next_alpha, beta = self.rows[k, :2]
            left *= -alpha
            left += operator.matvec(right)
            left *= 1 / beta
            right *= -beta
            right += operator.rmatvec(left)
            right *= 1 / next_alpha
            solution += coordinates[k + 1] * right
            alpha = next_alpha
        return solution


def timed_solve(operator, target, goal, budget, driver):
    gc.collect()
    started = perf_counter()
    threshold = goal * (1 - TARGET_MARGIN)
    if driver is None:
        # b is normalized to 1. btol alone makes stock LSMR stop at the same R target.
        solve = lsmr(operator, target, atol=0, btol=threshold, conlim=0, maxiter=budget)
        solution, _, iteration = solve[:3]
        reconstruction = 0.0
        epsilon_time = 0.0
        epsilon_steps = 0
        strategy = "stock LSMR"
    else:
        observer = TargetObserver(operator.shape[1], budget, threshold)
        driver.__globals__["observer"] = observer
        solve = driver(operator, target, atol=0, btol=0, conlim=0, maxiter=budget)
        candidate, _, iteration = solve[:3]
        reconstruction_started = perf_counter()
        solution = observer.solution(operator, target, iteration, candidate)
        reconstruction = perf_counter() - reconstruction_started
        epsilon_time = observer.epsilon_time
        epsilon_steps = observer.epsilon_steps
        strategy = "cached basis" if observer.basis is not None else "basis replay"

    residual = target - operator.matvec(solution)
    r = np.linalg.norm(residual)
    g = np.linalg.norm(operator.rmatvec(residual))
    elapsed = perf_counter() - started
    if r > goal or not np.isfinite([r, g]).all():
        raise RuntimeError(f"The returned solution missed the target {goal:g} at k={iteration}: R={r:.12g}")
    if driver is not None and observer.last_problem is not None:
        if g > observer.final_cap * (1 + 2e-7) + 1e-14:
            raise RuntimeError(f"The returned solution exceeded the G cap at k={iteration}: G={g:.12g}")
    return dict(seconds=elapsed, reconstruct_seconds=reconstruction, epsilon_seconds=epsilon_time,
                epsilon_steps=epsilon_steps, iteration=iteration, r=float(r), g=float(g), strategy=strategy)


def med(records, key):
    return median(record[key] for record in records)


def main(repeats, cases, resume):
    namespace = dict(lsmr.__globals__)
    exec(build_adaptive_driver(), namespace)
    driver = namespace["lsmr"]
    destination = EXPERIMENT / "results" / "adaptive_runtime.json"
    measurements = json.loads(destination.read_text(encoding="utf-8")) if resume and destination.exists() else {}
    for name in cases:
        budget, goals = CASES[name]
        case_records = measurements.setdefault(name, {})
        remaining = [(index, goal) for index, goal in enumerate(goals) if str(goal) not in case_records]
        if not remaining:
            continue
        matrix, target = matrix_and_target(name)
        operator = fast_operator(matrix)
        lsmr(operator, target, atol=0, btol=0, conlim=0, maxiter=5)
        with np.load(EXPERIMENT / "results" / f"{name}_adaptive_0.05.npz") as reference:
            hits = [reference[f"{index}_r_hits"] for index in range(len(goals))]

        for index, goal in remaining:
            records = {"lsmr": [], "adaptive": []}
            print(f"{name} Rstar={goal:g}", flush=True)
            for repeat in range(repeats):
                order = ("lsmr", "adaptive") if repeat % 2 == 0 else ("adaptive", "lsmr")
                for kind in order:
                    outcome = timed_solve(operator, target, goal, budget, driver if kind == "adaptive" else None)
                    expected = int(hits[index][2 if kind == "adaptive" else 1])
                    if kind == "lsmr" and outcome["iteration"] != expected:
                        raise RuntimeError(f"{kind} hit {outcome['iteration']}, expected {expected}")
                    outcome["offline_iteration"] = expected
                    if kind == "adaptive":
                        outcome["final_interpolation_margin"] = FINAL_INTERPOLATION_MARGIN
                    records[kind].append(outcome)
                    print(f"  {repeat + 1} {kind}: k={outcome['iteration']}, "
                          f"total={outcome['seconds']:.6f}s, epsilon={outcome['epsilon_seconds']:.6f}s, "
                          f"reconstruct={outcome['reconstruct_seconds']:.6f}s, "
                          f"R={outcome['r']:.12g}", flush=True)
            case_records[str(goal)] = records
            destination.write_text(json.dumps(measurements, indent=2), encoding="utf-8")
            baseline_seconds = med(records["lsmr"], "seconds")
            adaptive_seconds = med(records["adaptive"], "seconds")
            print(f"  median adaptive / LSMR = {adaptive_seconds / baseline_seconds:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--matrix", choices=CASES, action="append")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("The number of repeats must be positive")
    main(args.repeats, args.matrix or CASES, args.resume)

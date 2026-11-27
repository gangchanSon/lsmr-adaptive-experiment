import argparse
import gc
import inspect
import json
from math import ceil, hypot
from statistics import median

import numpy as np
from scipy import sparse
from scipy.io import loadmat
from scipy.sparse.linalg import lsmr

from benchmark_short_recurrence import (
    EPSILON_LIMIT, TARGET_MARGIN, ResidualGradient, build_driver, load_updates, solve,
)
from holdout_cases import (
    DROP_FRACTIONS, MIN_TIME_GAIN, PUBLIC_CASES, REFERENCE_BUDGET, REPEATS,
    SYNTHETIC_CASES, TRACE_BUDGET,
)
from trace_adaptive_experiment import ATOL, EXPERIMENT, fast_operator


TRACE_ANCHOR = "        normar = abs(zetabar)\n        normx = norm(x)\n"


def real_vector(value, dimension):
    if value is None:
        return None
    if sparse.issparse(value):
        value = value.toarray()
    vector = np.asarray(value)
    if vector.ndim == 2 and vector.shape[0] == dimension:
        vector = vector[:, 0]
    if vector.shape != (dimension,) or vector.dtype.kind not in "fiu":
        return None
    if not np.isfinite(vector).all() or not np.any(vector):
        return None
    return vector.astype(np.float64, copy=True)


def load_public(group, name, seed):
    path = EXPERIMENT / "data" / group / f"{name}.mat"
    problem = loadmat(path, simplify_cells=True)["Problem"]
    matrix = problem["A"].tocsr().astype(np.float64)
    matrix.eliminate_zeros()
    if group == "LPnetlib":
        matrix = matrix.T.tocsr()
        c = problem.get("aux", {}).get("c", problem.get("c"))
        rhs = real_vector(c, matrix.shape[0])
        if rhs is None:
            raise RuntimeError("LPnetlib objective vector is missing")
        source = "supplied LP objective"
    else:
        rhs = real_vector(problem.get("b"), matrix.shape[0])
        source = "supplied right-hand side"
    column_norms = np.sqrt(np.asarray(matrix.power(2).sum(axis=0)).ravel())
    scale = np.divide(1.0, column_norms, out=np.ones_like(column_norms), where=column_norms > 0)
    matrix = matrix.multiply(scale).tocsr()
    floor = None
    if rhs is None:
        rhs = matrix @ np.random.default_rng(seed).standard_normal(matrix.shape[1])
        floor = 0.0
        source = "manufactured consistent right-hand side"
    return matrix, rhs, floor, source


def tridiagonal(size, main, side):
    return sparse.diags([side, main, side], [-1, 0, 1], shape=(size, size), format="csr")


def load_synthetic(name, seed):
    rng = np.random.default_rng(seed)
    n = 4096
    if name.startswith("diagonal_"):
        power = int(name.rsplit("_", 1)[1])
        if "cluster" in name:
            centers = np.repeat(np.linspace(0, power, 4), n // 4)
            spectrum = 10.0 ** (-centers - rng.uniform(0.0, 0.075, n))
        else:
            spectrum = np.geomspace(1, 10.0 ** -power, n)
        signal = rng.standard_normal(n) * spectrum**(0.25 if power == 2 else 0.05)
        noise = rng.standard_normal(n // 4)
        noise *= 0.45 * np.linalg.norm(signal) / np.linalg.norm(noise)
        matrix = sparse.vstack((sparse.diags(spectrum), sparse.csr_matrix((n // 4, n))), format="csr")
        rhs = np.r_[signal, noise]
        floor = np.linalg.norm(noise)
    elif name.startswith("poisson_"):
        size, weight = (96, 1.0) if name.endswith("isotropic") and "anisotropic" not in name else (128, 0.025)
        identity = sparse.eye(size, format="csr")
        one = tridiagonal(size, 2.0, -1.0)
        matrix = (sparse.kron(identity, one) + weight * sparse.kron(one, identity)).tocsr()
        grid = np.sin(np.pi * np.arange(1, size + 1) / (size + 1))
        signal = np.outer(grid, grid).ravel() + 0.015 * rng.standard_normal(size**2)
        rhs = matrix @ signal
        floor = 0.0
    else:
        low_noise = name.endswith("low_noise")
        diagonal = np.geomspace(1, 1e-2 if low_noise else 1e-3, n)
        base = sparse.diags([np.full(n - 1, 0.2), np.ones(n), np.full(n - 4, -0.25)],
                            [-1, 0, 4], format="csr").multiply(diagonal).tocsr()
        matrix = sparse.vstack((base, base), format="csr")
        signal = base @ rng.standard_normal(n)
        noise = rng.standard_normal(n)
        noise *= (0.07 if low_noise else 0.5) * np.linalg.norm(signal) / np.linalg.norm(noise)
        rhs = np.r_[signal + noise, signal - noise]
        floor = np.sqrt(2) * np.linalg.norm(noise)
    return matrix, rhs, floor / np.linalg.norm(rhs), "synthetic with known residual floor"


def residual_floor(operator, rhs, known_floor, norm_a):
    if known_floor is not None:
        return dict(value=float(known_floor), source="by construction", iterations=0, s2_ratio=None)
    solution, status, iterations, *_ = lsmr(
        operator, rhs, atol=1e-12, btol=1e-13, conlim=0, maxiter=REFERENCE_BUDGET
    )
    residual = rhs - operator.matvec(solution)
    norm_r = np.linalg.norm(residual)
    norm_g = np.linalg.norm(operator.rmatvec(residual))
    return dict(value=float(norm_r), source="high accuracy reference solve", iterations=int(iterations),
                status=int(status), s2_ratio=float(norm_g / (norm_a * norm_r)) if norm_r else None)


def trace_driver():
    source = inspect.getsource(lsmr)
    if source.count(TRACE_ANCHOR) != 1:
        raise RuntimeError("Could not find the SciPy LSMR trace hook")
    hook = ("        record(itn, rho, thetanew, betahat, thetabar, rhobar, "
            "abs(betadd), normr, normar, normA)\n")
    namespace = dict(lsmr.__globals__)
    exec(compile(source.replace(TRACE_ANCHOR, TRACE_ANCHOR + hook), "holdout_lsmr_trace", "exec"), namespace)
    return namespace["lsmr"]


def collect_trace(tracer, operator, rhs):
    rows = np.empty((TRACE_BUDGET, 9))

    def record(k, *values):
        rows[k - 1] = values

    tracer.__globals__["record"] = record
    result = tracer(operator, rhs, atol=0, btol=0, conlim=0, maxiter=TRACE_BUDGET)
    return rows[:result[2]], np.linalg.norm(operator.rmatvec(rhs))


def inspect_target(rows, initial_g, goal):
    target = goal * (1 - TARGET_MARGIN)
    gradient = ResidualGradient()
    previous_g = initial_g
    active = False
    stock_hit = adaptive_hit = stock_s2 = adaptive_s2 = stock_joint = adaptive_joint = None
    g_increases = 0
    max_epsilon = 0.0
    for k, row in enumerate(rows, 1):
        rho, theta, z, upper, diagonal, qr_r, r, g, norm_a = map(float, row)
        active |= qr_r <= target
        gradient.advance(upper, diagonal, track=active)
        baseline_reached = r <= target
        candidate_reached = baseline_reached
        candidate_r, candidate_g = r, g
        if qr_r <= target < r:
            cap = min((1 + EPSILON_LIMIT) * g, previous_g)
            eta = theta * theta * z / diagonal
            step, norm, candidate_reached = gradient.step_for_target(r, g, cap, target, eta)
            decrease = step * (2 * abs(eta) * norm - step * gradient.image_norm_squared / norm**2)
            candidate_r = target if candidate_reached else np.sqrt(max(qr_r**2, r**2 - decrease))
            candidate_g = hypot(g, step)
            if g:
                max_epsilon = max(max_epsilon, candidate_g / g - 1)
        if stock_hit is None and baseline_reached:
            stock_hit = k
        if adaptive_hit is None and candidate_reached:
            adaptive_hit = k
        if g <= ATOL * norm_a * r:
            if stock_s2 is None:
                stock_s2 = k
            if stock_joint is None and baseline_reached:
                stock_joint = k
        if candidate_g <= ATOL * norm_a * candidate_r:
            if adaptive_s2 is None:
                adaptive_s2 = k
            if adaptive_joint is None and candidate_reached:
                adaptive_joint = k
        g_increases += candidate_g > previous_g * (1 + 2e-7) + 1e-14
        previous_g = candidate_g
    return dict(baseline_hit=stock_hit, adaptive_hit=adaptive_hit, baseline_s2=stock_s2,
                adaptive_s2=adaptive_s2, baseline_joint=stock_joint, adaptive_joint=adaptive_joint,
                g_increases=int(g_increases), max_epsilon=float(max_epsilon))


def time_pairs(operator, rhs, goal, driver, updates, profile):
    def run(adaptive):
        return solve(operator, rhs, goal, TRACE_BUDGET, updates, driver,
                     adaptive=adaptive, collect_before=False)

    warm = [run(False), run(True)]
    batch = min(16, max(1, ceil(0.018 / max(trial["seconds"] for trial in warm))))
    pairs = []
    repeats = {False: [], True: []}
    for repetition in range(REPEATS):
        gc.collect()
        order = (False, True) if repetition % 2 == 0 else (True, False)
        for adaptive in order:
            batch_times = [run(adaptive) for _ in range(batch)]
            if any(item["iteration"] != warm[adaptive]["iteration"] for item in batch_times):
                raise RuntimeError("The timed iteration number changed between repeats")
            repeats[adaptive].append(sum(trial["seconds"] for trial in batch_times) / batch)
        pairs.append(repeats[True][-1] / repeats[False][-1])

    ratio = median(pairs)
    wins = sum(pair < 1 for pair in pairs)
    speed_class = "time win" if wins == REPEATS and ratio <= 1 - MIN_TIME_GAIN else (
        "time loss" if wins == 0 and ratio >= 1 + MIN_TIME_GAIN else "mixed or small"
    )
    return dict(batch_size=batch, samples_baseline=repeats[False], samples_adaptive=repeats[True],
                paired_ratios=pairs, median_ratio=ratio, wins=wins, speed_class=speed_class,
                median_baseline_seconds=median(repeats[False]), median_adaptive_seconds=median(repeats[True]),
                timed_baseline=warm[0], timed_adaptive=warm[1],
                trace_matches=(warm[0]["iteration"] == profile["baseline_hit"]
                               and warm[1]["iteration"] == profile["adaptive_hit"]))


def test_goal(operator, rhs, goal, rows, initial_g, driver, updates):
    profile = inspect_target(rows, initial_g, goal)
    result = {"goal": goal, "profile": profile}
    if profile["baseline_hit"] is not None and profile["adaptive_hit"] is not None:
        try:
            result["timing"] = time_pairs(operator, rhs, goal, driver, updates, profile)
        except RuntimeError as error:
            result["target_verification_error"] = str(error)
    if profile["baseline_joint"] is not None or profile["adaptive_joint"] is not None:
        joint = {}
        for adaptive, key in ((False, "baseline"), (True, "adaptive")):
            if profile[f"{key}_joint"] is None:
                continue
            try:
                joint[key] = solve(operator, rhs, goal, TRACE_BUDGET, updates, driver,
                                   adaptive=adaptive, require_s2=True)
            except RuntimeError as error:
                joint[key] = {"error": str(error)}
        result["joint_verification"] = joint
    return result


def run_case(category, group, name, seed, tracer, driver, updates):
    matrix, rhs, known_floor, rhs_source = (load_public(group, name, seed) if group
                                           else load_synthetic(name, seed))
    rhs = rhs / np.linalg.norm(rhs)
    operator = fast_operator(matrix)
    floor = residual_floor(operator, rhs, known_floor, np.linalg.norm(matrix.data))
    rows, initial_g = collect_trace(tracer, operator, rhs)
    record = dict(category=category, group=group, name=name, seed=seed, shape=matrix.shape,
                  nnz=matrix.nnz, rhs_source=rhs_source, reference=floor, trace_iterations=len(rows), goals=[])
    if 1 - floor["value"] <= 1e-7:
        record["warning"] = "No numerically meaningful residual span for these targets"
        return record

    for fraction in DROP_FRACTIONS:
        goal = 1 - fraction * (1 - floor["value"])
        result = test_goal(operator, rhs, goal, rows, initial_g, driver, updates)
        result["fraction"] = fraction
        record["goals"].append(result)
        profile = result["profile"]
        timing = result.get("timing", {})
        flag = timing.get("speed_class", result.get("target_verification_error", "unreached"))
        print(f"  {fraction:.0%} target={goal:.9g}: k {profile['baseline_hit']} -> {profile['adaptive_hit']}; "
              f"ratio={timing.get('median_ratio', float('nan')):.4f}; {flag}; "
              f"joint S2 {profile['baseline_joint']} -> {profile['adaptive_joint']}", flush=True)
    return record


def main(resume):
    driver, tracer, updates = build_driver(), trace_driver(), load_updates()
    destination = EXPERIMENT / "results" / "holdout_runtime.json"
    records = json.loads(destination.read_text(encoding="utf-8")) if resume and destination.exists() else {}
    inputs = [(category, group, name, 1000 + index) for index, (category, group, name) in enumerate(PUBLIC_CASES)]
    inputs.extend((category, None, name, seed) for category, name, seed in SYNTHETIC_CASES)
    for category, group, name, seed in inputs:
        if name in records:
            continue
        print(f"{name} ({category})", flush=True)
        try:
            records[name] = run_case(category, group, name, seed, tracer, driver, updates)
        except (OSError, ValueError, RuntimeError) as error:
            records[name] = dict(category=category, group=group, name=name, seed=seed, error=str(error))
            print(f"  case error: {error}", flush=True)
        destination.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    main(parser.parse_args().resume)

import json
from collections import Counter
from math import hypot, sqrt
from statistics import median

import numpy as np

from benchmark_holdout import collect_trace, load_public, load_synthetic, trace_driver
from benchmark_short_recurrence import (
    EPSILON_LIMIT, TARGET_MARGIN, ResidualGradient, build_driver, load_updates, solve,
)
from holdout_cases import TRACE_BUDGET
from reproduce_figure_7_1 import OUTPUTS
from trace_adaptive_experiment import EXPERIMENT, fast_operator


def explain_target(rows, initial_g, goal):
    target = goal * (1 - TARGET_MARGIN)
    gradient = ResidualGradient()
    previous_g = initial_g
    lsqr_hit = lsmr_hit = adaptive_hit = None
    maximum_budget_gain = maximum_direction_gain = 0.0
    active_iterations = 0
    bottlenecks = Counter()
    for k, row in enumerate(rows, 1):
        rho, theta, z, upper, diagonal, qr_r, r, g, _ = map(float, row)
        if lsqr_hit is None and qr_r <= target:
            lsqr_hit = k
        if r <= target:
            lsmr_hit = k
            if adaptive_hit is None:
                adaptive_hit = k
            break

        gradient.advance(upper, diagonal, track=lsqr_hit is not None)
        if lsqr_hit is None:
            previous_g = g
            continue
        if adaptive_hit is not None:
            continue

        required_decrease = (r - target) * (r + target)
        eta = theta * theta * z / diagonal
        slope = abs(eta) * sqrt(gradient.gradient_norm_squared)
        curvature = gradient.image_norm_squared / gradient.gradient_norm_squared
        cap = min((1 + EPSILON_LIMIT) * g, previous_g)
        normal_budget = sqrt(max(0.0, (cap - g) * (cap + g)))
        extent = min(normal_budget, slope / curvature)
        permitted_decrease = extent * (2 * slope - curvature * extent)
        unrestricted_decrease = slope**2 / curvature
        maximum_budget_gain = max(maximum_budget_gain, permitted_decrease / required_decrease)
        maximum_direction_gain = max(maximum_direction_gain, unrestricted_decrease / required_decrease)
        active_iterations += 1
        if permitted_decrease >= required_decrease:
            adaptive_hit = k
        else:
            if unrestricted_decrease < required_decrease:
                bottlenecks["direction alone"] += 1
            elif cap < (1 + EPSILON_LIMIT) * g:
                bottlenecks["previous G cap"] += 1
            else:
                bottlenecks["relative G cap"] += 1
        previous_g = hypot(g, extent)

    return dict(lsqr_hit=lsqr_hit, lsmr_hit=lsmr_hit, adaptive_hit=adaptive_hit,
                active_until_hit=active_iterations, insufficient_iterations=dict(bottlenecks),
                maximum_progress_to_target_with_cap=maximum_budget_gain,
                maximum_progress_to_target_along_direction=maximum_direction_gain)


def control_rhs(tracer):
    matrix, rhs, floor, _ = load_synthetic("diagonal_cluster_2", 503)
    n = matrix.shape[1]
    # Preserve ||b|| and the orthogonal residual floor while permuting only
    # the magnitudes of the components along the diagonal matrix's singular vectors.
    magnitudes = np.sort(np.abs(rhs[:n]))
    spectrum = matrix[:n].diagonal()
    order = np.argsort(spectrum)
    goal = 1 - 0.99 * (1 - floor)
    trials = {}
    operator = fast_operator(matrix)
    driver, updates = build_driver(), load_updates()
    for name, assignment in (("original", None), ("more weight on large singular values", magnitudes),
                             ("more weight on small singular values", magnitudes[::-1])):
        target = rhs.copy()
        if assignment is not None:
            target[order] = np.sign(rhs[order]) * assignment
        np.testing.assert_allclose(np.linalg.norm(target), np.linalg.norm(rhs), rtol=1e-14)
        target /= np.linalg.norm(target)
        rows, first_g = collect_trace(tracer, operator, target)
        result = explain_target(rows, first_g, goal)
        for adaptive, label in ((False, "lsmr"), (True, "adaptive")):
            returned = solve(operator, target, goal, TRACE_BUDGET, updates, driver, adaptive=adaptive)
            assert returned["iteration"] == result[f"{label}_hit"]
            result[f"{label}_direct_r"] = returned["r"]
        trials[name] = result
    return dict(matrix="diagonal_cluster_2", condition_number=float(max(spectrum) / min(spectrum)),
                target=goal, floor=floor, trials=trials)


def main():
    report = json.loads((OUTPUTS / "lsmr-holdout-benchmark.json").read_text(encoding="utf-8"))
    summaries = {(row["matrix"], row["fraction"]): row for row in report["summary"]}
    tracer = trace_driver()
    records = []
    for name, case in report["matrices"].items():
        group = case["group"]
        matrix, rhs, _, _ = (load_public(group, name, case["seed"]) if group
                             else load_synthetic(name, case["seed"]))
        rhs /= np.linalg.norm(rhs)
        rows, initial_g = collect_trace(tracer, fast_operator(matrix), rhs)
        for target in case["goals"]:
            diagnostics = explain_target(rows, initial_g, target["goal"])
            summary = summaries[name, target["fraction"]]
            if diagnostics["lsmr_hit"] != summary["baseline_hit"] or diagnostics["adaptive_hit"] != summary["adaptive_hit"]:
                raise RuntimeError(f"Could not reproduce the target crossing for {name}, {target['fraction']}")
            row = {**summary, **diagnostics, "shape": case["shape"], "nnz": case["nnz"]}
            if row["ratio"] is not None:
                baseline_seconds = row["baseline_seconds"]
                # A first-order break-even estimate based on average baseline time per iteration.
                row["estimated_gross_savings_seconds"] = baseline_seconds * row["saved_fraction"]
                row["estimated_net_overhead_seconds"] = row["adaptive_seconds"] - (
                    baseline_seconds - row["estimated_gross_savings_seconds"]
                )
            records.append(row)
        print(name, "verified", flush=True)

    control = control_rhs(tracer)
    measured = [row for row in records if row["ratio"] is not None]
    gaps = [row for row in measured if row["lsqr_hit"] < row["lsmr_hit"]]
    equal = [row for row in gaps if row["iterations_saved"] == 0]
    print("LSQR head start", len(gaps), "without adaptive iteration gain", len(equal), flush=True)
    print("Breakdown without iteration gain", Counter(
        "G cap" if row["maximum_progress_to_target_along_direction"] >= 1 else "direction"
        for row in equal
    ), flush=True)
    for shape in ([r for r in measured if r["shape"][0] == r["shape"][1]],
                  [r for r in measured if r["shape"][0] != r["shape"][1]]):
        print("shape", len(shape), Counter(r["time_class"] for r in shape),
              median(r["ratio"] for r in shape), flush=True)
    for row in measured:
        if row["time_class"] in ("time win", "time loss") or row["matrix"] in ("thermal1", "lp_fit2p", "diagonal_log_2"):
            print(row["matrix"], row["fraction"], row["time_class"],
                  (row["lsqr_hit"], row["adaptive_hit"], row["lsmr_hit"]),
                  row["insufficient_iterations"],
                  round(row["maximum_progress_to_target_with_cap"], 3),
                  round(row["maximum_progress_to_target_along_direction"], 3),
                  f"ms gross {1000*row['estimated_gross_savings_seconds']:.4f} "
                  f"overhead {1000*row['estimated_net_overhead_seconds']:.4f}", flush=True)
    print("Right-hand side control", control, flush=True)
    (OUTPUTS / "lsmr-holdout-diagnostics.json").write_text(
        json.dumps(dict(conditions=records, fixed_matrix_rhs_control=control), indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

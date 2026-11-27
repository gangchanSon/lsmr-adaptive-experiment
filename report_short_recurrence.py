import json
import platform
from math import hypot
from statistics import median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import scipy
from matplotlib.ticker import StrMethodFormatter

from benchmark_short_recurrence import (
    EPSILON_LIMIT, TARGET_MARGIN, ResidualGradient, build_driver, load_updates, solve,
)
from reproduce_figure_7_1 import OUTPUTS
from trace_adaptive_experiment import ATOL, CASES, EXPERIMENT, fast_operator, matrix_and_target


def inspect_trace(rows, initial_g, goal):
    target = goal * (1 - TARGET_MARGIN)
    gradient = ResidualGradient()
    cosine, sine = 1.0, 0.0
    previous_g = initial_g
    active = False
    violations = 0
    first_r, first_s2, first_baseline_s2 = None, None, None
    max_epsilon = 0.0
    expected_at_first_r = None
    for k, row in enumerate(rows, 1):
        rho, theta, z, qr_r, r, g, norm_a = row[2:9]
        upper = sine * rho
        diagonal = hypot(cosine * rho, theta)
        cosine, sine = cosine * rho / diagonal, theta / diagonal
        active |= qr_r <= target
        gradient.advance(upper, diagonal, track=active)
        if first_baseline_s2 is None and g <= ATOL * norm_a * r:
            first_baseline_s2 = k

        candidate_r, candidate_g = r, g
        hit = r <= target
        if qr_r <= target < r:
            cap = min((1 + EPSILON_LIMIT) * g, previous_g)
            eta = theta**2 * z / diagonal
            step, norm, hit = gradient.step_for_target(r, g, cap, target, eta)
            quadratic = step * (2 * abs(eta) * norm - step * gradient.image_norm_squared / norm**2)
            candidate_r = target if hit else np.sqrt(max(qr_r**2, r**2 - quadratic))
            candidate_g = hypot(g, step)
            max_epsilon = max(max_epsilon, candidate_g / g - 1)
        if first_r is None and hit:
            first_r, expected_at_first_r = k, (float(candidate_r), float(candidate_g))
        if first_s2 is None and candidate_g <= ATOL * norm_a * candidate_r:
            first_s2 = k
        violations += candidate_g > previous_g * (1 + 2e-7) + 1e-14
        previous_g = candidate_g

    return dict(r_hit=first_r, s2_hit=first_s2, baseline_s2_hit=first_baseline_s2,
                g_increases=int(violations), max_epsilon=float(max_epsilon),
                first_hit_residuals=expected_at_first_r)


def direct_s2_checks():
    updates, driver = load_updates(), build_driver()
    result = {}
    for name in ("lp_woodw", "lp_greenbeb"):
        budget, (goal,) = CASES[name]
        matrix, rhs = matrix_and_target(name)
        operator = fast_operator(matrix)
        checks = {
            mode: solve(operator, rhs, goal, budget, updates, driver, adaptive=adaptive, require_s2=True)
            for mode, adaptive in (("lsmr", False), ("short", True))
        }
        assert checks["lsmr"]["iteration"] == checks["short"]["iteration"]
        result[name] = checks
    return result


def main():
    path = EXPERIMENT / "results" / "short_recurrence_runtime.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    recheck_path = EXPERIMENT / "results" / "short_recurrence_runtime_rechecks.json"
    rechecks = json.loads(recheck_path.read_text(encoding="utf-8"))
    summaries = []
    for name, (budget, goals) in CASES.items():
        with np.load(EXPERIMENT / "results" / f"{name}_trace.npz") as reference:
            rows, initial_g = reference["trace"], float(reference["initial_g"])
        for goal in goals:
            rechecked = str(goal) in rechecks.get(name, {})
            records = rechecks[name][str(goal)] if rechecked else raw[name][str(goal)]
            assert all(len(trials) == 3 for trials in records.values())
            assert all(trial["r"] <= goal for trials in records.values() for trial in trials)
            values = {key: median(trial["seconds"] for trial in trials) for key, trials in records.items()}
            iterations = {key: trials[0]["iteration"] for key, trials in records.items()}
            assert all(trial["iteration"] == iterations[key] for key, trials in records.items() for trial in trials)
            assert iterations["stock"] == iterations["lsmr"]
            check = inspect_trace(rows, initial_g, goal)
            assert check["r_hit"] == iterations["short"]
            assert check["g_increases"] == 0 and check["max_epsilon"] <= EPSILON_LIMIT + 2e-7
            assert check["s2_hit"] == check["baseline_s2_hit"]
            for trial in records["short"]:
                expected_r, expected_g = check["first_hit_residuals"]
                np.testing.assert_allclose(trial["r"], expected_r, rtol=1e-8, atol=0)
                np.testing.assert_allclose(trial["g"], expected_g, rtol=2e-6, atol=1e-14)

            paired = {
                baseline: [a["seconds"] / b["seconds"]
                           for a, b in zip(records["short"], records[baseline], strict=True)]
                for baseline in ("stock", "lsmr")
            }
            summary = dict(matrix=name, target=goal, iterations=iterations, median_seconds=values,
                           rechecked_timing=rechecked,
                           selection_seconds=median(trial["selection_seconds"] for trial in records["short"]),
                           paired_ratios=paired, monotonicity_and_s2=check)
            summaries.append(summary)
            detail = " ".join(f"{values[key]:.7f}" for key in ("stock", "lsmr", "short"))
            print(f"{name:12} {goal:g} {iterations['lsmr']} -> {iterations['short']}  {detail} "
                  f"ratio {values['short']/values['stock']:.4f} / {values['short']/values['lsmr']:.4f}; "
                  f"wins {sum(x < 1 for x in paired['stock'])}/{sum(x < 1 for x in paired['lsmr'])}; "
                  f"eps seconds {summary['selection_seconds']:.7f}; S2 {check['s2_hit']}")

    s2 = direct_s2_checks()
    print("Direct S2: " + ", ".join(f"{name} k={runs['short']['iteration']}" for name, runs in s2.items()))
    OUTPUTS.mkdir(exist_ok=True)
    output = dict(
        protocol="Three sequential runs per method and target, with cyclic execution order",
        recheck_protocol="Two conditions with large baseline time variation were each remeasured after warm-up; the summary uses the three new runs for those conditions",
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         requested_blas_threads=1),
        algorithms={"stock": "Unmodified SciPy LSMR", "lsmr": "LSMR with the shared C vector kernel",
                    "short": "Adaptive LSMR with the shared C kernel and a restricted gradient correction"},
        epsilon_cap=EPSILON_LIMIT, s2_atol=ATOL, relative_target_margin=TARGET_MARGIN,
        direct_s2=s2, summary=summaries, trials=raw, rechecked_trials=rechecks,
    )
    (OUTPUTS / "lsmr-short-recurrence-results.json").write_text(json.dumps(output, indent=2), encoding="utf-8")

    figure, axis = plt.subplots(figsize=(9, 5.0), layout="constrained")
    figure.suptitle("End-to-end time at the same residual target", fontsize=15)
    for index, summary in enumerate(summaries):
        med = summary["median_seconds"]
        times = [med["short"] / med[baseline] for baseline in ("stock", "lsmr")]
        axis.scatter(times[0], index - 0.14, color="#32699e", s=37,
                     label="vs. stock LSMR" if index == 0 else None)
        axis.scatter(times[1], index + 0.14, color="#995839", s=37, marker="D",
                     label="vs. same C kernel" if index == 0 else None)

    axis.set_yticks(range(len(summaries)), [f"{row['matrix']}   ·   {row['target']:g}" for row in summaries])
    axis.invert_yaxis()
    axis.axvline(1, color="#4d555d", linestyle="--", linewidth=1.2)
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}×"))
    axis.set_xlabel("Adaptive time ÷ baseline time (3-run medians)")
    axis.grid(alpha=0.18)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, ncols=2, loc="outside lower center", frameon=False)
    figure.savefig(OUTPUTS / "lsmr-short-recurrence-runtime.png", dpi=170)


if __name__ == "__main__":
    main()

import json
import platform
from collections import Counter, defaultdict
from statistics import median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import scipy
from matplotlib.ticker import PercentFormatter

from holdout_cases import DROP_FRACTIONS, MIN_TIME_GAIN, PUBLIC_CASES, REFERENCE_BUDGET, REPEATS, SYNTHETIC_CASES, TRACE_BUDGET
from reproduce_figure_7_1 import EXPERIMENT, OUTPUTS


STYLES = {
    "time win": ("#147b68", "Time win"),
    "mixed or small": ("#a9bac8", "Mixed or small"),
    "time loss": ("#a95134", "Time loss"),
    "unverified or unreached": ("#5f6068", "Unverified or unreached"),
}


def build_summary(records):
    targets = []
    for name, record in records.items():
        for goal in record.get("goals", []):
            profile = goal["profile"]
            timing = goal.get("timing")
            baseline_k = profile["baseline_hit"]
            adaptive_k = profile["adaptive_hit"]
            reached_pair = baseline_k is not None and adaptive_k is not None
            saved = baseline_k - adaptive_k if reached_pair else None
            joint = goal.get("joint_verification", {})
            joint_valid = all("iteration" in joint.get(key, {}) for key in ("baseline", "adaptive"))
            targets.append(dict(
                matrix=name, category=record["category"], group=record["group"],
                target=goal["goal"], fraction=goal["fraction"], baseline_hit=baseline_k,
                adaptive_hit=adaptive_k, iterations_saved=saved,
                saved_fraction=saved / baseline_k if reached_pair and baseline_k else None,
                time_class=timing["speed_class"] if timing else "unverified or unreached",
                joint_direct_valid=joint_valid,
                joint_unchanged=joint["baseline"]["iteration"] == joint["adaptive"]["iteration"] if joint_valid else None,
                standalone_s2_unchanged=profile["baseline_s2"] == profile["adaptive_s2"],
                baseline_s2_hit=profile["baseline_s2"], adaptive_s2_hit=profile["adaptive_s2"],
                g_increases=profile["g_increases"], max_epsilon=profile["max_epsilon"],
                ratio=timing["median_ratio"] if timing else None,
                time_saved_seconds=(timing["median_baseline_seconds"] - timing["median_adaptive_seconds"]) if timing else None,
                baseline_seconds=timing["median_baseline_seconds"] if timing else None,
                adaptive_seconds=timing["median_adaptive_seconds"] if timing else None,
                profile_matches_time=timing["trace_matches"] if timing else None,
            ))
    return targets


def print_summary(records, rows):
    measured = [row for row in rows if row["ratio"] is not None]
    verified_joints = [row for row in rows if row["joint_direct_valid"]]
    comparable_iterations = [row for row in rows if row["iterations_saved"] is not None]
    print(f"Matrices {len(records)}, goal rows {len(rows)}, timed {len(measured)}")
    print("Time classes", Counter(row["time_class"] for row in rows))
    print("Median paired time ratio", median(row["ratio"] for row in measured))
    print("Iterations saved, unchanged, regressed", Counter(np.sign(row["iterations_saved"]) for row in comparable_iterations))
    print("Monotonicity violations", sum(row["g_increases"] for row in rows), "max eps", max(row["max_epsilon"] for row in rows))
    print("S2 hit counts", sum(row["baseline_s2_hit"] is not None for row in rows),
          sum(row["adaptive_s2_hit"] is not None for row in rows),
          "changed", sum(not row["standalone_s2_unchanged"] for row in rows))
    print("Direct joint checks", len(verified_joints), "unchanged", sum(row["joint_unchanged"] for row in verified_joints))
    print("RHS sources", Counter(case.get("rhs_source") for case in records.values()))
    print("Reference status", Counter(case.get("reference", {}).get("status") for case in records.values()))
    print("Profile/timing mismatches", sum(row["profile_matches_time"] is False for row in rows))
    print("New matrices with a time win", len({row["matrix"] for row in rows if row["time_class"] == "time win"}))
    for fraction in DROP_FRACTIONS:
        selected = [r for r in rows if r["fraction"] == fraction]
        print(f"{fraction:.0%}:", Counter(row["time_class"] for row in selected))
    for row in sorted(rows, key=lambda r: r["time_saved_seconds"] or 0, reverse=True)[:12]:
        print(row["matrix"], row["fraction"], f"ratio {row['ratio']}",
              f"saved seconds {row['time_saved_seconds']}", "saved iterations", row["iterations_saved"], row["time_class"])
    for name, case in records.items():
        if "error" in case or "warning" in case:
            print("Matrix issue", name, case.get("error", case.get("warning")))
        for goal in case.get("goals", []):
            if "target_verification_error" in goal:
                print("Target error", name, goal["fraction"], goal["target_verification_error"])
            if any("error" in result for result in goal.get("joint_verification", {}).values()):
                print("S2 error", name, goal["fraction"], goal["joint_verification"])


def plot(rows):
    groups = defaultdict(Counter)
    for row in rows:
        groups[row["category"]][row["time_class"]] += 1
    figure, (counts_axis, scatter_axis) = plt.subplots(1, 2, figsize=(12.0, 4.6), layout="constrained")
    figure.suptitle("Adaptive LSMR on the expanded test set", fontsize=15)

    left = np.zeros(len(groups))
    for key, (color, label) in STYLES.items():
        counts = [group[key] for group in groups.values()]
        counts_axis.barh(list(groups), counts, left=left, color=color, label=label, height=0.64)
        for index, count in enumerate(counts):
            if count:
                light_color = key in ("time win", "time loss", "unverified or unreached")
                counts_axis.text(left[index] + count / 2, index, str(count), va="center", ha="center",
                                 color="white" if light_color else "#182128", fontsize=9)
        left += counts
    counts_axis.invert_yaxis()
    counts_axis.set(xlabel="Residual targets (three per matrix)", title="Repeated timing outcomes")
    counts_axis.grid(axis="x", alpha=0.17)
    counts_axis.set_axisbelow(True)

    for key, (color, _) in STYLES.items():
        selected = [row for row in rows if row["time_class"] == key and row["ratio"] is not None]
        scatter_axis.scatter([row["saved_fraction"] for row in selected],
                             [row["ratio"] for row in selected], color=color, alpha=0.80, s=32)
    scatter_axis.axhline(1, color="#4f5962", linewidth=1, linestyle="--")
    scatter_axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    scatter_axis.set(xlabel="Iterations saved relative to baseline", ylabel="Adaptive time / baseline time",
                     title="Fewer iterations and total time")
    scatter_axis.grid(alpha=0.17)
    handles, labels = counts_axis.get_legend_handles_labels()
    figure.legend(handles, labels, ncols=4, loc="outside lower center", frameon=False)
    figure.savefig(OUTPUTS / "lsmr-holdout-benchmark.png", dpi=170)


def main():
    records = json.loads((EXPERIMENT / "results" / "holdout_runtime.json").read_text(encoding="utf-8"))
    assert len(records) == len(PUBLIC_CASES) + len(SYNTHETIC_CASES)
    rows = build_summary(records)
    print_summary(records, rows)
    OUTPUTS.mkdir(exist_ok=True)
    report = dict(
        protocol=dict(target_fractions=DROP_FRACTIONS, trace_iterations=TRACE_BUDGET,
                      reference_iterations=REFERENCE_BUDGET, paired_repeats=REPEATS,
                      minimum_gain=MIN_TIME_GAIN, required_wins=REPEATS,
                      baseline="Basic LSMR with the same C vector kernel",
                      requested_blas_threads=1, python=platform.python_version(),
                      numpy=np.__version__, scipy=scipy.__version__),
        summary=rows, matrices=records,
    )
    (OUTPUTS / "lsmr-holdout-benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot(rows)


if __name__ == "__main__":
    main()

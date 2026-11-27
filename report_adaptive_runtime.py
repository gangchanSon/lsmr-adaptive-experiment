import json
import platform
from statistics import median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import scipy
from matplotlib.ticker import StrMethodFormatter

from reproduce_figure_7_1 import EXPERIMENT, OUTPUTS
from trace_adaptive_experiment import CASES


def main():
    source = EXPERIMENT / "results" / "adaptive_runtime.json"
    trials = json.loads(source.read_text(encoding="utf-8"))
    summaries = []
    for name, (_, goals) in CASES.items():
        for goal in goals:
            runs = trials[name][str(goal)]
            baseline = runs["lsmr"]
            adaptive = runs["adaptive"]
            assert len(baseline) == len(adaptive) == 3
            assert all(run["r"] <= goal for run in baseline + adaptive)
            assert len({run["iteration"] for run in baseline}) == 1
            assert len({run["iteration"] for run in adaptive}) == 1
            lsmr_seconds = median(run["seconds"] for run in baseline)
            middle_run = sorted(adaptive, key=lambda run: run["seconds"])[1]
            adaptive_seconds = middle_run["seconds"]
            components = [
                adaptive_seconds - middle_run["epsilon_seconds"] - middle_run["reconstruct_seconds"],
                middle_run["epsilon_seconds"],
                middle_run["reconstruct_seconds"],
            ]
            summary = dict(matrix=name, residual_target=goal, lsmr_iterations=baseline[0]["iteration"],
                           adaptive_iterations=middle_run["iteration"], lsmr_seconds=lsmr_seconds,
                           prior_projected_adaptive_iterations=middle_run["offline_iteration"],
                           adaptive_seconds=adaptive_seconds, ratio=adaptive_seconds / lsmr_seconds,
                           representative_adaptive_phases_seconds=components,
                           median_seconds_excluding_reconstruction=median(
                               run["seconds"] - run["reconstruct_seconds"] for run in adaptive))
            summaries.append(summary)
            print(f"{name:12s} {goal:g} {lsmr_seconds:.8f} {adaptive_seconds:.8f} "
                  f"{summary['ratio']:.4f} {components[1]:.8f} {components[2]:.8f} "
                  f"{summary['median_seconds_excluding_reconstruction'] / lsmr_seconds:.4f}")

    OUTPUTS.mkdir(exist_ok=True)
    output = dict(
        method="Three serial timed runs per method; execution order alternated within target",
        maximum_epsilon=0.05, target_margin=1e-9,
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         requested_blas_threads=1),
        timed_scope="Solve, epsilon selection, solution reconstruction, and direct residual verification; data loading and scaling excluded",
        phase_order=["solve and direct verification", "adaptive epsilon selection", "solution reconstruction"],
        summary=summaries, trials=trials,
    )
    (OUTPUTS / "lsmr-adaptive-runtime.json").write_text(json.dumps(output, indent=2), encoding="utf-8")

    figure, axis = plt.subplots(figsize=(9.6, 5.2), layout="constrained")
    figure.suptitle("Time to return a solution at the same residual target", fontsize=15)
    palette = ("#36679b", "#ad631c", "#87a6ab")
    labels = ("Solve and verify", "Select epsilon", "Reconstruct solution")
    for i, summary in enumerate(summaries):
        left = 0.0
        for j, value in enumerate(summary["representative_adaptive_phases_seconds"]):
            width = value / summary["lsmr_seconds"]
            axis.barh(i, width, left=left, height=0.61, color=palette[j], label=labels[j] if i == 2 else None)
            left += width
        axis.text(left + 0.035, i, f"{left:.2f}×", va="center")

    axis.axvline(1, color="#333940", linestyle="--", linewidth=1.3, label="Stock LSMR")
    axis.set_yticks(range(len(summaries)), [f"{row['matrix']}   ·   {row['residual_target']:g}" for row in summaries])
    axis.invert_yaxis()
    axis.set_xlim(0, max(row["ratio"] for row in summaries) + 0.28)
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:g}×"))
    axis.set_xlabel("Wall-clock time relative to stock LSMR (median of 3 runs)")
    axis.grid(axis="x", alpha=0.16)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    handles, legend_labels = axis.get_legend_handles_labels()
    figure.legend(handles, legend_labels, ncols=4, loc="outside lower center", frameon=False)
    figure.savefig(OUTPUTS / "lsmr-adaptive-runtime.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    main()

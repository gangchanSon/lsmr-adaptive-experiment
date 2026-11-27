import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

from reproduce_figure_7_1 import EXPERIMENT, OUTPUTS


COLORS = ("#285e9a", "#147b6d", "#a45132")
STYLES = ("-", "-", "--")


def main():
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 7.3), layout="constrained")
    figure.suptitle("Adaptive LSMR reaches the residual target in fewer iterations", fontsize=15)
    cases = (
        ("lp_woodw", 0, "0.990", False),
        ("lp_greenbeb", 0, "0.500", False),
        ("hcircuit", 2, r"$10^{-5}$", True),
        ("trans5", 2, r"$10^{-5}$", True),
    )
    for axis, (name, index, target_label, log_scale) in zip(axes.flat, cases, strict=True):
        with np.load(EXPERIMENT / "results" / f"{name}_adaptive_0.05.npz") as data:
            goal = data["goals"][index]
            lsqr_hit, lsmr_hit, adaptive_hit = data[f"{index}_r_hits"]
            rows = data["rows"]
            adaptive = data[f"{index}_r"]
            active = data[f"{index}_weights"] < 1
            lsqr, lsmr = np.r_[1, rows[:, 5]], np.r_[1, rows[:, 6]]

        start = int(lsqr_hit * (0.82 if log_scale else 0.45))
        stop = min(len(lsqr) - 1, int(lsmr_hit * 1.18))
        window = slice(start, stop + 1)
        steps = np.arange(start, stop + 1)
        axis.plot(steps, lsqr[window], color=COLORS[0], linestyle=STYLES[0], linewidth=1.8)
        axis.plot(steps, lsmr[window], color=COLORS[2], linestyle=STYLES[2], linewidth=1.8)
        axis.plot(steps, np.where(active, adaptive, np.nan)[window], color=COLORS[1], linewidth=2.3)
        axis.axhline(goal, color="#4f5459", linewidth=1, linestyle=":")
        for color, iteration, values in zip(
            COLORS, (lsqr_hit, adaptive_hit, lsmr_hit), (lsqr, adaptive, lsmr), strict=True
        ):
            axis.plot(iteration, values[iteration], marker="o", color=color, markersize=4.5)
        axis.set_xlim(start, stop)
        if log_scale:
            axis.set_yscale("log")
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.set_title(rf"{name}   ($R_\star$ = {target_label})", loc="left", fontsize=12)
        axis.set(xlabel="Iteration", ylabel=r"Residual norm $R$")
        axis.grid(alpha=0.18)

    handles = [Line2D([], [], color=color, linestyle=style, linewidth=2, label=label)
               for color, style, label in zip(COLORS, STYLES, ("LSQR", "Adaptive", "LSMR"), strict=True)]
    handles.append(Line2D([], [], color="#4f5459", linestyle=":", label="Target"))
    figure.legend(handles=handles, ncols=4, loc="outside lower center", frameon=False)
    figure.savefig(OUTPUTS / "lsmr-adaptive-target-results.png", dpi=170)


if __name__ == "__main__":
    main()

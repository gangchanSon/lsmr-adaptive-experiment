from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.sparse.linalg import lsmr, lsqr


EXPERIMENT = Path(__file__).resolve().parent
OUTPUTS = EXPERIMENT.parents[1] / "outputs"


def load_problem(name):
    path = EXPERIMENT / "data" / f"{name}.mat"
    problem = loadmat(path, simplify_cells=True)["Problem"]
    matrix = problem["A"].T.tocsr().astype(np.float64)
    target = np.asarray(problem["aux"]["c"], dtype=np.float64).reshape(-1)
    column_norms = np.sqrt(np.asarray(matrix.power(2).sum(axis=0)).ravel())
    # Zero columns contain no direction to normalize.
    scales = np.divide(
        1, column_norms, out=np.ones_like(column_norms), where=column_norms > 0
    )
    return matrix.multiply(scales).tocsr(), target / np.linalg.norm(target)


def measure_residuals(matrix, target, budget):
    transpose = matrix.T.tocsr()
    residuals = np.empty((2, budget + 1, 2))
    residuals[:, 0] = np.linalg.norm(target), np.linalg.norm(transpose @ target)
    options = {"atol": 0, "btol": 0, "conlim": 0}
    for iteration in range(1, budget + 1):
        results = (
            lsqr(matrix, target, iter_lim=iteration, **options),
            lsmr(matrix, target, maxiter=iteration, **options),
        )
        for index, (solution, _, actual_iterations, *_) in enumerate(results):
            if actual_iterations != iteration:
                raise RuntimeError(
                    f"Requested {iteration} iterations but ran {actual_iterations}"
                )
            residual = target - matrix @ solution
            residuals[index, iteration] = (
                np.linalg.norm(residual), np.linalg.norm(transpose @ residual)
            )
    return residuals


def main():
    cases = (
        ("lp_greenbeb", 300, (0.35, 1.025)),
        ("lp_woodw", 90, (0.9877, 1.0004)),
    )
    figure, axes = plt.subplots(ncols=2, figsize=(10.2, 4.1), layout="constrained")
    figure.suptitle("Figure 7.1 reproduction | LSQR vs. LSMR", fontsize=14)
    measurements = {}

    for axis, (name, budget, y_limits) in zip(axes, cases, strict=True):
        matrix, target = load_problem(name)
        residuals = measure_residuals(matrix, target, budget)
        measurements[name] = residuals
        lsqr_r, lsmr_r = residuals[:, :, 0]
        gap = lsmr_r - lsqr_r
        peak = int(np.argmax(gap))
        print(
            f"{name}: A={matrix.shape}, nnz={matrix.nnz}, k={peak}, "
            f"LSQR R={lsqr_r[peak]:.9f}, LSMR R={lsmr_r[peak]:.9f}, "
            f"max gap={gap[peak]:.9f}",
            flush=True,
        )
        iterations = np.arange(budget + 1)
        axis.plot(iterations, lsqr_r, label="LSQR", color="#205b9d", linewidth=1.8)
        axis.plot(
            iterations, lsmr_r, label="LSMR", color="#ab512a", linewidth=1.8,
            linestyle="--",
        )
        axis.set(title=name, xlabel="Iteration", ylabel=r"Residual norm $\|b-Ax_k\|$")
        axis.set_xlim(0, budget)
        axis.set_ylim(*y_limits)
        axis.grid(alpha=0.22)
        axis.legend(frameon=False)

    OUTPUTS.mkdir(exist_ok=True)
    np.savez(EXPERIMENT / "results" / "figure_7_1_residuals.npz", **measurements)
    figure.savefig(OUTPUTS / "lsmr-figure-7-1.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    main()

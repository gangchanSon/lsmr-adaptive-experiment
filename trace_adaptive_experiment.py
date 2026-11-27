import argparse
import inspect
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.sparse.linalg import LinearOperator, lsmr

from reproduce_figure_7_1 import EXPERIMENT, load_problem


CASES = {
    "lp_greenbeb": (300, (0.5,)),
    "lp_woodw": (90, (0.990,)),
    "hcircuit": (25000, (1e-3, 1e-4, 1e-5)),
    "trans5": (12000, (1e-3, 1e-4, 1e-5)),
}
ATOL = 1e-8


def matrix_and_target(name):
    if name.startswith("lp_"):
        return load_problem(name)
    problem = loadmat(EXPERIMENT / "data" / f"{name}.mat", simplify_cells=True)["Problem"]
    matrix = problem["A"].tocsr().astype(np.float64)
    matrix.eliminate_zeros()
    target = np.asarray(problem["b"], dtype=np.float64).reshape(-1)
    row_norms = np.sqrt(np.asarray(matrix.power(2).sum(axis=1)).ravel() + target**2)
    assert np.all(row_norms > 0)
    matrix = matrix.multiply((1 / row_norms)[:, None]).tocsr()
    target = target / row_norms
    column_norms = np.sqrt(np.asarray(matrix.power(2).sum(axis=0)).ravel())
    assert np.all(column_norms > 0)
    return matrix.multiply(1 / column_norms).tocsr(), target / np.linalg.norm(target)


def fast_operator(matrix):
    transpose = matrix.T.tocsr()
    return LinearOperator(matrix.shape, matvec=matrix.dot, rmatvec=transpose.dot, dtype=np.float64)


def trace(name, budget):
    matrix, target = matrix_and_target(name)
    operator = fast_operator(matrix)
    initial_g = np.linalg.norm(operator.rmatvec(target))
    records = np.empty((budget, 10))

    def record(k, alpha, beta, rho, theta, phi, qr_r, mr_r, mr_g, estimated_a, xnorm):
        records[k - 1] = alpha, beta, rho, theta, phi, qr_r, mr_r, mr_g, estimated_a, xnorm
        if k % 5000 == 0:
            print(f"{name} {k}/{budget}: LSQR R={qr_r:.7g}; LSMR R={mr_r:.7g}", flush=True)

    source = inspect.getsource(lsmr)
    anchor = "        normar = abs(zetabar)\n        normx = norm(x)\n"
    hook = (
        "        record(itn, alpha, beta, rho, thetanew, betahat, abs(betadd), "
        "normr, normar, normA, normx)\n"
    )
    if source.count(anchor) != 1:
        raise RuntimeError("Could not uniquely locate the iteration recorder in SciPy LSMR")
    namespace = dict(lsmr.__globals__, record=record)
    exec(compile(source.replace(anchor, anchor + hook), "lsmr_with_residual_recorder", "exec"), namespace)
    result = namespace["lsmr"](operator, target, atol=0, btol=0, conlim=0, maxiter=budget)
    actual = result[2]
    residual = target - matrix @ result[0]
    exact_last = (np.linalg.norm(residual), np.linalg.norm(operator.rmatvec(residual)))
    destination = EXPERIMENT / "results" / f"{name}_trace.npz"
    np.savez(destination, trace=records[:actual], initial_g=initial_g, exact_last=exact_last)
    print(f"{name}: traced {actual}; observed final R/G {exact_last}; {destination.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix", choices=CASES)
    args = parser.parse_args()
    trace(args.matrix, CASES[args.matrix][0])

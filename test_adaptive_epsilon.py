import argparse

import numpy as np
from scipy.optimize import brentq

from reproduce_figure_7_1 import EXPERIMENT, load_problem


def project(operator_images, rhs):
    basis, triangular = np.linalg.qr(np.column_stack(operator_images), mode="reduced")
    coordinates = basis.T @ rhs
    remainder = np.linalg.norm(rhs - basis @ coordinates)
    return triangular, coordinates, remainder


def residuals_for_weight(ordinary, normal, weight):
    r_matrix, r_rhs, r_remainder = ordinary
    g_matrix, g_rhs, g_remainder = normal
    r_scale, g_scale = np.sqrt([1 - weight, weight])
    matrix = np.vstack((r_scale * r_matrix, g_scale * g_matrix))
    rhs = np.concatenate((r_scale * r_rhs, g_scale * g_rhs))
    coordinates = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
    return (
        np.hypot(np.linalg.norm(r_rhs - r_matrix @ coordinates), r_remainder),
        np.hypot(np.linalg.norm(g_rhs - g_matrix @ coordinates), g_remainder),
    )


def target_step(evaluate, lsqr_result, lsmr_result, residual_goal, normal_cap):
    if lsqr_result[0] > residual_goal or lsmr_result[0] <= residual_goal:
        return lsmr_result, None, "baseline"

    goal_weight = brentq(lambda weight: evaluate(weight)[0] - residual_goal, 0, 1)
    goal_result = evaluate(goal_weight)
    if goal_result[1] <= normal_cap:
        return goal_result, goal_result[1], "target feasible"

    if normal_cap <= lsmr_result[1]:
        return lsmr_result, goal_result[1], "no headroom"

    cap_weight = brentq(lambda weight: evaluate(weight)[1] - normal_cap, 0, 1)
    return evaluate(cap_weight), goal_result[1], "capped"


def pilot(name, residual_goal, maximum_epsilon, iterations):
    matrix, rhs = load_problem(name)
    with np.load(EXPERIMENT / "results" / "figure_7_1_residuals.npz") as results:
        reference = results[name]
    if not 1 <= iterations < reference.shape[1]:
        raise ValueError("The requested range must be covered by the baseline curves")

    transpose = matrix.T.tocsr()
    normal_rhs = transpose @ rhs
    previous_g = np.linalg.norm(normal_rhs)
    direction = normal_rhs / previous_g
    basis, images, normal_images = [], [], []

    print("k   R(LSQR)      R(LSMR)      R(adaptive)  needed eps  actual eps  status")
    for iteration in range(1, iterations + 1):
        basis.append(direction)
        image = matrix @ direction
        normal_image = transpose @ image
        images.append(image)
        normal_images.append(normal_image)

        ordinary = project(images, rhs)
        normal = project(normal_images, normal_rhs)

        def evaluate(weight):
            return residuals_for_weight(ordinary, normal, weight)

        lsqr_result = evaluate(0)
        lsmr_result = evaluate(1)
        np.testing.assert_allclose(
            [lsqr_result, lsmr_result], reference[:, iteration], rtol=0, atol=2e-9
        )

        g_lsmr = lsmr_result[1]
        cap = min((1 + maximum_epsilon) * g_lsmr, previous_g)
        current, needed_g, status = target_step(
            evaluate, lsqr_result, lsmr_result, residual_goal, cap
        )
        r, g = current
        assert g <= cap + 1e-11 and r <= lsmr_result[0] + 1e-11
        previous_g = g
        needed = "-" if needed_g is None else f"{(needed_g / g_lsmr - 1):.3%}"
        actual = g / g_lsmr - 1 if g_lsmr else 0.0
        print(f"{iteration:2}  {lsqr_result[0]:.9f}  {lsmr_result[0]:.9f}  "
              f"{r:.9f}  {needed:>10}  {actual:10.3%}  {status}")

        if r <= residual_goal + 1e-12:
            print(f"First target hit: k={iteration}")
            return
        if iteration == iterations:
            break

        # Reorthogonalized Krylov basis for the research reference calculation.
        basis_matrix = np.column_stack(basis)
        direction = normal_image.copy()
        for _ in range(2):
            direction -= basis_matrix @ (basis_matrix.T @ direction)
        direction /= np.linalg.norm(direction)

    print("The target was not reached within the measured range")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", default="lp_woodw", choices=["lp_woodw", "lp_greenbeb"])
    parser.add_argument("--target", type=float, default=0.990)
    parser.add_argument("--max-epsilon", type=float, default=0.05)
    parser.add_argument("--iterations", type=int, default=15)
    args = parser.parse_args()
    if args.max_epsilon < 0 or not 0 < args.target < 1:
        parser.error("The cap must be nonnegative and the target must lie between 0 and 1")
    pilot(args.matrix, args.target, args.max_epsilon, args.iterations)

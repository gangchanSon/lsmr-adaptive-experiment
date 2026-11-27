import argparse
import ctypes
import gc
import inspect
import json
from math import copysign, hypot, sqrt
from statistics import median
from time import perf_counter

import numpy as np
from scipy.linalg.blas import daxpy
from scipy.sparse.linalg import lsmr

from trace_adaptive_experiment import ATOL, CASES, EXPERIMENT, fast_operator, matrix_and_target


EPSILON_LIMIT = 0.05
TARGET_MARGIN = 1e-8


class ResidualGradient:
    """Norms of the last inverse column and its Gram-matrix image."""

    def __init__(self):
        self.column_norm_squared = 0.0
        self.gradient_norm_squared = 0.0
        self.image_norm_squared = 0.0

    def advance(self, upper, diagonal, track=True):
        multiplier = -upper / diagonal
        scale_squared = multiplier * multiplier
        diagonal_squared = diagonal * diagonal
        column = 1 / diagonal_squared + scale_squared * self.column_norm_squared
        self.column_norm_squared = column
        if not track:
            return multiplier, column
        old_gradient = self.gradient_norm_squared
        self.gradient_norm_squared = scale_squared * old_gradient + column * column
        self.image_norm_squared = (
            scale_squared * (self.image_norm_squared + 2 * column * old_gradient)
            + column * column * column
        )
        return multiplier, column

    def step_for_target(self, r, g, cap, target, eta):
        """Solve a scalar quadratic for the smallest normal-residual step."""
        norm = sqrt(self.gradient_norm_squared)
        slope = abs(eta) * norm
        curvature = self.image_norm_squared / self.gradient_norm_squared
        allowed = sqrt(max(0.0, (cap - g) * (cap + g)))
        step = min(allowed, slope / curvature)
        desired = (r - target) * (r + target)
        if step * (2 * slope - curvature * step) < desired:
            return step, norm, False
        return desired / (slope + sqrt(max(0.0, slope * slope - curvature * desired))), norm, True


def load_updates():
    library = ctypes.CDLL(str(EXPERIMENT / "lsmr_vector_updates.dll"))
    pointers = [ctypes.c_void_p] * 4
    library.update_lsmr.argtypes = [ctypes.c_size_t, *pointers, *([ctypes.c_double] * 3)]
    library.update_adaptive.argtypes = [ctypes.c_size_t, *pointers, ctypes.c_void_p, *([ctypes.c_double] * 5)]
    library.update_lsmr.restype = None
    library.update_adaptive.restype = None
    return library


class TargetCriterion:
    def __init__(self, target, updates, require_s2=False):
        self.target = target
        self.updates = updates
        self.require_s2 = require_s2
        self.selection_seconds = 0.0
        self.used_correction = False
        self.final_cap = float("inf")

    def start(self, x, h, hbar, v, normal_residual):
        self.buffers = (x.size, *(array.ctypes.data for array in (x, h, hbar, v)))
        self.previous_g = normal_residual

    def update(self, hbar_scale, x_scale, h_scale, rho, upper, diagonal, qr_r):
        self.updates.update_lsmr(*self.buffers, hbar_scale, x_scale, h_scale)

    def step(self, theta, z, diagonal, qr_r, r, g, norm_a, x):
        return r <= self.target and (not self.require_s2 or g <= ATOL * norm_a * r)


class ShortRecurrence(TargetCriterion):
    def __init__(self, target, updates, require_s2=False):
        super().__init__(target, updates, require_s2=require_s2)
        self.gradient = ResidualGradient()
        self.scale = 1.0
        self.adapting = True
        self.shifted_coordinates = 0

    def start(self, x, h, hbar, v, normal_residual):
        super().start(x, h, hbar, v, normal_residual)
        self.direction = np.zeros_like(x)
        self.adaptive_buffers = (*self.buffers, self.direction.ctypes.data)

    def update(self, hbar_scale, x_scale, h_scale, rho, upper, diagonal, qr_r):
        if not self.adapting:
            super().update(hbar_scale, x_scale, h_scale, rho, upper, diagonal, qr_r)
            return

        # Restrict the correction to second-QR coordinates created once
        # the target first becomes feasible for LSQR in the subspace.
        track = self.shifted_coordinates > 0 or qr_r <= self.target
        multiplier, column = self.gradient.advance(upper, diagonal, track=track)
        if not track:
            self.updates.update_lsmr(*self.buffers, hbar_scale, x_scale, h_scale)
            return
        self.shifted_coordinates += 1
        coefficient = column / (rho * diagonal)
        # The physical direction is scale * direction. Factoring out scale
        # reduces the common update to one multiply-add, fused with LSMR.
        next_scale = self.scale * multiplier
        if 1e-5 <= abs(next_scale) <= 1e5:
            self.updates.update_adaptive(*self.adaptive_buffers, hbar_scale, x_scale, h_scale,
                                         1.0, coefficient / next_scale)
            self.scale = next_scale
        else:
            self.updates.update_adaptive(*self.adaptive_buffers, hbar_scale, x_scale, h_scale,
                                         next_scale, coefficient)
            self.scale = 1.0

    def step(self, theta, z, diagonal, qr_r, r, g, norm_a, x):
        if r <= self.target:
            self.adapting = False
            self.previous_g = g
            return not self.require_s2 or g <= ATOL * norm_a * r

        if qr_r > self.target:
            self.previous_g = g
            return False

        started = perf_counter()
        cap = min((1 + EPSILON_LIMIT) * g, self.previous_g)
        eta = theta * theta * z / diagonal
        step, norm, reaches_target = self.gradient.step_for_target(r, g, cap, self.target, eta)
        corrected_g = hypot(g, step)
        self.previous_g = corrected_g
        self.selection_seconds += perf_counter() - started
        if reaches_target and (not self.require_s2 or corrected_g <= ATOL * norm_a * self.target):
            daxpy(self.direction, x, a=copysign(step, eta) * self.scale / norm)
            self.used_correction = True
            self.final_cap = cap
            return True
        return False


def build_driver():
    source = inspect.getsource(lsmr)
    initialization = "    # Main iteration loop.\n"
    anchor = "        normar = abs(zetabar)\n        normx = norm(x)\n"
    vector_updates = (
        "        hbar *= - (thetabar * rho / (rhoold * rhobarold))\n"
        "        hbar += h\n"
        "        x += (zeta / (rho * rhobar)) * hbar\n"
        "        h *= - (thetanew / rho)\n"
        "        h += v\n"
    )
    if any(source.count(section) != 1 for section in (initialization, anchor, vector_updates)):
        raise RuntimeError("Could not find the SciPy LSMR integration points")
    source = source.replace(initialization, "    observer.start(x, h, hbar, v, normar)\n" + initialization)
    source = source.replace(vector_updates,
        "        observer.update(-(thetabar * rho / (rhoold * rhobarold)), "
        "zeta / (rho * rhobar), -(thetanew / rho), rho, thetabar, rhobar, abs(s * betadd))\n")
    source = source.replace(
        anchor, anchor + "        if observer.step(thetanew, betahat, rhobar, "
        "abs(betadd), normr, normar, normA, x):\n            istop = 1\n            break\n",
    )
    namespace = dict(lsmr.__globals__)
    exec(compile(source, "lsmr_with_gradient_short_recurrence", "exec"), namespace)
    return namespace["lsmr"]


def solve(operator, rhs, goal, budget, updates, driver=None, adaptive=False, require_s2=False,
          collect_before=True):
    if collect_before:
        gc.collect()
    started = perf_counter()
    threshold = goal * (1 - TARGET_MARGIN)
    observer = None
    if driver is None:
        outcome = lsmr(operator, rhs, atol=0, btol=threshold, conlim=0, maxiter=budget)
    else:
        criterion = ShortRecurrence if adaptive else TargetCriterion
        observer = criterion(threshold, updates, require_s2=require_s2)
        driver.__globals__["observer"] = observer
        outcome = driver(operator, rhs, atol=0, btol=0, conlim=0, maxiter=budget)
    solution, _, iteration = outcome[:3]
    residual = rhs - operator.matvec(solution)
    r = np.linalg.norm(residual)
    g = np.linalg.norm(operator.rmatvec(residual))
    elapsed = perf_counter() - started
    if not np.isfinite([r, g]).all() or r > goal:
        raise RuntimeError(f"The returned solution missed Rstar={goal:g} at k={iteration}: R={r:.12g}")
    if observer is not None and g > observer.final_cap * (1 + 2e-7) + 1e-14:
        raise RuntimeError(f"The returned solution exceeded the G cap at iteration {iteration}")
    if require_s2 and g > ATOL * outcome[5] * r:
        raise RuntimeError(f"The returned solution missed S2 at iteration {iteration}")
    return dict(seconds=elapsed, iteration=iteration, r=float(r), g=float(g),
                selection_seconds=observer.selection_seconds if observer else 0.0,
                adjusted=observer.used_correction if observer else False,
                corrected_coordinates=observer.shifted_coordinates if adaptive else 0)


def main(repeats, cases, destination):
    driver = build_driver()
    updates = load_updates()
    measurements = {}
    for name in cases:
        budget, goals = CASES[name]
        matrix, rhs = matrix_and_target(name)
        operator = fast_operator(matrix)
        lsmr(operator, rhs, atol=0, btol=0, conlim=0, maxiter=5)
        measurements[name] = {}
        for goal in goals:
            kinds = ("stock", "lsmr", "short")
            records = {kind: [] for kind in kinds}
            print(f"{name} Rstar={goal:g}", flush=True)
            for repeat in range(repeats):
                order = kinds[repeat % 3:] + kinds[:repeat % 3]
                for kind in order:
                    outcome = solve(operator, rhs, goal, budget, updates,
                                    driver if kind != "stock" else None, adaptive=kind == "short")
                    records[kind].append(outcome)
                    print(f"  {repeat + 1} {kind}: k={outcome['iteration']}, "
                          f"time={outcome['seconds']:.6f}s, eps={outcome['selection_seconds']:.6f}s, "
                          f"direct R={outcome['r']:.12g}, G={outcome['g']:.12g}", flush=True)
            measurements[name][str(goal)] = records
            destination.write_text(json.dumps(measurements, indent=2), encoding="utf-8")
            medians = {kind: median(x["seconds"] for x in records[kind]) for kind in kinds}
            print(f"  median short / stock = {medians['short'] / medians['stock']:.4f}; "
                  f"short / matched = {medians['short'] / medians['lsmr']:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--matrix", choices=CASES, action="append")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("The number of repeats must be positive")
    filename = "fused_short_pilot.json" if args.pilot else "short_recurrence_runtime.json"
    main(args.repeats, args.matrix or CASES, EXPERIMENT / "results" / filename)

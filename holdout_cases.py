"""Fixed matrix list and evaluation settings for the expanded experiment."""

PUBLIC_CASES = (
    ("linear programming", "LPnetlib", "lp_sc205"),
    ("linear programming", "LPnetlib", "lp_ship04l"),
    ("linear programming", "LPnetlib", "lp_fit2p"),
    ("linear programming", "LPnetlib", "lp_ken_11"),
    ("linear programming", "LPnetlib", "lp_maros"),
    ("rectangular least squares", "HB", "well1033"),
    ("rectangular least squares", "HB", "well1850"),
    ("rectangular least squares", "HB", "illc1033"),
    ("rectangular least squares", "HB", "illc1850"),
    ("structures and thermal", "HB", "bcsstk14"),
    ("structures and thermal", "HB", "bcsstk17"),
    ("structures and thermal", "HB", "bcsstk27"),
    ("structures and thermal", "Schmid", "thermal1"),
    ("flow and PDE", "HB", "orsirr_1"),
    ("flow and PDE", "HB", "sherman3"),
    ("flow and PDE", "Simon", "raefsky1"),
    ("circuit", "Hamm", "add20"),
    ("circuit", "Hamm", "add32"),
    ("circuit", "Bomhof", "circuit_1"),
    ("circuit", "Bomhof", "circuit_2"),
)

SYNTHETIC_CASES = (
    ("synthetic spectrum", "diagonal_log_2", 501),
    ("synthetic spectrum", "diagonal_log_4", 502),
    ("synthetic spectrum", "diagonal_cluster_2", 503),
    ("synthetic spectrum", "diagonal_cluster_4", 504),
    ("synthetic PDE", "poisson_isotropic", 505),
    ("synthetic PDE", "poisson_anisotropic", 506),
    ("synthetic tall sparse", "tall_low_noise", 507),
    ("synthetic tall sparse", "tall_high_noise", 508),
)

DROP_FRACTIONS = (0.50, 0.90, 0.99)
TRACE_BUDGET = 2000
REFERENCE_BUDGET = 6000
REPEATS = 7
MIN_TIME_GAIN = 0.02

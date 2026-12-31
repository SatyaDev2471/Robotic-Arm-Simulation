"""
robot.py — Mathematical Engine for the 2D Two-Link Robotic Arm Simulator.

This file contains all Linear Algebra calculations used in Project 8:
"Robotic Motion and Position Control System".

Every function is kept small, simple, and well-commented so a second-year
engineering student can read and explain it easily during a faculty review.

Syllabus Module Coverage:
    Module 1  : Scalars and 2D vectors
    Module 2  : Vector spaces, standard basis vectors, vector addition
    Module 3  : Rotation matrices, matrix multiplication, determinant, inverse
    Module 4  : Homogeneous coordinates, scaling, Jacobian rank & nullity
    Module 5  : Solving 2x2 linear systems (differential kinematics)
    Module 6  : Eigenvalues & eigenvectors of J @ J.T (manipulability ellipse)
    Module 7  : Theory of Equations I (Vieta's formulas & discriminant)
    Module 8  : Theory of Equations II (quadratic z^2 - 2cz + 1 = 0)
    Module 9  : Reciprocal equations (z2 = 1/z1 -> two elbow solutions)
    Module 10 : Singular Value Decomposition (SVD) of the Jacobian
"""

import math
import numpy as np

# Default values specified in the project requirements
DEFAULT_PARAMS = {
    "l1": 100.0,       # First arm segment length (units)
    "l2": 80.0,        # Second arm segment length (units)
    "theta1": 45.0,    # Shoulder joint angle (degrees)
    "theta2": 30.0,    # Relative elbow joint angle (degrees)
    "target_x": 110.0, # Default reachable target X coordinate
    "target_y": 110.0, # Default reachable target Y coordinate
}

# Small tolerance used for floating-point comparisons (boundary checks, singularities)
EPS = 1e-9
SINGULAR_TOL = 1e-6


# ---------------------------------------------------------------------------
# Helper / Validation Functions
# ---------------------------------------------------------------------------

def clean_float(value, decimals=4):
    """Round a float nicely and turn -0.0 into 0.0 for clean display."""
    val = float(value)
    if abs(val) < 1e-12:
        return 0.0
    rounded = round(val, decimals)
    return 0.0 if rounded == 0.0 else rounded


def validate_number(value, name):
    """Convert value to a finite float or raise ValueError with a clear message."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a valid number.")
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a valid number.")
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number (not NaN or infinity).")
    return num


def validate_arm_lengths(l1, l2):
    """Validate that both robotic arm segment lengths are positive finite numbers."""
    l1 = validate_number(l1, "First arm length (L1)")
    l2 = validate_number(l2, "Second arm length (L2)")
    if l1 <= 0:
        raise ValueError("First arm length (L1) must be greater than 0.")
    if l2 <= 0:
        raise ValueError("Second arm length (L2) must be greater than 0.")
    return l1, l2


def deg_to_rad(degrees):
    """Convert an angle from degrees to radians."""
    return math.radians(degrees)


def rad_to_deg(radians):
    """Convert an angle from radians to degrees."""
    return math.degrees(radians)


def normalize_angle_deg(degrees):
    """Wrap any angle in degrees into the range [-180, 180]."""
    angle = (degrees + 180.0) % 360.0 - 180.0
    if abs(angle + 180.0) < 1e-9:
        return 180.0
    return clean_float(angle, 4)


def matrix_to_list(mat, decimals=4):
    """Convert a NumPy 2D matrix into a plain nested Python list for JSON."""
    return [[clean_float(cell, decimals) for cell in row] for row in mat]


def vector_to_list(vec, decimals=4):
    """Convert a NumPy 1D vector into a plain Python list for JSON."""
    return [clean_float(val, decimals) for val in vec]


# ---------------------------------------------------------------------------
# Module 3: 2D Rotation Matrix
# ---------------------------------------------------------------------------

def rotation_matrix(angle_deg):
    """
    Create the standard 2x2 counter-clockwise rotation matrix R(theta):

        R(theta) = [ cos(theta)  -sin(theta) ]
                   [ sin(theta)   cos(theta) ]

    Multiplying a 2D vector by R(theta) rotates it by 'angle_deg' degrees
    without changing its length.
    """
    theta = deg_to_rad(angle_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    return np.array([
        [c, -s],
        [s,  c],
    ], dtype=float)


# ---------------------------------------------------------------------------
# Forward Kinematics (Modules 1, 2, 3)
# ---------------------------------------------------------------------------

def forward_kinematics(l1, l2, theta1_deg, theta2_deg):
    """
    Compute the elbow and end-effector positions from joint angles and lengths.

    Formulas:
        x1 = L1 * cos(theta1)
        y1 = L1 * sin(theta1)

        x2 = x1 + L2 * cos(theta1 + theta2)
        y2 = y1 + L2 * sin(theta1 + theta2)

    Where theta1 is the shoulder angle from the +X axis, and theta2 is the
    relative elbow angle measured from the first arm segment.
    """
    l1, l2 = validate_arm_lengths(l1, l2)
    theta1_deg = validate_number(theta1_deg, "Shoulder angle (theta1)")
    theta2_deg = validate_number(theta2_deg, "Elbow angle (theta2)")

    t1 = deg_to_rad(theta1_deg)
    t2 = deg_to_rad(theta2_deg)
    t_total = t1 + t2
    theta_total_deg = theta1_deg + theta2_deg

    # Build rotation matrices (Module 3)
    R1 = rotation_matrix(theta1_deg)
    R2 = rotation_matrix(theta2_deg)
    R_total = R1 @ R2               # Combined rotation = R(theta1 + theta2)
    R1_inv = R1.T                   # Inverse of an orthogonal rotation matrix equals its transpose

    # Base vectors along the +X axis before rotation (Module 1)
    link1_base = np.array([l1, 0.0], dtype=float)
    link2_base = np.array([l2, 0.0], dtype=float)

    # Rotate each link vector into the world coordinate frame
    v1 = R1 @ link1_base            # Elbow position relative to base (0, 0)
    v2 = R_total @ link2_base       # Second link vector relative to elbow
    end_vec = v1 + v2               # Vector addition: end effector = v1 + v2 (Module 2)

    x1, y1 = float(v1[0]), float(v1[1])
    x2, y2 = float(end_vec[0]), float(end_vec[1])

    # Transform end-effector world position back into the shoulder's local frame (Module 3)
    p_local = R1_inv @ end_vec

    # Step-by-step plain-English calculation lines for the UI
    steps = [
        {
            "title": "Given Values",
            "highlight": "none",
            "lines": [
                f"L1 = {clean_float(l1, 2)} units,  L2 = {clean_float(l2, 2)} units",
                f"theta1 (shoulder) = {clean_float(theta1_deg, 2)}°  ({clean_float(t1, 4)} rad)",
                f"theta2 (elbow)    = {clean_float(theta2_deg, 2)}°  ({clean_float(t2, 4)} rad)",
                f"theta1 + theta2   = {clean_float(theta_total_deg, 2)}°  ({clean_float(t_total, 4)} rad)",
            ],
        },
        {
            "title": "Step 1: Calculate Elbow Position (x1, y1)",
            "highlight": "link1",
            "lines": [
                f"x1 = {clean_float(l1, 2)} × cos({clean_float(theta1_deg, 2)}°) = {clean_float(l1, 2)} × {clean_float(math.cos(t1), 4)} = {clean_float(x1, 2)}",
                f"y1 = {clean_float(l1, 2)} × sin({clean_float(theta1_deg, 2)}°) = {clean_float(l1, 2)} × {clean_float(math.sin(t1), 4)} = {clean_float(y1, 2)}",
                f"Elbow position = ({clean_float(x1, 2)}, {clean_float(y1, 2)})",
            ],
        },
        {
            "title": "Step 2: Calculate End-Effector Position (x2, y2)",
            "highlight": "link2",
            "lines": [
                f"x2 = {clean_float(x1, 2)} + {clean_float(l2, 2)} × cos({clean_float(theta_total_deg, 2)}°) = {clean_float(x1, 2)} + {clean_float(v2[0], 2)} = {clean_float(x2, 2)}",
                f"y2 = {clean_float(y1, 2)} + {clean_float(l2, 2)} × sin({clean_float(theta_total_deg, 2)}°) = {clean_float(y1, 2)} + {clean_float(v2[1], 2)} = {clean_float(y2, 2)}",
                f"End-effector position = ({clean_float(x2, 2)}, {clean_float(y2, 2)})",
            ],
        },
        {
            "title": "Step 3: Verify Link Lengths (Vector Magnitudes)",
            "highlight": "all",
            "lines": [
                f"|v1| = sqrt({clean_float(x1, 2)}² + {clean_float(y1, 2)}²) = {clean_float(np.linalg.norm(v1), 2)} units (matches L1)",
                f"|v2| = sqrt({clean_float(v2[0], 2)}² + {clean_float(v2[1], 2)}²) = {clean_float(np.linalg.norm(v2), 2)} units (matches L2)",
            ],
        },
    ]

    return {
        "l1": clean_float(l1, 4),
        "l2": clean_float(l2, 4),
        "theta1": clean_float(theta1_deg, 4),
        "theta2": clean_float(theta2_deg, 4),
        "theta_total": clean_float(theta_total_deg, 4),
        "base": {"x": 0.0, "y": 0.0},
        "elbow": {"x": clean_float(x1, 4), "y": clean_float(y1, 4)},
        "end_effector": {"x": clean_float(x2, 4), "y": clean_float(y2, 4)},
        "max_reach": clean_float(l1 + l2, 4),
        "min_reach": clean_float(abs(l1 - l2), 4),
        "distance_from_origin": clean_float(np.linalg.norm(end_vec), 4),
        "vectors": {
            "v1": vector_to_list(v1, 3),
            "v2": vector_to_list(v2, 3),
            "end": vector_to_list(end_vec, 3),
            "v1_length": clean_float(np.linalg.norm(v1), 3),
            "v2_length": clean_float(np.linalg.norm(v2), 3),
            "end_length": clean_float(np.linalg.norm(end_vec), 3),
        },
        "matrices": {
            "R1": matrix_to_list(R1, 4),
            "R2": matrix_to_list(R2, 4),
            "R_total": matrix_to_list(R_total, 4),
            "R1_inv": matrix_to_list(R1_inv, 4),
            "det_R1": clean_float(np.linalg.det(R1), 4),
            "det_R2": clean_float(np.linalg.det(R2), 4),
            "det_R_total": clean_float(np.linalg.det(R_total), 4),
            "local_frame_end": vector_to_list(p_local, 3),
        },
        "steps": steps,
    }


# ---------------------------------------------------------------------------
# Reachability Check
# ---------------------------------------------------------------------------

def check_reachability(l1, l2, target_x, target_y):
    """
    Check whether a target point (target_x, target_y) lies inside the arm's
    reachable ring (annulus):

        |L1 - L2| <= distance <= L1 + L2
    """
    l1, l2 = validate_arm_lengths(l1, l2)
    target_x = validate_number(target_x, "Target X")
    target_y = validate_number(target_y, "Target Y")

    distance = math.hypot(target_x, target_y)
    max_reach = l1 + l2
    min_reach = abs(l1 - l2)

    if distance > max_reach + EPS:
        diff = distance - max_reach
        status = "too_far"
        reachable = False
        message = (
            f"Unreachable (too far): target is {clean_float(distance, 2)} units away, "
            f"which exceeds the maximum reach of {clean_float(max_reach, 2)} units "
            f"by {clean_float(diff, 2)} units."
        )
        scale = max_reach / distance
        closest = {"x": clean_float(target_x * scale, 2), "y": clean_float(target_y * scale, 2)}
    elif distance < min_reach - EPS:
        diff = min_reach - distance
        status = "too_close"
        reachable = False
        message = (
            f"Unreachable (too close): target is {clean_float(distance, 2)} units away, "
            f"which is inside the minimum reach of {clean_float(min_reach, 2)} units "
            f"by {clean_float(diff, 2)} units."
        )
        if distance > EPS:
            scale = min_reach / distance
            closest = {"x": clean_float(target_x * scale, 2), "y": clean_float(target_y * scale, 2)}
        else:
            closest = {"x": clean_float(min_reach, 2), "y": 0.0}
    else:
        status = "reachable"
        reachable = True
        if abs(distance - max_reach) <= 1e-6:
            message = "Reachable (on outer boundary — arm will be fully stretched and singular)."
        elif abs(distance - min_reach) <= 1e-6:
            if min_reach <= EPS:
                message = "Reachable at the origin (L1 = L2 — infinitely many shoulder angles work with elbow at 180°)."
            else:
                message = "Reachable (on inner boundary — arm will be folded back and singular)."
        else:
            message = "Reachable — two elbow configurations (Elbow Up and Elbow Down) exist."
        closest = {"x": clean_float(target_x, 2), "y": clean_float(target_y, 2)}

    return {
        "reachable": reachable,
        "status": status,
        "distance": clean_float(distance, 4),
        "max_reach": clean_float(max_reach, 4),
        "min_reach": clean_float(min_reach, 4),
        "message": message,
        "closest_point": closest,
    }


# ---------------------------------------------------------------------------
# Inverse Kinematics + Modules 7, 8, 9 (Quadratic & Reciprocal Equations)
# ---------------------------------------------------------------------------

def analyze_elbow_equation(c_raw):
    """
    Modules 7, 8, and 9:
    From the cosine rule we obtain:
        cos(theta2) = c

    Let z = cos(theta2) + i * sin(theta2). Then 1/z = cos(theta2) - i * sin(theta2),
    so z + 1/z = 2c. Multiplying by z gives the palindromic quadratic equation:

        z^2 - 2c*z + 1 = 0

    Because its coefficients [1, -2c, 1] read the same forward and backward,
    it is a Type I reciprocal equation: if z1 is a root, then z2 = 1/z1 is too.
    """
    a = 1.0
    b = -2.0 * c_raw
    d = 1.0
    discriminant = b * b - 4.0 * a * d   # = 4 * (c^2 - 1)

    # Solve using complex square root so unreachable cases (|c| > 1) are handled cleanly
    if discriminant >= 0:
        sqrt_disc = math.sqrt(discriminant)
        z1 = complex((-b + sqrt_disc) / 2.0, 0.0)
        z2 = complex((-b - sqrt_disc) / 2.0, 0.0)
        root_type = "Repeated real root (boundary/singular)" if abs(discriminant) <= 1e-8 else "Two distinct real roots (not on unit circle — unreachable!)"
    else:
        sqrt_abs = math.sqrt(-discriminant)
        z1 = complex(-b / 2.0,  sqrt_abs / 2.0)
        z2 = complex(-b / 2.0, -sqrt_abs / 2.0)
        root_type = "Two complex conjugate roots on the unit circle (2 elbow solutions)"

    root_sum = z1 + z2
    root_product = z1 * z2
    inv_z1 = (1.0 / z1) if abs(z1) > EPS else complex(0.0, 0.0)

    def fmt_complex(z):
        re = clean_float(z.real, 4)
        im = clean_float(z.imag, 4)
        if abs(im) < 1e-6:
            return f"{re}"
        sign = "+" if im >= 0 else "-"
        return f"{re} {sign} {abs(im)}i"

    theta_from_z1 = rad_to_deg(math.atan2(z1.imag, z1.real))
    theta_from_z2 = rad_to_deg(math.atan2(z2.imag, z2.real))

    return {
        "c": clean_float(c_raw, 4),
        "coefficients": [a, clean_float(b, 4), d],
        "equation": f"z² - ({clean_float(2 * c_raw, 4)})z + 1 = 0",
        "discriminant": clean_float(discriminant, 4),
        "root_type": root_type,
        "z1": {"real": clean_float(z1.real, 4), "imag": clean_float(z1.imag, 4), "text": fmt_complex(z1), "magnitude": clean_float(abs(z1), 4)},
        "z2": {"real": clean_float(z2.real, 4), "imag": clean_float(z2.imag, 4), "text": fmt_complex(z2), "magnitude": clean_float(abs(z2), 4)},
        "vieta": {
            "sum_of_roots": fmt_complex(root_sum),
            "expected_sum": clean_float(-b / a, 4),
            "product_of_roots": fmt_complex(root_product),
            "expected_product": clean_float(d / a, 4),
        },
        "reciprocal": {
            "one_over_z1": fmt_complex(inv_z1),
            "matches_z2": abs(inv_z1 - z2) < 1e-6,
            "is_palindromic": True,
            "theta2_from_z1": clean_float(theta_from_z1, 2) if abs(abs(z1) - 1.0) < 1e-4 else None,
            "theta2_from_z2": clean_float(theta_from_z2, 2) if abs(abs(z2) - 1.0) < 1e-4 else None,
        },
        "derivation_steps": [
            f"1. From the cosine rule: cos(theta2) = {clean_float(c_raw, 4)}",
            "2. Let z = cos(theta2) + i·sin(theta2) be a complex number on the unit circle.",
            "3. Its reciprocal is 1/z = cos(theta2) - i·sin(theta2).",
            f"4. Adding them gives z + 1/z = 2·cos(theta2) = {clean_float(2 * c_raw, 4)}.",
            f"5. Multiply both sides by z: z² - ({clean_float(2 * c_raw, 4)})z + 1 = 0.",
        ],
    }


def inverse_kinematics(l1, l2, target_x, target_y):
    """
    Solve the 2-link arm angles needed to reach (target_x, target_y) using the
    analytical cosine-rule method.

    Formulas:
        c = (x^2 + y^2 - L1^2 - L2^2) / (2 * L1 * L2)
        theta2 = ± arccos(c)
        theta1 = atan2(y, x) - atan2(L2 * sin(theta2), L1 + L2 * cos(theta2))
    """
    l1, l2 = validate_arm_lengths(l1, l2)
    target_x = validate_number(target_x, "Target X")
    target_y = validate_number(target_y, "Target Y")

    reach = check_reachability(l1, l2, target_x, target_y)

    # Cosine-rule value before clamping (kept raw so Module 7-9 can inspect |c| > 1)
    c_raw = (target_x ** 2 + target_y ** 2 - l1 ** 2 - l2 ** 2) / (2.0 * l1 * l2)
    elbow_eq = analyze_elbow_equation(c_raw)

    if not reach["reachable"]:
        return {
            "target": {"x": clean_float(target_x, 4), "y": clean_float(target_y, 4)},
            "reachability": reach,
            "c": clean_float(c_raw, 4),
            "infinite_solutions": False,
            "solutions": {},
            "elbow_equation": elbow_eq,
            "steps": [
                {
                    "title": "Reachability Check Failed",
                    "lines": [
                        f"Distance = sqrt({clean_float(target_x, 2)}² + {clean_float(target_y, 2)}²) = {clean_float(reach['distance'], 2)} units",
                        f"Allowed range = [{clean_float(reach['min_reach'], 2)}, {clean_float(reach['max_reach'], 2)}] units",
                        f"c = {clean_float(c_raw, 4)} (outside [-1, 1], so arccos(c) has no real angle!)",
                        reach["message"],
                    ],
                }
            ],
        }

    # Special case: Equal arm lengths targeting the origin (0, 0)
    distance = math.hypot(target_x, target_y)
    if distance <= EPS and abs(l1 - l2) <= EPS:
        fk_sample = forward_kinematics(l1, l2, 0.0, 180.0)
        return {
            "target": {"x": 0.0, "y": 0.0},
            "reachability": reach,
            "c": -1.0,
            "infinite_solutions": True,
            "solutions": {
                "elbow_down": {
                    "label": "Any shoulder angle (showing 0°)",
                    "theta1": 0.0,
                    "theta2": 180.0,
                    "elbow": fk_sample["elbow"],
                    "end_effector": fk_sample["end_effector"],
                },
                "elbow_up": {
                    "label": "Alternate example (showing 90°)",
                    "theta1": 90.0,
                    "theta2": 180.0,
                    "elbow": forward_kinematics(l1, l2, 90.0, 180.0)["elbow"],
                    "end_effector": {"x": 0.0, "y": 0.0},
                },
            },
            "elbow_equation": elbow_eq,
            "steps": [
                {
                    "title": "Special Case: Equal Links at the Origin",
                    "lines": [
                        f"L1 = L2 = {clean_float(l1, 2)} units and target is (0, 0).",
                        "Folding the elbow completely back (theta2 = 180°) returns the gripper to (0, 0).",
                        "Any shoulder angle theta1 works — infinitely many solutions exist!",
                    ],
                }
            ],
        }

    # Clamp c safely inside [-1, 1] to prevent domain errors from tiny float rounding
    c_clamped = max(-1.0, min(1.0, c_raw))
    theta2_pos = math.acos(c_clamped)   # +arccos(c) -> Elbow bends counter-clockwise ("Elbow Down")
    theta2_neg = -theta2_pos            # -arccos(c) -> Elbow bends clockwise ("Elbow Up")

    def solve_for_theta2(t2_rad, label):
        t1_rad = math.atan2(target_y, target_x) - math.atan2(
            l2 * math.sin(t2_rad),
            l1 + l2 * math.cos(t2_rad),
        )
        t1_deg = normalize_angle_deg(rad_to_deg(t1_rad))
        t2_deg = normalize_angle_deg(rad_to_deg(t2_rad))
        fk_check = forward_kinematics(l1, l2, t1_deg, t2_deg)
        return {
            "label": label,
            "theta1": t1_deg,
            "theta2": t2_deg,
            "elbow": fk_check["elbow"],
            "end_effector": fk_check["end_effector"],
        }

    sol_down = solve_for_theta2(theta2_pos, "Elbow Down (+arccos)")
    sol_up = solve_for_theta2(theta2_neg, "Elbow Up (-arccos)")

    same_solution = abs(theta2_pos) < 1e-6 or abs(abs(theta2_pos) - math.pi) < 1e-6

    steps = [
        {
            "title": "Step 1: Compute Cosine-Rule Value (c)",
            "lines": [
                f"c = ({clean_float(target_x, 2)}² + {clean_float(target_y, 2)}² - {clean_float(l1, 2)}² - {clean_float(l2, 2)}²) / (2 × {clean_float(l1, 2)} × {clean_float(l2, 2)})",
                f"c = {clean_float(c_clamped, 4)}",
            ],
        },
        {
            "title": "Step 2: Calculate Two Elbow Angles (theta2)",
            "lines": [
                f"Elbow Down: theta2 = +arccos({clean_float(c_clamped, 4)}) = {sol_down['theta2']}°",
                f"Elbow Up:   theta2 = -arccos({clean_float(c_clamped, 4)}) = {sol_up['theta2']}°",
            ],
        },
        {
            "title": "Step 3: Calculate Corresponding Shoulder Angles (theta1)",
            "lines": [
                f"theta1 = atan2(y, x) - atan2(L2·sin(theta2), L1 + L2·cos(theta2))",
                f"Elbow Down -> theta1 = {sol_down['theta1']}°, theta2 = {sol_down['theta2']}°",
                f"Elbow Up   -> theta1 = {sol_up['theta1']}°, theta2 = {sol_up['theta2']}°",
            ],
        },
    ]

    return {
        "target": {"x": clean_float(target_x, 4), "y": clean_float(target_y, 4)},
        "reachability": reach,
        "c": clean_float(c_clamped, 4),
        "c_raw": clean_float(c_raw, 4),
        "infinite_solutions": False,
        "single_boundary_solution": same_solution,
        "solutions": {
            "elbow_down": sol_down,
            "elbow_up": sol_up,
        },
        "elbow_equation": elbow_eq,
        "steps": steps,
    }


# ---------------------------------------------------------------------------
# Jacobian & Advanced Modules (Modules 4, 5, 6, 10)
# ---------------------------------------------------------------------------

def jacobian_matrix(l1, l2, theta1_deg, theta2_deg):
    """
    Compute the 2x2 Jacobian matrix J mapping small joint angle changes
    [dtheta1, dtheta2] (in radians) to small end-effector changes [dx, dy]:

        J = [ -L1*sin(t1) - L2*sin(t1+t2) ,  -L2*sin(t1+t2) ]
            [  L1*cos(t1) + L2*cos(t1+t2) ,   L2*cos(t1+t2) ]

    Useful identity: det(J) = L1 * L2 * sin(theta2).
    """
    t1 = deg_to_rad(theta1_deg)
    t_total = deg_to_rad(theta1_deg + theta2_deg)

    j11 = -l1 * math.sin(t1) - l2 * math.sin(t_total)
    j12 = -l2 * math.sin(t_total)
    j21 = l1 * math.cos(t1) + l2 * math.cos(t_total)
    j22 = l2 * math.cos(t_total)

    return np.array([
        [j11, j12],
        [j21, j22],
    ], dtype=float)


def homogeneous_transforms(l1, l2, theta1_deg, theta2_deg):
    """
    Module 4: Represent rotations and link translations using 3x3 homogeneous
    coordinate matrices so everything combines via matrix multiplication:

        T_end = T_rot1 @ T_trans1 @ T_rot2 @ T_trans2
    """
    t1 = deg_to_rad(theta1_deg)
    t2 = deg_to_rad(theta2_deg)

    T_rot1 = np.array([
        [math.cos(t1), -math.sin(t1), 0.0],
        [math.sin(t1),  math.cos(t1), 0.0],
        [0.0,           0.0,          1.0],
    ])
    T_trans1 = np.array([
        [1.0, 0.0, l1],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    T_rot2 = np.array([
        [math.cos(t2), -math.sin(t2), 0.0],
        [math.sin(t2),  math.cos(t2), 0.0],
        [0.0,           0.0,          1.0],
    ])
    T_trans2 = np.array([
        [1.0, 0.0, l2],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    T_elbow = T_rot1 @ T_trans1
    T_end = T_elbow @ T_rot2 @ T_trans2

    # Scaling example: doubling/scaling link lengths with scale factor k = 1.25
    scale_k = 1.25
    scale_mat = np.array([[scale_k, 0.0], [0.0, scale_k]])
    scaled_end = scale_mat @ np.array([T_end[0, 2], T_end[1, 2]])

    return {
        "T_elbow": matrix_to_list(T_elbow, 3),
        "T_end": matrix_to_list(T_end, 3),
        "end_from_homogeneous": [clean_float(T_end[0, 2], 3), clean_float(T_end[1, 2], 3)],
        "scale_factor": scale_k,
        "scaled_end": vector_to_list(scaled_end, 2),
    }


def solve_differential_step(l1, l2, theta1_deg, theta2_deg, dx=5.0, dy=5.0):
    """
    Module 5: Solve the 2x2 linear system J * dtheta = dp for small joint
    angle corrections when the Jacobian is nonsingular.
    """
    l1, l2 = validate_arm_lengths(l1, l2)
    theta1_deg = validate_number(theta1_deg, "Shoulder angle")
    theta2_deg = validate_number(theta2_deg, "Elbow angle")
    dx = validate_number(dx, "dx")
    dy = validate_number(dy, "dy")

    J = jacobian_matrix(l1, l2, theta1_deg, theta2_deg)
    det_J = float(np.linalg.det(J))
    dp = np.array([dx, dy], dtype=float)

    if abs(det_J) < SINGULAR_TOL * max(l1 * l2, 1.0):
        return {
            "solvable": False,
            "is_singular": True,
            "dx": clean_float(dx, 3),
            "dy": clean_float(dy, 3),
            "det_J": clean_float(det_J, 4),
            "dtheta1_rad": None,
            "dtheta2_rad": None,
            "dtheta1_deg": None,
            "dtheta2_deg": None,
            "message": (
                "The arm is at a SINGULAR position (det(J) ≈ 0), so the 2×2 linear system "
                "cannot be solved uniquely. Try bending the elbow away from 0° or 180°."
            ),
        }

    dtheta = np.linalg.solve(J, dp)
    return {
        "solvable": True,
        "is_singular": False,
        "dx": clean_float(dx, 3),
        "dy": clean_float(dy, 3),
        "det_J": clean_float(det_J, 4),
        "dtheta1_rad": clean_float(dtheta[0], 5),
        "dtheta2_rad": clean_float(dtheta[1], 5),
        "dtheta1_deg": clean_float(rad_to_deg(dtheta[0]), 3),
        "dtheta2_deg": clean_float(rad_to_deg(dtheta[1]), 3),
        "message": (
            f"To nudge the gripper by ({clean_float(dx, 2)}, {clean_float(dy, 2)}) units, "
            f"rotate shoulder by {clean_float(rad_to_deg(dtheta[0]), 2)}° and "
            f"elbow by {clean_float(rad_to_deg(dtheta[1]), 2)}°."
        ),
    }


def analyze_jacobian_and_svd(l1, l2, theta1_deg, theta2_deg, dx=5.0, dy=5.0):
    """
    Combine Modules 4, 5, 6, and 10 using the robotic arm's 2x2 Jacobian J.
    """
    J = jacobian_matrix(l1, l2, theta1_deg, theta2_deg)
    det_J = float(np.linalg.det(J))

    # Module 10: Singular Value Decomposition (SVD)
    U, S, Vt = np.linalg.svd(J)
    sigma1 = float(S[0])
    sigma2 = float(S[1])

    # Numerical rank & nullity (Module 4)
    # Use relative tolerance scaled to the largest singular value
    rank_tol = SINGULAR_TOL * max(sigma1, 1.0)
    rank = int(np.sum(S > rank_tol))
    nullity = 2 - rank
    is_singular = rank < 2

    # Module 6: Eigenvalues and eigenvectors of M = J @ J.T
    M = J @ J.T
    eigvals, eigvecs = np.linalg.eigh(M)
    # Sort descending so index 0 is the easiest movement direction
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    v_major = eigvecs[:, 0]
    v_minor = eigvecs[:, 1]
    major_radius = math.sqrt(float(eigvals[0]))
    minor_radius = math.sqrt(float(eigvals[1]))

    # Ratio sigma2/sigma1 in [0, 1] makes an intuitive capability indicator
    isotropy = (sigma2 / sigma1) if sigma1 > EPS else 0.0
    condition_number = (sigma1 / sigma2) if sigma2 > rank_tol else None
    manipulability = abs(det_J)

    if is_singular:
        capability_status = "singular"
        capability_label = "Singular (Restricted)"
        capability_explanation = (
            "The arm is fully stretched or folded back. It cannot move along the arm's "
            "length right now — one movement direction is lost."
        )
    elif isotropy < 0.25:
        capability_status = "near_singular"
        capability_label = "Low Maneuverability (Near Singular)"
        capability_explanation = (
            "The arm is close to straight or folded. Moving perpendicular to the arm is easy, "
            "but moving along the arm requires very large joint rotations."
        )
    else:
        capability_status = "healthy"
        capability_label = "Good Maneuverability"
        capability_explanation = (
            "The arm has full rank (2) and can move smoothly in every 2D direction "
            "with reasonable joint speeds."
        )

    # Differential linear system (Module 5)
    diff_step = solve_differential_step(l1, l2, theta1_deg, theta2_deg, dx, dy)

    return {
        "J": matrix_to_list(J, 3),
        "det_J": clean_float(det_J, 3),
        "rank": rank,
        "nullity": nullity,
        "is_singular": is_singular,
        "homogeneous": homogeneous_transforms(l1, l2, theta1_deg, theta2_deg),
        "differential": diff_step,
        "eigen": {
            "JJT": matrix_to_list(M, 2),
            "lambda1": clean_float(eigvals[0], 2),
            "lambda2": clean_float(eigvals[1], 2),
            "v1": vector_to_list(v_major, 4),
            "v2": vector_to_list(v_minor, 4),
            "major_radius": clean_float(major_radius, 2),
            "minor_radius": clean_float(minor_radius, 2),
            "angle_deg": clean_float(rad_to_deg(math.atan2(v_major[1], v_major[0])), 2),
        },
        "svd": {
            "U": matrix_to_list(U, 3),
            "S": [clean_float(sigma1, 3), clean_float(sigma2, 3)],
            "Vt": matrix_to_list(Vt, 3),
            "sigma1": clean_float(sigma1, 3),
            "sigma2": clean_float(sigma2, 3),
            "condition_number": clean_float(condition_number, 3) if condition_number is not None else "∞ (Singular)",
            "isotropy_percent": clean_float(isotropy * 100.0, 1),
            "manipulability": clean_float(manipulability, 2),
            "capability_status": capability_status,
            "capability_label": capability_label,
            "capability_explanation": capability_explanation,
        },
    }


# ---------------------------------------------------------------------------
# Full State Analysis (single call for the dashboard)
# ---------------------------------------------------------------------------

def analyze_robot_state(l1, l2, theta1_deg, theta2_deg, target_x=None, target_y=None, dx=5.0, dy=5.0):
    """
    Compute everything needed by the frontend dashboard for the current arm
    configuration and optional target coordinate.
    """
    fk = forward_kinematics(l1, l2, theta1_deg, theta2_deg)
    adv = analyze_jacobian_and_svd(fk["l1"], fk["l2"], fk["theta1"], fk["theta2"], dx, dy)

    result = {
        "forward": fk,
        "advanced": adv,
    }

    if target_x is not None and target_y is not None:
        target_x = validate_number(target_x, "Target X")
        target_y = validate_number(target_y, "Target Y")
        reach = check_reachability(fk["l1"], fk["l2"], target_x, target_y)
        ik = inverse_kinematics(fk["l1"], fk["l2"], target_x, target_y)
        pos_error = math.hypot(
            target_x - fk["end_effector"]["x"],
            target_y - fk["end_effector"]["y"],
        )
        result["target"] = {
            "x": clean_float(target_x, 4),
            "y": clean_float(target_y, 4),
            "position_error": clean_float(pos_error, 4),
            "reachability": reach,
            "inverse": ik,
        }

    return result

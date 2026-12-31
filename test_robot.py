"""
test_robot.py — Automated Mathematical Verification & API Tests for RobotLab.

Covers all 15 required test cases plus Flask API endpoint checks.
Run from the RobotLab folder:
    python -m unittest test_robot.py -v
"""

import math
import unittest
import numpy as np

import robot
import app as flask_app


class TestRoboticArmMath(unittest.TestCase):
    """Verify forward kinematics, inverse kinematics, matrices, and all 10 modules."""

    def test_01_horizontal_arm_position(self):
        """Straight horizontal arm: theta1 = 0°, theta2 = 0°."""
        fk = robot.forward_kinematics(100, 80, 0, 0)
        self.assertAlmostEqual(fk["elbow"]["x"], 100.0, places=4)
        self.assertAlmostEqual(fk["elbow"]["y"], 0.0, places=4)
        self.assertAlmostEqual(fk["end_effector"]["x"], 180.0, places=4)
        self.assertAlmostEqual(fk["end_effector"]["y"], 0.0, places=4)

    def test_02_vertical_arm_position(self):
        """Straight vertical arm: theta1 = 90°, theta2 = 0°."""
        fk = robot.forward_kinematics(100, 80, 90, 0)
        self.assertAlmostEqual(fk["elbow"]["x"], 0.0, places=4)
        self.assertAlmostEqual(fk["elbow"]["y"], 100.0, places=4)
        self.assertAlmostEqual(fk["end_effector"]["x"], 0.0, places=4)
        self.assertAlmostEqual(fk["end_effector"]["y"], 180.0, places=4)

    def test_03_ninety_degree_elbow_rotation(self):
        """L-shaped arm: theta1 = 0°, theta2 = 90° -> end at (100, 80)."""
        fk = robot.forward_kinematics(100, 80, 0, 90)
        self.assertAlmostEqual(fk["elbow"]["x"], 100.0, places=4)
        self.assertAlmostEqual(fk["elbow"]["y"], 0.0, places=4)
        self.assertAlmostEqual(fk["end_effector"]["x"], 100.0, places=4)
        self.assertAlmostEqual(fk["end_effector"]["y"], 80.0, places=4)

    def test_04_negative_joint_angles(self):
        """Negative angles: theta1 = -90°, theta2 = -90° -> elbow (0, -100), end (-80, -100)."""
        fk = robot.forward_kinematics(100, 80, -90, -90)
        self.assertAlmostEqual(fk["elbow"]["x"], 0.0, places=4)
        self.assertAlmostEqual(fk["elbow"]["y"], -100.0, places=4)
        self.assertAlmostEqual(fk["end_effector"]["x"], -80.0, places=4)
        self.assertAlmostEqual(fk["end_effector"]["y"], -100.0, places=4)

    def test_05_maximum_reachable_distance(self):
        """Exact outer boundary: distance = L1 + L2 = 180."""
        ik = robot.inverse_kinematics(100, 80, 180, 0)
        self.assertTrue(ik["reachability"]["reachable"])
        self.assertAlmostEqual(ik["solutions"]["elbow_down"]["theta1"], 0.0, places=3)
        self.assertAlmostEqual(ik["solutions"]["elbow_down"]["theta2"], 0.0, places=3)
        self.assertTrue(ik["single_boundary_solution"])

    def test_06_minimum_reachable_distance(self):
        """Exact inner boundary: distance = |L1 - L2| = 20."""
        ik = robot.inverse_kinematics(100, 80, 20, 0)
        self.assertTrue(ik["reachability"]["reachable"])
        self.assertAlmostEqual(abs(ik["solutions"]["elbow_down"]["theta2"]), 180.0, places=3)
        self.assertAlmostEqual(ik["solutions"]["elbow_down"]["end_effector"]["x"], 20.0, places=3)
        self.assertAlmostEqual(ik["solutions"]["elbow_down"]["end_effector"]["y"], 0.0, places=3)

    def test_07_unreachable_target(self):
        """Both too far and too close targets must be rejected cleanly."""
        too_far = robot.inverse_kinematics(100, 80, 200, 0)
        self.assertFalse(too_far["reachability"]["reachable"])
        self.assertEqual(too_far["reachability"]["status"], "too_far")
        self.assertEqual(too_far["solutions"], {})

        too_close = robot.inverse_kinematics(100, 80, 5, 0)
        self.assertFalse(too_close["reachability"]["reachable"])
        self.assertEqual(too_close["reachability"]["status"], "too_close")
        self.assertEqual(too_close["solutions"], {})

    def test_08_invalid_arm_length(self):
        """Zero and negative arm lengths must raise ValueError."""
        for bad_l1, bad_l2 in [(0, 80), (-10, 80), (100, 0), (100, -50)]:
            with self.assertRaises(ValueError):
                robot.forward_kinematics(bad_l1, bad_l2, 0, 0)

    def test_09_forward_kinematics_verification(self):
        """Verify link lengths remain exact for default angles (45°, 30°)."""
        fk = robot.forward_kinematics(100, 80, 45, 30)
        expected_x1 = 100 * math.cos(math.radians(45))
        expected_y1 = 100 * math.sin(math.radians(45))
        expected_x2 = expected_x1 + 80 * math.cos(math.radians(75))
        expected_y2 = expected_y1 + 80 * math.sin(math.radians(75))
        self.assertAlmostEqual(fk["end_effector"]["x"], expected_x2, places=3)
        self.assertAlmostEqual(fk["end_effector"]["y"], expected_y2, places=3)
        self.assertAlmostEqual(fk["vectors"]["v1_length"], 100.0, places=3)
        self.assertAlmostEqual(fk["vectors"]["v2_length"], 80.0, places=3)

    def test_10_inverse_kinematics_verification(self):
        """Round-trip check: IK(target) -> FK(angles) matches original target."""
        tx, ty = 90.0, 120.0
        ik = robot.inverse_kinematics(100, 80, tx, ty)
        self.assertTrue(ik["reachability"]["reachable"])
        for key in ("elbow_down", "elbow_up"):
            sol = ik["solutions"][key]
            fk = robot.forward_kinematics(100, 80, sol["theta1"], sol["theta2"])
            self.assertAlmostEqual(fk["end_effector"]["x"], tx, places=2)
            self.assertAlmostEqual(fk["end_effector"]["y"], ty, places=2)

    def test_11_both_elbow_configurations_and_reciprocal_roots(self):
        """Two distinct solutions exist with reciprocal quadratic roots (z1 * z2 = 1)."""
        ik = robot.inverse_kinematics(100, 80, 110, 70)
        down = ik["solutions"]["elbow_down"]
        up = ik["solutions"]["elbow_up"]
        self.assertNotAlmostEqual(down["theta2"], up["theta2"], places=2)
        self.assertAlmostEqual(down["theta2"], -up["theta2"], places=2)
        self.assertTrue(ik["elbow_equation"]["reciprocal"]["matches_z2"])
        self.assertEqual(ik["elbow_equation"]["vieta"]["expected_product"], 1.0)

    def test_12_singular_robotic_arm_positions(self):
        """At theta2 = 0° or 180°, Jacobian rank = 1, nullity = 1, SVD flags singular."""
        for angle2 in (0.0, 180.0, -180.0):
            adv = robot.analyze_jacobian_and_svd(100, 80, 35, angle2)
            self.assertTrue(adv["is_singular"])
            self.assertEqual(adv["rank"], 1)
            self.assertEqual(adv["nullity"], 1)
            self.assertFalse(adv["differential"]["solvable"])
            self.assertEqual(adv["svd"]["capability_status"], "singular")

    def test_13_matrix_multiplication_and_inverse_verification(self):
        """R(t1) @ R(t2) == R(t1 + t2), det(R) == 1, R1^-1 @ R1 == I."""
        R1 = robot.rotation_matrix(45)
        R2 = robot.rotation_matrix(30)
        R_sum = robot.rotation_matrix(75)
        self.assertTrue(np.allclose(R1 @ R2, R_sum, atol=1e-9))
        self.assertAlmostEqual(float(np.linalg.det(R1)), 1.0, places=9)
        self.assertTrue(np.allclose(R1.T @ R1, np.eye(2), atol=1e-9))

        # Verify homogeneous transform matches forward kinematics
        fk = robot.forward_kinematics(100, 80, 45, 30)
        hom = robot.homogeneous_transforms(100, 80, 45, 30)
        self.assertAlmostEqual(hom["end_from_homogeneous"][0], fk["end_effector"]["x"], places=2)
        self.assertAlmostEqual(hom["end_from_homogeneous"][1], fk["end_effector"]["y"], places=2)

    def test_14_invalid_numerical_inputs(self):
        """NaN, Infinity, strings, booleans, and None must raise ValueError."""
        for bad in (float("nan"), float("inf"), float("-inf"), "abc", None, True):
            with self.assertRaises(ValueError):
                robot.forward_kinematics(100, 80, bad, 0)
            with self.assertRaises(ValueError):
                robot.inverse_kinematics(100, 80, bad, 50)

    def test_15_equal_arm_lengths_at_origin(self):
        """When L1 == L2 and target is (0, 0), target is reachable with infinite solutions."""
        ik = robot.inverse_kinematics(100, 100, 0, 0)
        self.assertTrue(ik["reachability"]["reachable"])
        self.assertTrue(ik["infinite_solutions"])
        sol = ik["solutions"]["elbow_down"]
        fk = robot.forward_kinematics(100, 100, sol["theta1"], sol["theta2"])
        self.assertAlmostEqual(fk["end_effector"]["x"], 0.0, places=4)
        self.assertAlmostEqual(fk["end_effector"]["y"], 0.0, places=4)

    def test_16_differential_kinematics_and_eigen_svd_consistency(self):
        """Verify J @ dtheta ≈ dp and SVD singular values match sqrt(eigenvalues of J @ J.T)."""
        adv = robot.analyze_jacobian_and_svd(100, 80, 45, 30, dx=4.0, dy=-3.0)
        self.assertTrue(adv["differential"]["solvable"])
        J = np.array(adv["J"])
        dtheta = np.array([adv["differential"]["dtheta1_rad"], adv["differential"]["dtheta2_rad"]])
        dp = J @ dtheta
        self.assertAlmostEqual(dp[0], 4.0, places=2)
        self.assertAlmostEqual(dp[1], -3.0, places=2)
        self.assertAlmostEqual(adv["svd"]["sigma1"], adv["eigen"]["major_radius"], places=2)
        self.assertAlmostEqual(adv["svd"]["sigma2"], adv["eigen"]["minor_radius"], places=2)


class TestFlaskAPI(unittest.TestCase):
    """Verify Flask server routes return valid JSON responses."""

    def setUp(self):
        self.client = flask_app.app.test_client()

    def test_home_page_loads(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Robotic Motion and Position Control", res.data)

    def test_defaults_endpoint(self):
        res = self.client.get("/api/defaults")
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertTrue(payload["ok"])
        self.assertEqual(len(payload["demos"]), 6)

    def test_forward_endpoint(self):
        res = self.client.post("/api/forward", json={
            "l1": 100, "l2": 80, "theta1": 45, "theta2": 30,
            "target_x": 110, "target_y": 110,
        })
        self.assertEqual(res.status_code, 200)
        payload = res.get_json()
        self.assertTrue(payload["ok"])
        self.assertIn("forward", payload["data"])
        self.assertIn("advanced", payload["data"])
        self.assertIn("target", payload["data"])

    def test_inverse_endpoint_handles_bad_input(self):
        res = self.client.post("/api/inverse", json={"l1": -5, "l2": 80, "target_x": 10, "target_y": 10})
        self.assertEqual(res.status_code, 400)
        self.assertFalse(res.get_json()["ok"])


if __name__ == "__main__":
    unittest.main()

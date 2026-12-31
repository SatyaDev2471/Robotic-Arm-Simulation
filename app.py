"""
app.py — Lightweight Flask web server for RobotLab.

Connects the HTML/CSS/JavaScript frontend to the Python + NumPy mathematical
engine in robot.py using simple JSON API endpoints.

Run locally in Windows VS Code:
    python app.py
Then open:
    http://127.0.0.1:5000
"""

from flask import Flask, jsonify, render_template, request
import robot

app = Flask(__name__)

# Predefined demonstrations for easy faculty review presentations
DEMOS = [
    {
        "id": "straight",
        "name": "Demo 1: Straight Arm",
        "description": "Shoulder = 0°, Elbow = 0° — shows maximum horizontal reach (L1 + L2) and a singular position.",
        "theta1": 0,
        "theta2": 0,
        "l1": 100,
        "l2": 80,
        "target_x": 180,
        "target_y": 0,
    },
    {
        "id": "vertical",
        "name": "Demo 2: Vertical Arm",
        "description": "Shoulder = 90°, Elbow = 0° — shows maximum vertical reach straight up along the Y-axis.",
        "theta1": 90,
        "theta2": 0,
        "l1": 100,
        "l2": 80,
        "target_x": 0,
        "target_y": 180,
    },
    {
        "id": "right_angle",
        "name": "Demo 3: Right Angle",
        "description": "Shoulder = 0°, Elbow = 90° — classic L-shaped arm with high maneuverability.",
        "theta1": 0,
        "theta2": 90,
        "l1": 100,
        "l2": 80,
        "target_x": 100,
        "target_y": 80,
    },
    {
        "id": "move_to_target",
        "name": "Demo 4: Move to Target",
        "description": "Selects a reachable target at (90, 120) and moves the arm smoothly using Inverse Kinematics.",
        "l1": 100,
        "l2": 80,
        "target_x": 90,
        "target_y": 120,
        "action": "ik",
    },
    {
        "id": "unreachable",
        "name": "Demo 5: Unreachable Target",
        "description": "Places target at (190, 120) outside maximum reach (180 units) to show reachability checking.",
        "l1": 100,
        "l2": 80,
        "target_x": 190,
        "target_y": 120,
        "action": "check_only",
    },
    {
        "id": "two_solutions",
        "name": "Demo 6: Two Solutions",
        "description": "Reaches target (110, 70) with Elbow Down and Elbow Up configurations from the cosine rule.",
        "l1": 100,
        "l2": 80,
        "target_x": 110,
        "target_y": 70,
        "action": "two_solutions",
    },
]


@app.route("/")
def index():
    """Serve the main single-page RobotLab dashboard."""
    return render_template("index.html")


@app.route("/api/defaults", methods=["GET"])
def get_defaults():
    """Return default arm parameters and predefined presentation demos."""
    return jsonify({
        "ok": True,
        "defaults": robot.DEFAULT_PARAMS,
        "demos": DEMOS,
    })


@app.route("/api/forward", methods=["POST"])
def api_forward():
    """Calculate forward kinematics, matrices, reachability, and all syllabus modules."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "Please send a valid JSON request body."}), 400

    try:
        l1 = data.get("l1", robot.DEFAULT_PARAMS["l1"])
        l2 = data.get("l2", robot.DEFAULT_PARAMS["l2"])
        theta1 = data.get("theta1", robot.DEFAULT_PARAMS["theta1"])
        theta2 = data.get("theta2", robot.DEFAULT_PARAMS["theta2"])
        target_x = data.get("target_x", None)
        target_y = data.get("target_y", None)
        dx = data.get("dx", 5.0)
        dy = data.get("dy", 5.0)

        result = robot.analyze_robot_state(l1, l2, theta1, theta2, target_x, target_y, dx, dy)
        return jsonify({"ok": True, "data": result})
    except ValueError as err:
        return jsonify({"ok": False, "error": str(err)}), 400
    except Exception:
        return jsonify({"ok": False, "error": "Unexpected error while computing kinematics."}), 500


@app.route("/api/inverse", methods=["POST"])
def api_inverse():
    """Calculate inverse kinematics and reachability for a target coordinate."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "Please send a valid JSON request body."}), 400

    try:
        l1 = data.get("l1", robot.DEFAULT_PARAMS["l1"])
        l2 = data.get("l2", robot.DEFAULT_PARAMS["l2"])
        target_x = data.get("target_x")
        target_y = data.get("target_y")

        result = robot.inverse_kinematics(l1, l2, target_x, target_y)
        return jsonify({"ok": True, "data": result})
    except ValueError as err:
        return jsonify({"ok": False, "error": str(err)}), 400
    except Exception:
        return jsonify({"ok": False, "error": "Unexpected error while computing inverse kinematics."}), 500


@app.route("/api/solve-step", methods=["POST"])
def api_solve_step():
    """Solve the 2x2 Jacobian linear system J * dtheta = [dx, dy] (Module 5)."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "Please send a valid JSON request body."}), 400

    try:
        result = robot.solve_differential_step(
            data.get("l1", robot.DEFAULT_PARAMS["l1"]),
            data.get("l2", robot.DEFAULT_PARAMS["l2"]),
            data.get("theta1", robot.DEFAULT_PARAMS["theta1"]),
            data.get("theta2", robot.DEFAULT_PARAMS["theta2"]),
            data.get("dx", 5.0),
            data.get("dy", 5.0),
        )
        return jsonify({"ok": True, "data": result})
    except ValueError as err:
        return jsonify({"ok": False, "error": str(err)}), 400
    except Exception:
        return jsonify({"ok": False, "error": "Unexpected error while solving linear system."}), 500


if __name__ == "__main__":
    print("=" * 55)
    print("  RobotLab - Robotic Motion & Position Control System")
    print("  Open in browser: http://127.0.0.1:5000")
    print("  Press CTRL+C in this terminal to stop the server.")
    print("=" * 55)
    app.run(host="127.0.0.1", port=5000, debug=False)

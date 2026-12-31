# RobotLab — Robotic Motion and Position Control System

Interactive **2D two-link robotic arm simulator** built for **Linear Algebra Essentials (LAE) — Project 8**. It visually demonstrates how scalars, vectors, rotation matrices, forward & inverse kinematics, homogeneous transforms, Jacobians, linear systems, eigenvalues, reciprocal quadratic equations, and Singular Value Decomposition (SVD) control robotic motion in real time.

---

## Key Features

- **Smooth 2D Robotic Arm Simulation** — Fixed base, shoulder joint, blue first link (`L1`), orange elbow joint, cyan second link (`L2`), green two-jaw gripper, target marker, purple movement path, and shaded reachable workspace ring.
- **Interactive Controls** — Synchronized sliders and numeric inputs for shoulder angle (`θ₁`), elbow angle (`θ₂`), arm lengths (`L₁`, `L₂`), animation speed, and target coordinates (`X`, `Y`).
- **Click-to-Target Graph** — Click anywhere on the Cartesian canvas to place a target and watch the arm solve Inverse Kinematics and move smoothly toward it. Drag to pan; scroll or click `+`/`−`/`Fit` to zoom.
- **Real-Time Results Dashboard** — Live coordinates, angles, reachability badge (green/red), target distance, position error, Elbow Up/Down switcher, and SVD maneuverability gauge.
- **Live Step-by-Step Math** — Tabs for Vectors, Rotation Matrices, Forward Kinematics, Inverse Kinematics, Calculation Sheet (with segment highlighting on hover), and **Explore the Mathematics (Modules 4–10)**.
- **Beginner-Friendly Learning Mode** — 9-step **"How It Works"** guided tour plus hover tooltips beside mathematical terms.
- **6 Predefined Presentation Demos** — Straight Arm, Vertical Arm, Right Angle, Move to Target, Unreachable Target, and Two Solutions.
- **Light & Dark Themes** — Crisp high-contrast educational laboratory styling with zero external CDN dependencies (works completely offline).

---

## Technologies Used

| Layer | Technology |
|---|---|
| Backend | Python 3, NumPy, Flask |
| Frontend | HTML5, CSS3, Vanilla JavaScript, HTML5 Canvas |
| Testing | Python `unittest` + Flask test client |

No React, Angular, Three.js, databases, ML libraries, or CDNs are used.

---

## Folder Structure

```text
RobotLab/
├── app.py                  # Flask web server and JSON API routes
├── robot.py                # All Linear Algebra & NumPy calculations
├── test_robot.py           # Automated math & API unit tests
├── requirements.txt        # Python dependencies (Flask, NumPy)
├── templates/
│   └── index.html          # Single-page dashboard layout
├── static/
│   ├── style.css           # Responsive Dark/Light theme styling
│   └── script.js           # Canvas visualization, animation & API calls
├── README.md               # Setup and usage guide
├── PROJECT_EXPLANATION.md  # Beginner-friendly walkthrough of every concept
├── VIVA_QUESTIONS.md       # 45 categorized faculty viva questions & answers
└── PROJECT_REPORT.md       # Structured academic project report
```

---

## How to Run in Windows VS Code

1. Open the `RobotLab` folder in **VS Code** (`File → Open Folder... → Robotic_Arm_LAE/RobotLab`).
2. Open the integrated terminal (`Ctrl + \``).
3. Check your Python installation:
   ```powershell
   python --version
   ```
4. Install the required packages (`Flask` and `NumPy`):
   ```powershell
   python -m pip install -r requirements.txt
   ```
5. Start the application:
   ```powershell
   python app.py
   ```
6. Open your web browser and go to:
   ```text
   http://127.0.0.1:5000
   ```
7. To run the automated test suite:
   ```powershell
   python -m unittest test_robot.py -v
   ```
8. Press `Ctrl + C` in the terminal to stop the server.

---

## Common Errors and Solutions

| Problem | Cause | Solution |
|---|---|---|
| `'python' is not recognized` | Python not added to Windows `PATH` | Reinstall Python from python.org and tick **"Add Python to PATH"**, or try `py --version`. |
| `No module named 'flask'` or `'numpy'` | Dependencies not installed | Run `python -m pip install -r requirements.txt` inside the `RobotLab` folder. |
| `Address already in use` / Port `5000` busy | Another process or previous run is using port `5000` | Press `Ctrl + C` in the old terminal, close it, and run `python app.py` again. |
| Browser shows "Cannot reach the Python Flask server" | Terminal server was stopped or not started | Keep `python app.py` running in the VS Code terminal while using the browser. |
| `No module named pip` | Minimal/store Python without pip | Install standard Python 3.11+ from python.org (includes `pip`). |
| Unreachable target alert | Target distance is outside `[|L1 − L2|, L1 + L2]` | Click inside the shaded blue ring, adjust link lengths, or click **Demo 4** to test a reachable target. |

---

## Two-Minute Faculty Demonstration Guide

1. **Open the dashboard** at `http://127.0.0.1:5000` — point out the default arm (`L₁ = 100`, `L₂ = 80`, `θ₁ = 45°`, `θ₂ = 30°`) and the shaded reachable ring.
2. **Click `1. Straight Arm` → `2. Vertical Arm` → `3. Right Angle`** — show how exact coordinates match manual math (`(180, 0)`, `(0, 180)`, `(100, 80)`).
3. **Click `Show Calculations`** — hover over Step 1 and Step 2 to highlight Link 1 and Link 2 directly on the canvas.
4. **Click `6. Two Solutions`** — show how both **Elbow Down (`+arccos`)** and **Elbow Up (`−arccos`)** reach the exact same target `(110, 70)`.
5. **Click `5. Unreachable`** — explain the reachability rule `|L₁ − L₂| ≤ d ≤ L₁ + L₂` and why the red banner appears.
6. **Open `Explore the Mathematics`**, toggle **`Show Eigen/SVD Velocity Ellipse`**, and compare `Demo 1` (singular flat line, rank 1) with `Demo 3` (healthy open ellipse, rank 2).
7. Briefly show **How It Works** and the **Light/Dark mode** toggle.

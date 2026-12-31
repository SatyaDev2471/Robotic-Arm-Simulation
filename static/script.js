/* ==========================================================================
   RobotLab — Frontend Visualization, Animation & Flask API Integration
   All main Linear Algebra calculations run on Python + NumPy (robot.py).
   JavaScript handles smooth 60 FPS animation, Canvas drawing, and UI events.
   ========================================================================== */

(() => {
    "use strict";

    // ------------------------- State -------------------------
    const DEFAULTS = {
        l1: 100,
        l2: 80,
        theta1: 45,
        theta2: 30,
        speed: 1.0,
        targetX: 110,
        targetY: 110,
    };

    const state = {
        ...DEFAULTS,
        // Current animated angles shown on canvas (smoothly move toward target angles)
        animTheta1: DEFAULTS.theta1,
        animTheta2: DEFAULTS.theta2,
        // Animation queue/flags
        isAnimating: false,
        isPaused: false,
        animFrom1: DEFAULTS.theta1,
        animFrom2: DEFAULTS.theta2,
        animTo1: DEFAULTS.theta1,
        animTo2: DEFAULTS.theta2,
        animProgress: 1,
        animDurationMs: 900,
        lastFrameTime: 0,
        onAnimDone: null,

        // Demo playback queue
        demoRunning: false,
        demoStepIndex: 0,
        demoTimer: null,

        // Trail & visualization controls
        trail: [],
        zoom: 1.0,
        panX: 0,
        panY: 0,
        showVectors: true,
        showGhost: true,
        showEllipse: false,
        preferredConfig: "elbow_down", // "elbow_down" | "elbow_up"
        highlightPart: "none",         // "link1" | "link2" | "all" | "base" | "joints" | "effector" | "target" | "none"

        // Latest math payload from Python backend
        latestData: null,
        demos: [],
        fetchTimer: null,

        // Guided tutorial state
        tourOpen: false,
        tourIndex: 0,

        // Canvas interaction
        isDragging: false,
        dragMoved: false,
        dragStartX: 0,
        dragStartY: 0,
        panStartX: 0,
        panStartY: 0,
    };

    // 9-step beginner tutorial matching the project requirements
    const TOUR_STEPS = [
        {
            title: "Understand the Robotic Arm",
            body: "This 2D robotic arm has a fixed base at (0, 0), a blue first link, a cyan second link, two orange rotating joints, and a green gripper at the tip.",
            highlight: "all",
        },
        {
            title: "Understand Arm Lengths & Angles",
            body: "L₁ and L₂ are fixed link lengths (scalars). θ₁ rotates the shoulder from the X-axis, and θ₂ rotates the elbow relative to the first arm segment.",
            highlight: "link1",
        },
        {
            title: "Understand Coordinates",
            body: "Every point on the graph is a 2D coordinate vector [x, y] measured from the origin (0, 0). The dotted lines show X and Y projections of the gripper.",
            highlight: "effector",
        },
        {
            title: "Rotate the Shoulder",
            body: "Changing θ₁ applies the 2×2 rotation matrix R(θ₁) to the entire arm, rotating it around the base without changing either link length.",
            highlight: "link1",
            action: () => animateToAngles(65, state.animTheta2),
        },
        {
            title: "Rotate the Elbow",
            body: "Changing θ₂ bends the cyan second link relative to the first link. Combined angle is θ₁ + θ₂.",
            highlight: "link2",
            action: () => animateToAngles(state.animTheta1, 75),
        },
        {
            title: "Calculate the Final Position",
            body: "Forward Kinematics finds (x₂, y₂) using cosine and sine. Click 'Show Calculations' to inspect every live numerical step.",
            highlight: "all",
            action: () => {
                openMathPanel("calc");
            },
        },
        {
            title: "Select a Target",
            body: "Click anywhere inside the blue shaded ring on the graph (or type Target X and Y) to place a red target marker.",
            highlight: "target",
            action: () => {
                setTargetValues(100, 95);
            },
        },
        {
            title: "Calculate the Required Angles",
            body: "Inverse Kinematics uses the cosine rule to solve for θ₁ and θ₂ — usually giving two valid answers: Elbow Down and Elbow Up.",
            highlight: "joints",
            action: () => {
                openMathPanel("ik");
            },
        },
        {
            title: "Observe the Robotic Movement",
            body: "Press 'Move to Target' to watch the arm glide smoothly to the target while tracing a purple movement path!",
            highlight: "effector",
            action: () => moveToTarget(state.preferredConfig),
        },
    ];

    // ------------------------- DOM References -------------------------
    const el = (id) => document.getElementById(id);
    const canvas = el("robot-canvas");
    const ctx = canvas.getContext("2d");

    const inputs = {
        sliderTheta1: el("slider-theta1"),
        inputTheta1: el("input-theta1"),
        sliderTheta2: el("slider-theta2"),
        inputTheta2: el("input-theta2"),
        sliderL1: el("slider-l1"),
        inputL1: el("input-l1"),
        sliderL2: el("slider-l2"),
        inputL2: el("input-l2"),
        sliderSpeed: el("slider-speed"),
        inputSpeed: el("input-speed"),
        sliderTx: el("slider-tx"),
        inputTx: el("input-tx"),
        sliderTy: el("slider-ty"),
        inputTy: el("input-ty"),
    };

    // ------------------------- Utility Helpers -------------------------
    function cssVar(name) {
        return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    }

    function fmt(num, dec = 2) {
        if (num === null || num === undefined || Number.isNaN(Number(num))) return "—";
        const val = Number(num);
        return Math.abs(val) < 1e-9 ? (0).toFixed(dec) : val.toFixed(dec);
    }

    function degToRad(d) {
        return (d * Math.PI) / 180;
    }

    function showBanner(msg, type = "error") {
        const banner = el("status-banner");
        el("status-banner-text").textContent = msg;
        banner.classList.remove("hidden", "info");
        if (type === "info") banner.classList.add("info");
    }

    function hideBanner() {
        el("status-banner").classList.add("hidden");
    }

    function syncControlDisplays() {
        const pairs = [
            ["sliderTheta1", "inputTheta1", "val-theta1", state.theta1, 0],
            ["sliderTheta2", "inputTheta2", "val-theta2", state.theta2, 0],
            ["sliderL1", "inputL1", "val-l1", state.l1, 0],
            ["sliderL2", "inputL2", "val-l2", state.l2, 0],
            ["sliderSpeed", "inputSpeed", "val-speed", state.speed, 1],
            ["sliderTx", "inputTx", "val-tx", state.targetX, 0],
            ["sliderTy", "inputTy", "val-ty", state.targetY, 0],
        ];
        pairs.forEach(([sKey, iKey, labelId, val, dec]) => {
            const rounded = Number(val).toFixed(dec);
            inputs[sKey].value = rounded;
            inputs[iKey].value = rounded;
            el(labelId).textContent = rounded;
        });
    }

    // Compute exact FK positions locally ONLY for 60 FPS animation frame drawing
    function localFK(l1, l2, theta1Deg, theta2Deg) {
        const t1 = degToRad(theta1Deg);
        const t12 = degToRad(theta1Deg + theta2Deg);
        const x1 = l1 * Math.cos(t1);
        const y1 = l1 * Math.sin(t1);
        const x2 = x1 + l2 * Math.cos(t12);
        const y2 = y1 + l2 * Math.sin(t12);
        return { x1, y1, x2, y2, t1, t12 };
    }

    // World coordinates <-> Canvas pixel coordinates
    function getScaleAndOrigin() {
        const dpr = window.devicePixelRatio || 1;
        const w = canvas.width / dpr;
        const h = canvas.height / dpr;
        const maxReach = Math.max(state.l1 + state.l2, 60);
        const baseScale = (Math.min(w, h) * 0.40) / maxReach;
        const scale = baseScale * state.zoom;
        const cx = w / 2 + state.panX;
        const cy = h / 2 + state.panY;
        return { w, h, scale, cx, cy };
    }

    function worldToCanvas(wx, wy, metrics) {
        return {
            x: metrics.cx + wx * metrics.scale,
            y: metrics.cy - wy * metrics.scale,
        };
    }

    function canvasToWorld(px, py) {
        const m = getScaleAndOrigin();
        return {
            x: (px - m.cx) / m.scale,
            y: (m.cy - py) / m.scale,
        };
    }

    function addTrailPoint(x, y) {
        const last = state.trail[state.trail.length - 1];
        if (!last || Math.hypot(x - last.x, y - last.y) > 1.5) {
            state.trail.push({ x, y });
            if (state.trail.length > 260) state.trail.shift();
        }
    }

    // ------------------------- Backend API Calls -------------------------
    function scheduleBackendSync() {
        clearTimeout(state.fetchTimer);
        state.fetchTimer = setTimeout(fetchRobotAnalysis, 35);
    }

    async function fetchRobotAnalysis() {
        const dx = Number(el("input-dx").value) || 5;
        const dy = Number(el("input-dy").value) || 5;
        try {
            const res = await fetch("/api/forward", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    l1: state.l1,
                    l2: state.l2,
                    theta1: state.animTheta1,
                    theta2: state.animTheta2,
                    target_x: state.targetX,
                    target_y: state.targetY,
                    dx,
                    dy,
                }),
            });
            const payload = await res.json();
            if (!res.ok || !payload.ok) {
                showBanner(payload.error || "Invalid input values.");
                return;
            }
            state.latestData = payload.data;
            renderResultsAndMath(payload.data);
        } catch {
            showBanner("Cannot reach the Python Flask server. Make sure 'python app.py' is running.");
        }
    }

    async function moveToTarget(configKey = state.preferredConfig) {
        hideBanner();
        try {
            const res = await fetch("/api/inverse", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    l1: state.l1,
                    l2: state.l2,
                    target_x: state.targetX,
                    target_y: state.targetY,
                }),
            });
            const payload = await res.json();
            if (!res.ok || !payload.ok) {
                showBanner(payload.error || "Could not compute inverse kinematics.");
                return;
            }
            const ik = payload.data;
            if (!ik.reachability.reachable) {
                showBanner(ik.reachability.message, "error");
                fetchRobotAnalysis();
                return;
            }
            const sol = ik.solutions[configKey] || ik.solutions.elbow_down;
            state.preferredConfig = configKey;
            animateToAngles(sol.theta1, sol.theta2);
        } catch {
            showBanner("Failed to communicate with backend server.");
        }
    }

    async function solveDifferentialStep() {
        const dx = parseFloat(el("input-dx").value);
        const dy = parseFloat(el("input-dy").value);
        if (!Number.isFinite(dx) || !Number.isFinite(dy)) {
            showBanner("Please enter valid numeric values for Δx and Δy.");
            return;
        }
        try {
            const res = await fetch("/api/solve-step", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    l1: state.l1,
                    l2: state.l2,
                    theta1: state.animTheta1,
                    theta2: state.animTheta2,
                    dx,
                    dy,
                }),
            });
            const payload = await res.json();
            if (payload.ok) {
                renderModule5(payload.data);
            } else {
                showBanner(payload.error || "Could not solve linear system.");
            }
        } catch {
            showBanner("Backend unreachable while solving differential system.");
        }
    }

    // ------------------------- Smooth Animation -------------------------
    function shortestAngleDelta(fromDeg, toDeg) {
        let diff = ((toDeg - fromDeg + 540) % 360) - 180;
        if (diff === -180 && toDeg > fromDeg) diff = 180;
        return diff;
    }

    function easeInOutCubic(t) {
        return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    }

    function animateToAngles(targetTheta1, targetTheta2, onDone = null) {
        state.animFrom1 = state.animTheta1;
        state.animFrom2 = state.animTheta2;
        state.animTo1 = state.animFrom1 + shortestAngleDelta(state.animFrom1, targetTheta1);
        state.animTo2 = state.animFrom2 + shortestAngleDelta(state.animFrom2, targetTheta2);

        const maxDelta = Math.max(
            Math.abs(state.animTo1 - state.animFrom1),
            Math.abs(state.animTo2 - state.animFrom2),
        );
        const baseMs = Math.max(350, Math.min(1300, maxDelta * 8 + 250));
        state.animDurationMs = baseMs / Math.max(state.speed, 0.2);
        state.animProgress = 0;
        state.isAnimating = true;
        state.isPaused = false;
        el("btn-pause").textContent = "Pause";
        state.onAnimDone = onDone;

        state.theta1 = normalizeDisplayAngle(targetTheta1);
        state.theta2 = normalizeDisplayAngle(targetTheta2);
        syncControlDisplays();
    }

    function normalizeDisplayAngle(deg) {
        let a = ((deg + 180) % 360 + 360) % 360 - 180;
        return Math.abs(a + 180) < 1e-6 ? 180 : Math.round(a * 100) / 100;
    }

    function animationLoop(now) {
        if (!state.lastFrameTime) state.lastFrameTime = now;
        const dt = now - state.lastFrameTime;
        state.lastFrameTime = now;

        if (state.isAnimating && !state.isPaused) {
            state.animProgress += dt / Math.max(state.animDurationMs, 100);
            if (state.animProgress >= 1) {
                state.animProgress = 1;
                state.isAnimating = false;
                state.animTheta1 = normalizeDisplayAngle(state.animTo1);
                state.animTheta2 = normalizeDisplayAngle(state.animTo2);
                const fk = localFK(state.l1, state.l2, state.animTheta1, state.animTheta2);
                addTrailPoint(fk.x2, fk.y2);
                fetchRobotAnalysis();
                if (typeof state.onAnimDone === "function") {
                    const cb = state.onAnimDone;
                    state.onAnimDone = null;
                    cb();
                }
            } else {
                const eased = easeInOutCubic(state.animProgress);
                state.animTheta1 = state.animFrom1 + (state.animTo1 - state.animFrom1) * eased;
                state.animTheta2 = state.animFrom2 + (state.animTo2 - state.animFrom2) * eased;
                const fk = localFK(state.l1, state.l2, state.animTheta1, state.animTheta2);
                addTrailPoint(fk.x2, fk.y2);
                scheduleBackendSync();
            }
        }

        drawScene();
        requestAnimationFrame(animationLoop);
    }

    // ------------------------- Canvas Rendering -------------------------
    function resizeCanvas() {
        const wrapper = el("canvas-wrapper");
        const rect = wrapper.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        canvas.width = Math.max(300, Math.floor(rect.width * dpr));
        canvas.height = Math.max(250, Math.floor(rect.height * dpr));
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        drawScene();
    }

    function pickGridStep(scale) {
        const targetPx = 60;
        const raw = targetPx / scale;
        const candidates = [10, 20, 25, 50, 100, 200];
        for (const c of candidates) {
            if (c >= raw) return c;
        }
        return 250;
    }

    function drawGridAndAxes(m) {
        const step = pickGridStep(m.scale);
        const minor = step / 2;

        const minX = Math.floor(-m.cx / m.scale / minor) * minor;
        const maxX = Math.ceil((m.w - m.cx) / m.scale / minor) * minor;
        const minY = Math.floor((m.cy - m.h) / m.scale / minor) * minor;
        const maxY = Math.ceil(m.cy / m.scale / minor) * minor;

        // Minor grid
        ctx.lineWidth = 1;
        ctx.strokeStyle = cssVar("--grid-minor");
        ctx.beginPath();
        for (let x = minX; x <= maxX; x += minor) {
            const p = m.cx + x * m.scale;
            ctx.moveTo(p, 0);
            ctx.lineTo(p, m.h);
        }
        for (let y = minY; y <= maxY; y += minor) {
            const p = m.cy - y * m.scale;
            ctx.moveTo(0, p);
            ctx.lineTo(m.w, p);
        }
        ctx.stroke();

        // Major grid
        ctx.strokeStyle = cssVar("--grid-major");
        ctx.beginPath();
        for (let x = Math.floor(minX / step) * step; x <= maxX; x += step) {
            const p = m.cx + x * m.scale;
            ctx.moveTo(p, 0);
            ctx.lineTo(p, m.h);
        }
        for (let y = Math.floor(minY / step) * step; y <= maxY; y += step) {
            const p = m.cy - y * m.scale;
            ctx.moveTo(0, p);
            ctx.lineTo(m.w, p);
        }
        ctx.stroke();

        // Axes
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = cssVar("--axis-color");
        ctx.beginPath();
        ctx.moveTo(0, m.cy);
        ctx.lineTo(m.w, m.cy);
        ctx.moveTo(m.cx, 0);
        ctx.lineTo(m.cx, m.h);
        ctx.stroke();

        // Axis labels
        ctx.fillStyle = cssVar("--text-secondary");
        ctx.font = "11px Consolas, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        for (let x = Math.floor(minX / step) * step; x <= maxX; x += step) {
            if (x === 0) continue;
            ctx.fillText(String(x), m.cx + x * m.scale, m.cy + 6);
        }
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (let y = Math.floor(minY / step) * step; y <= maxY; y += step) {
            if (y === 0) continue;
            ctx.fillText(String(y), m.cx - 6, m.cy - y * m.scale);
        }
        // Origin label
        ctx.textAlign = "right";
        ctx.textBaseline = "top";
        ctx.fillText("(0,0)", m.cx - 6, m.cy + 6);
        ctx.font = "bold 12px 'Segoe UI', sans-serif";
        ctx.fillText("X", m.w - 10, m.cy - 18);
        ctx.fillText("Y", m.cx + 16, 8);
    }

    function drawWorkspaceRing(m) {
        const rMax = (state.l1 + state.l2) * m.scale;
        const rMin = Math.abs(state.l1 - state.l2) * m.scale;

        ctx.save();
        // Annulus filled via even-odd rule
        ctx.beginPath();
        ctx.arc(m.cx, m.cy, rMax, 0, Math.PI * 2);
        if (rMin > 1) ctx.arc(m.cx, m.cy, rMin, 0, Math.PI * 2, true);
        ctx.fillStyle = cssVar("--workspace-fill");
        ctx.fill("evenodd");

        // Dashed outer & inner reach boundaries
        ctx.setLineDash([6, 5]);
        ctx.strokeStyle = cssVar("--workspace-stroke");
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(m.cx, m.cy, rMax, 0, Math.PI * 2);
        ctx.stroke();
        if (rMin > 1) {
            ctx.beginPath();
            ctx.arc(m.cx, m.cy, rMin, 0, Math.PI * 2);
            ctx.stroke();
        }
        ctx.restore();
    }

    function drawArrow(x1, y1, x2, y2, color, label) {
        const dx = x2 - x1;
        const dy = y2 - y1;
        const len = Math.hypot(dx, dy);
        if (len < 12) return;
        const angle = Math.atan2(dy, dx);
        ctx.save();
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
        ctx.setLineDash([]);
        // Head
        const head = 8;
        ctx.beginPath();
        ctx.moveTo(x2, y2);
        ctx.lineTo(x2 - head * Math.cos(angle - 0.42), y2 - head * Math.sin(angle - 0.42));
        ctx.lineTo(x2 - head * Math.cos(angle + 0.42), y2 - head * Math.sin(angle + 0.42));
        ctx.closePath();
        ctx.fill();

        if (label) {
            ctx.font = "bold 11px Consolas, monospace";
            ctx.fillText(label, (x1 + x2) / 2 + 8, (y1 + y2) / 2 - 8);
        }
        ctx.restore();
    }

    function drawAngleArc(cx, cy, radius, startAngleRad, endAngleRad, color, label) {
        ctx.save();
        // Canvas Y is flipped relative to math Y, so negate angles!
        const s = -startAngleRad;
        const e = -endAngleRad;
        const diff = endAngleRad - startAngleRad;
        const anticlockwise = diff > 0;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(cx, cy, radius, s, e, anticlockwise);
        ctx.stroke();

        const mid = -(startAngleRad + diff / 2);
        ctx.fillStyle = color;
        ctx.font = "bold 11px Consolas, monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, cx + Math.cos(mid) * (radius + 17), cy + Math.sin(mid) * (radius + 17));
        ctx.restore();
    }

    function drawMechanicalLink(p1, p2, thickness, color, isHighlighted) {
        const dx = p2.x - p1.x;
        const dy = p2.y - p1.y;
        const len = Math.hypot(dx, dy);
        const angle = Math.atan2(dy, dx);

        ctx.save();
        ctx.translate(p1.x, p1.y);
        ctx.rotate(angle);

        if (isHighlighted) {
            ctx.shadowColor = cssVar("--color-joint");
            ctx.shadowBlur = 16;
        }

        // Outer metallic capsule body
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.roundRect(-thickness / 2, -thickness / 2, len + thickness, thickness, thickness / 2);
        ctx.fill();

        // Subtle inner engineering slot
        ctx.shadowBlur = 0;
        if (len > thickness * 2.2) {
            ctx.fillStyle = "rgba(15, 23, 42, 0.28)";
            ctx.beginPath();
            ctx.roundRect(thickness * 0.7, -thickness * 0.18, len - thickness * 1.4, thickness * 0.36, thickness * 0.18);
            ctx.fill();
        }
        ctx.restore();
    }

    function drawGripper(pos, angleRad, isHighlighted) {
        ctx.save();
        ctx.translate(pos.x, pos.y);
        ctx.rotate(-angleRad); // Canvas Y inverted

        if (isHighlighted) {
            ctx.shadowColor = cssVar("--color-effector");
            ctx.shadowBlur = 16;
        }

        const color = cssVar("--color-effector");
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 3.2;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";

        // Two-jaw mechanical gripper
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(7, -8);
        ctx.lineTo(17, -6);
        ctx.moveTo(0, 0);
        ctx.lineTo(7, 8);
        ctx.lineTo(17, 6);
        ctx.stroke();

        // Center green wrist joint
        ctx.beginPath();
        ctx.arc(0, 0, 5.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = cssVar("--bg-canvas");
        ctx.beginPath();
        ctx.arc(0, 0, 2.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
    }

    function drawJoint(pos, radius, isHighlighted) {
        ctx.save();
        if (isHighlighted) {
            ctx.shadowColor = cssVar("--color-joint");
            ctx.shadowBlur = 16;
        }
        ctx.fillStyle = cssVar("--color-joint");
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, radius, 0, Math.PI * 2);
        ctx.fill();

        ctx.shadowBlur = 0;
        ctx.strokeStyle = cssVar("--bg-canvas");
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, radius - 1.5, 0, Math.PI * 2);
        ctx.stroke();

        ctx.fillStyle = cssVar("--bg-canvas");
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, radius * 0.34, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
    }

    function drawFixedBase(origin) {
        ctx.save();
        ctx.fillStyle = cssVar("--text-secondary");
        ctx.beginPath();
        ctx.roundRect(origin.x - 22, origin.y + 4, 44, 10, 4);
        ctx.fill();
        // Diagonal mounting hatches
        ctx.strokeStyle = cssVar("--border-color");
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        for (let i = -18; i <= 18; i += 9) {
            ctx.moveTo(origin.x + i, origin.y + 14);
            ctx.lineTo(origin.x + i - 5, origin.y + 20);
        }
        ctx.stroke();
        ctx.restore();
    }

    function drawGhostArm(m) {
        if (!state.showGhost || !state.latestData || !state.latestData.target) return;
        const ik = state.latestData.target.inverse;
        if (!ik || !ik.reachability.reachable || ik.single_boundary_solution) return;
        const altKey = state.preferredConfig === "elbow_down" ? "elbow_up" : "elbow_down";
        const alt = ik.solutions[altKey];
        if (!alt) return;

        const base = worldToCanvas(0, 0, m);
        const elbow = worldToCanvas(alt.elbow.x, alt.elbow.y, m);
        const end = worldToCanvas(alt.end_effector.x, alt.end_effector.y, m);

        ctx.save();
        ctx.setLineDash([7, 6]);
        ctx.strokeStyle = "rgba(148, 163, 184, 0.38)";
        ctx.lineWidth = 5;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(base.x, base.y);
        ctx.lineTo(elbow.x, elbow.y);
        ctx.lineTo(end.x, end.y);
        ctx.stroke();

        ctx.fillStyle = "rgba(148, 163, 184, 0.55)";
        ctx.beginPath();
        ctx.arc(elbow.x, elbow.y, 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
    }

    function drawManipulabilityEllipse(m, endCanvas) {
        if (!state.showEllipse || !state.latestData || !state.latestData.advanced) return;
        const eig = state.latestData.advanced.eigen;
        const scaleFactor = 0.25 * m.scale; // visual sizing so ellipse fits comfortably around gripper
        const rx = Math.max(2, eig.major_radius * scaleFactor);
        const ry = Math.max(2, eig.minor_radius * scaleFactor);
        const angle = -degToRad(eig.angle_deg);

        ctx.save();
        ctx.translate(endCanvas.x, endCanvas.y);
        ctx.rotate(angle);
        ctx.fillStyle = "rgba(139, 92, 246, 0.14)";
        ctx.strokeStyle = cssVar("--color-path");
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Major & minor eigenvector arrows
        ctx.strokeStyle = cssVar("--color-effector");
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(rx, 0);
        ctx.stroke();

        ctx.strokeStyle = cssVar("--color-target");
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(0, -ry);
        ctx.stroke();
        ctx.restore();
    }

    function drawScene() {
        const m = getScaleAndOrigin();
        ctx.clearRect(0, 0, m.w, m.h);

        drawGridAndAxes(m);
        drawWorkspaceRing(m);

        // End-effector purple path trail
        if (state.trail.length > 1) {
            ctx.save();
            ctx.strokeStyle = cssVar("--color-path");
            ctx.lineWidth = 2.4;
            ctx.lineJoin = "round";
            ctx.lineCap = "round";
            ctx.globalAlpha = 0.78;
            ctx.beginPath();
            state.trail.forEach((pt, idx) => {
                const p = worldToCanvas(pt.x, pt.y, m);
                if (idx === 0) ctx.moveTo(p.x, p.y);
                else ctx.lineTo(p.x, p.y);
            });
            ctx.stroke();
            ctx.restore();
        }

        // Ghost alternate IK configuration
        drawGhostArm(m);

        // Current arm positions
        const fk = localFK(state.l1, state.l2, state.animTheta1, state.animTheta2);
        const p0 = worldToCanvas(0, 0, m);
        const p1 = worldToCanvas(fk.x1, fk.y1, m);
        const p2 = worldToCanvas(fk.x2, fk.y2, m);
        const pt = worldToCanvas(state.targetX, state.targetY, m);

        // Dotted projection lines from end effector to X and Y axes
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "rgba(16, 185, 129, 0.45)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(p2.x, p2.y);
        ctx.lineTo(p2.x, m.cy);
        ctx.moveTo(p2.x, p2.y);
        ctx.lineTo(m.cx, p2.y);
        ctx.stroke();
        ctx.restore();

        // Target marker
        const dist = Math.hypot(state.targetX, state.targetY);
        const isReachable = dist >= Math.abs(state.l1 - state.l2) - 1e-6 && dist <= state.l1 + state.l2 + 1e-6;
        ctx.save();
        const targetColor = cssVar("--color-target");
        ctx.strokeStyle = targetColor;
        ctx.fillStyle = targetColor;
        ctx.lineWidth = state.highlightPart === "target" ? 3 : 2;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, isReachable ? 9 : 11, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(pt.x - 14, pt.y);
        ctx.lineTo(pt.x + 14, pt.y);
        ctx.moveTo(pt.x, pt.y - 14);
        ctx.lineTo(pt.x, pt.y + 14);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 3, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = "bold 11px Consolas, monospace";
        ctx.fillText(`T(${fmt(state.targetX, 0)}, ${fmt(state.targetY, 0)})`, pt.x + 12, pt.y - 10);
        ctx.restore();

        // Angle arcs
        drawAngleArc(p0.x, p0.y, 34, 0, fk.t1, cssVar("--color-link1"), `θ₁ ${fmt(state.animTheta1, 0)}°`);
        drawAngleArc(p1.x, p1.y, 28, fk.t1, fk.t12, cssVar("--color-link2"), `θ₂ ${fmt(state.animTheta2, 0)}°`);

        // Base + mechanical links + joints + gripper
        const hl = state.highlightPart;
        drawFixedBase(p0);
        drawMechanicalLink(p0, p1, 13, cssVar("--color-link1"), hl === "link1" || hl === "all");
        drawMechanicalLink(p1, p2, 10, cssVar("--color-link2"), hl === "link2" || hl === "all");

        // Optional vector overlay arrows
        if (state.showVectors) {
            drawArrow(p0.x, p0.y, p1.x, p1.y, "#93C5FD", "v₁");
            drawArrow(p1.x, p1.y, p2.x, p2.y, "#67E8F9", "v₂");
        }

        // Velocity manipulability ellipse (Modules 6 & 10)
        drawManipulabilityEllipse(m, p2);

        drawJoint(p0, 9.5, hl === "joints" || hl === "base" || hl === "all");
        drawJoint(p1, 8, hl === "joints" || hl === "all");
        drawGripper(p2, fk.t12, hl === "effector" || hl === "all");

        // Crisp live coordinate badges
        ctx.save();
        ctx.font = "bold 11px Consolas, monospace";
        ctx.fillStyle = cssVar("--color-joint");
        ctx.fillText(`E(${fmt(fk.x1, 1)}, ${fmt(fk.y1, 1)})`, p1.x + 12, p1.y + 16);
        ctx.fillStyle = cssVar("--color-effector");
        ctx.fillText(`P(${fmt(fk.x2, 1)}, ${fmt(fk.y2, 1)})`, p2.x + 14, p2.y - 12);
        ctx.restore();
    }

    // ------------------------- Render Results & Math Panels -------------------------
    function makeMatrixHTML(label, mat, colsClass = "matrix-2x2") {
        const cells = mat.flat().map((v) => `<span>${fmt(v, 3)}</span>`).join("");
        return `
            <div class="matrix-card">
                <span class="matrix-label">${label}</span>
                <div class="matrix-bracket ${colsClass}">${cells}</div>
            </div>
        `;
    }

    function makeStepCardsHTML(steps, interactive = true) {
        return steps.map((step) => `
            <div class="step-card" data-highlight="${step.highlight || "none"}">
                <h4>${step.title}</h4>
                <pre>${step.lines.join("\n")}</pre>
            </div>
        `).join("");
    }

    function bindStepHighlights(container) {
        container.querySelectorAll(".step-card").forEach((card) => {
            const hl = card.dataset.highlight || "none";
            card.addEventListener("mouseenter", () => {
                state.highlightPart = hl;
                card.classList.add("highlighted");
            });
            card.addEventListener("mouseleave", () => {
                state.highlightPart = "none";
                card.classList.remove("highlighted");
            });
        });
    }

    function renderModule5(diff) {
        const container = el("mod5-live");
        if (!diff.solvable) {
            container.innerHTML = `<div class="info-callout info-bad">${diff.message}</div>`;
            return;
        }
        container.innerHTML = `
            <div class="kv-list">
                <span class="kv-key">det(J)</span><span class="kv-val">${fmt(diff.det_J, 3)}</span>
                <span class="kv-key">Target Δp</span><span class="kv-val">[${fmt(diff.dx, 2)}, ${fmt(diff.dy, 2)}]</span>
                <span class="kv-key">Solution Δθ (rad)</span><span class="kv-val">[${fmt(diff.dtheta1_rad, 4)}, ${fmt(diff.dtheta2_rad, 4)}]</span>
                <span class="kv-key">Solution Δθ (deg)</span><span class="kv-val">[${fmt(diff.dtheta1_deg, 2)}°, ${fmt(diff.dtheta2_deg, 2)}°]</span>
            </div>
            <p class="mini-note" style="margin-top:6px;">${diff.message}</p>
        `;
    }

    function renderResultsAndMath(data) {
        const fk = data.forward;
        const adv = data.advanced;
        const tgt = data.target;

        // Right panel core cards
        el("res-theta1").textContent = `${fmt(fk.theta1, 1)}°`;
        el("res-theta2").textContent = `${fmt(fk.theta2, 1)}°`;
        el("res-elbow").textContent = `(${fmt(fk.elbow.x, 2)}, ${fmt(fk.elbow.y, 2)})`;
        el("res-x2").textContent = fmt(fk.end_effector.x, 2);
        el("res-y2").textContent = fmt(fk.end_effector.y, 2);
        el("res-reach").textContent = `${fmt(fk.max_reach, 0)} / ${fmt(fk.min_reach, 0)} u`;

        if (tgt) {
            el("res-target").textContent = `(${fmt(tgt.x, 2)}, ${fmt(tgt.y, 2)})`;
            el("res-distance").textContent = `${fmt(tgt.reachability.distance, 2)} u`;
            el("res-error").textContent = `${fmt(tgt.position_error, 2)} u`;

            const badge = el("reach-badge");
            const msgBox = el("reach-message");
            msgBox.textContent = tgt.reachability.message;
            if (tgt.reachability.reachable) {
                badge.textContent = "Reachable";
                badge.className = "badge badge-success";
                msgBox.className = "info-callout info-ok";
            } else {
                badge.textContent = "Unreachable";
                badge.className = "badge badge-danger";
                msgBox.className = "info-callout info-bad";
            }

            // IK solution buttons
            const btnDown = el("btn-elbow-down");
            const btnUp = el("btn-elbow-up");
            if (tgt.inverse && tgt.inverse.reachability.reachable) {
                const sd = tgt.inverse.solutions.elbow_down;
                const su = tgt.inverse.solutions.elbow_up;
                btnDown.disabled = false;
                btnUp.disabled = false;
                el("ik-down-angles").textContent = `${fmt(sd.theta1, 1)}°, ${fmt(sd.theta2, 1)}°`;
                el("ik-up-angles").textContent = `${fmt(su.theta1, 1)}°, ${fmt(su.theta2, 1)}°`;
                btnDown.classList.toggle("active", state.preferredConfig === "elbow_down");
                btnUp.classList.toggle("active", state.preferredConfig === "elbow_up");
            } else {
                btnDown.disabled = true;
                btnUp.disabled = true;
                el("ik-down-angles").textContent = "Unreachable";
                el("ik-up-angles").textContent = "Unreachable";
            }
        }

        // SVD mini capability gauge
        const svd = adv.svd;
        const svdLabel = el("svd-mini-label");
        const svdBar = el("svd-mini-bar");
        el("svd-mini-text").textContent = svd.capability_explanation;
        svdBar.style.width = `${Math.max(4, Math.min(100, svd.isotropy_percent))}%`;
        if (svd.capability_status === "singular") {
            svdLabel.textContent = "Singular";
            svdLabel.className = "badge badge-danger";
            svdBar.style.backgroundColor = cssVar("--color-target");
        } else if (svd.capability_status === "near_singular") {
            svdLabel.textContent = "Low";
            svdLabel.className = "badge badge-warning";
            svdBar.style.backgroundColor = cssVar("--color-joint");
        } else {
            svdLabel.textContent = "Good";
            svdLabel.className = "badge badge-success";
            svdBar.style.backgroundColor = cssVar("--color-effector");
        }

        // TAB 1: Vectors (Modules 1 & 2)
        el("math-vectors-live").innerHTML = `
            <div class="kv-list">
                <span class="kv-key">Link 1 vector v₁</span><span class="kv-val">[${fmt(fk.vectors.v1[0], 2)}, ${fmt(fk.vectors.v1[1], 2)}]  (|v₁| = ${fmt(fk.vectors.v1_length, 2)})</span>
                <span class="kv-key">Link 2 vector v₂</span><span class="kv-val">[${fmt(fk.vectors.v2[0], 2)}, ${fmt(fk.vectors.v2[1], 2)}]  (|v₂| = ${fmt(fk.vectors.v2_length, 2)})</span>
                <span class="kv-key">End-effector P</span><span class="kv-val">[${fmt(fk.vectors.end[0], 2)}, ${fmt(fk.vectors.end[1], 2)}]  (|P| = ${fmt(fk.vectors.end_length, 2)})</span>
            </div>
        `;
        el("math-basis-live").innerHTML = `
            <div class="kv-list">
                <span class="kv-key">e₁ (X basis)</span><span class="kv-val">[1, 0]</span>
                <span class="kv-key">e₂ (Y basis)</span><span class="kv-val">[0, 1]</span>
                <span class="kv-key">Linear combo</span><span class="kv-val">${fmt(fk.vectors.end[0], 2)}·e₁ + ${fmt(fk.vectors.end[1], 2)}·e₂</span>
                <span class="kv-key">Vector addition</span><span class="kv-val">[${fmt(fk.vectors.v1[0], 1)}, ${fmt(fk.vectors.v1[1], 1)}] + [${fmt(fk.vectors.v2[0], 1)}, ${fmt(fk.vectors.v2[1], 1)}] = [${fmt(fk.vectors.end[0], 1)}, ${fmt(fk.vectors.end[1], 1)}]</span>
            </div>
        `;

        // TAB 2: Rotation Matrices (Module 3)
        el("math-r1-box").innerHTML =
            makeMatrixHTML(`R(θ₁=${fmt(fk.theta1, 0)}°)`, fk.matrices.R1) +
            makeMatrixHTML(`R(θ₂=${fmt(fk.theta2, 0)}°)`, fk.matrices.R2) +
            makeMatrixHTML(`R₁·R₂`, fk.matrices.R_total);

        el("math-rlocal-box").innerHTML = `
            <div class="kv-list">
                <span class="kv-key">det(R₁), det(R₂)</span><span class="kv-val">${fmt(fk.matrices.det_R1, 2)}, ${fmt(fk.matrices.det_R2, 2)} (preserves length!)</span>
                <span class="kv-key">R₁⁻¹ · P (local frame)</span><span class="kv-val">[${fmt(fk.matrices.local_frame_end[0], 2)}, ${fmt(fk.matrices.local_frame_end[1], 2)}]</span>
            </div>
        `;

        // TAB 3 & 5: FK & Full Calculation Steps
        el("math-fk-steps").innerHTML = makeStepCardsHTML(fk.steps);
        el("math-calc-steps").innerHTML = makeStepCardsHTML(fk.steps);
        bindStepHighlights(el("math-fk-steps"));
        bindStepHighlights(el("math-calc-steps"));

        // TAB 4: Inverse Kinematics
        if (tgt && tgt.inverse) {
            el("math-ik-steps").innerHTML = makeStepCardsHTML(tgt.inverse.steps);
        }

        // TAB 6: Modules 4–10
        el("mod4-live").innerHTML = `
            <div class="matrix-row-wrap" style="margin-bottom:8px;">
                ${makeMatrixHTML("Homogeneous T_end (3×3)", adv.homogeneous.T_end, "matrix-3x3")}
                ${makeMatrixHTML("Jacobian J (2×2)", adv.J)}
            </div>
            <div class="kv-list">
                <span class="kv-key">T_end position</span><span class="kv-val">(${fmt(adv.homogeneous.end_from_homogeneous[0], 2)}, ${fmt(adv.homogeneous.end_from_homogeneous[1], 2)}) — matches FK!</span>
                <span class="kv-key">Scaling k = ${adv.homogeneous.scale_factor}</span><span class="kv-val">Scaled tip = (${fmt(adv.homogeneous.scaled_end[0], 1)}, ${fmt(adv.homogeneous.scaled_end[1], 1)})</span>
                <span class="kv-key">rank(J) / nullity(J)</span><span class="kv-val">${adv.rank} / ${adv.nullity} &nbsp;(rank + nullity = 2)</span>
                <span class="kv-key">det(J)</span><span class="kv-val">${fmt(adv.det_J, 3)} (${adv.is_singular ? "SINGULAR" : "Nonsingular"})</span>
            </div>
        `;

        renderModule5(adv.differential);

        el("mod6-live").innerHTML = `
            <div class="matrix-row-wrap" style="margin-bottom:8px;">
                ${makeMatrixHTML("J·Jᵀ", adv.eigen.JJT)}
            </div>
            <div class="kv-list">
                <span class="kv-key">λ₁ (max)</span><span class="kv-val">${fmt(adv.eigen.lambda1, 2)} → easiest direction v₁ = [${fmt(adv.eigen.v1[0], 3)}, ${fmt(adv.eigen.v1[1], 3)}]</span>
                <span class="kv-key">λ₂ (min)</span><span class="kv-val">${fmt(adv.eigen.lambda2, 2)} → hardest direction v₂ = [${fmt(adv.eigen.v2[0], 3)}, ${fmt(adv.eigen.v2[1], 3)}]</span>
            </div>
        `;

        if (tgt && tgt.inverse && tgt.inverse.elbow_equation) {
            const eq = tgt.inverse.elbow_equation;
            el("mod7-live").innerHTML = `
                <div class="kv-list">
                    <span class="kv-key">Quadratic eq.</span><span class="kv-val">${eq.equation}</span>
                    <span class="kv-key">Discriminant Δ</span><span class="kv-val">${fmt(eq.discriminant, 4)}</span>
                    <span class="kv-key">Root nature</span><span class="kv-val">${eq.root_type}</span>
                    <span class="kv-key">Sum (z₁ + z₂)</span><span class="kv-val">${eq.vieta.sum_of_roots}  (expected 2c = ${eq.vieta.expected_sum})</span>
                    <span class="kv-key">Product (z₁·z₂)</span><span class="kv-val">${eq.vieta.product_of_roots}  (expected 1)</span>
                </div>
            `;
            el("mod8-live").innerHTML = `
                <div class="steps-list">
                    <div class="step-card">
                        <h4>Step-by-step Derivation for Current Target</h4>
                        <pre>${eq.derivation_steps.join("\n")}</pre>
                    </div>
                </div>
            `;
            el("mod9-live").innerHTML = `
                <div class="kv-list">
                    <span class="kv-key">Coefficients</span><span class="kv-val">[${eq.coefficients.join(", ")}] (palindromic = reciprocal!)</span>
                    <span class="kv-key">Root z₁</span><span class="kv-val">${eq.z1.text}  (|z₁| = ${eq.z1.magnitude})</span>
                    <span class="kv-key">Root z₂</span><span class="kv-val">${eq.z2.text}  (|z₂| = ${eq.z2.magnitude})</span>
                    <span class="kv-key">1 / z₁</span><span class="kv-val">${eq.reciprocal.one_over_z1} ${eq.reciprocal.matches_z2 ? "✓ equals z₂" : ""}</span>
                    <span class="kv-key">Angles from roots</span><span class="kv-val">${eq.reciprocal.theta2_from_z1 !== null ? `${eq.reciprocal.theta2_from_z1}° and ${eq.reciprocal.theta2_from_z2}°` : "Not on unit circle (target unreachable)"}</span>
                </div>
            `;
        }

        el("mod10-live").innerHTML = `
            <div class="matrix-row-wrap" style="margin-bottom:8px;">
                ${makeMatrixHTML("U", svd.U)}
                ${makeMatrixHTML("Vᵀ", svd.Vt)}
            </div>
            <div class="kv-list">
                <span class="kv-key">Singular values</span><span class="kv-val">σ₁ = ${fmt(svd.sigma1, 3)}, &nbsp;σ₂ = ${fmt(svd.sigma2, 3)}</span>
                <span class="kv-key">Condition number κ</span><span class="kv-val">${svd.condition_number}</span>
                <span class="kv-key">Manipulability |det J|</span><span class="kv-val">${fmt(svd.manipulability, 2)}</span>
                <span class="kv-key">Status</span><span class="kv-val">${svd.capability_label} (${fmt(svd.isotropy_percent, 1)}%)</span>
            </div>
        `;
    }

    // ------------------------- Actions & Demo Playback -------------------------
    function setTargetValues(x, y) {
        state.targetX = Math.max(-500, Math.min(500, Math.round(x * 100) / 100));
        state.targetY = Math.max(-500, Math.min(500, Math.round(y * 100) / 100));
        syncControlDisplays();
        scheduleBackendSync();
    }

    function openMathPanel(tabName) {
        const body = el("math-panel-body");
        const toggleBtn = el("btn-toggle-math");
        body.classList.remove("collapsed");
        toggleBtn.textContent = "Collapse Panel";
        toggleBtn.setAttribute("aria-expanded", "true");

        document.querySelectorAll(".tab-btn").forEach((b) => {
            const active = b.dataset.tab === tabName;
            b.classList.toggle("active", active);
            b.setAttribute("aria-selected", String(active));
        });
        document.querySelectorAll(".tab-pane").forEach((p) => {
            p.classList.toggle("active", p.id === `tab-${tabName}`);
        });
    }

    function runDemo(demoId) {
        stopDemoSequence();
        hideBanner();
        document.querySelectorAll(".demo-chip").forEach((c) => {
            c.classList.toggle("active", c.dataset.demo === demoId);
        });

        const demo = state.demos.find((d) => d.id === demoId);
        if (!demo) return;

        state.l1 = demo.l1 ?? state.l1;
        state.l2 = demo.l2 ?? state.l2;
        state.targetX = demo.target_x ?? state.targetX;
        state.targetY = demo.target_y ?? state.targetY;
        syncControlDisplays();

        if (demo.action === "ik") {
            showBanner(`${demo.name}: ${demo.description}`, "info");
            moveToTarget("elbow_down");
        } else if (demo.action === "check_only") {
            showBanner(`${demo.name}: ${demo.description}`, "error");
            fetchRobotAnalysis();
        } else if (demo.action === "two_solutions") {
            showBanner(`${demo.name}: Moving to Elbow Down first, then Elbow Up...`, "info");
            state.preferredConfig = "elbow_down";
            moveToTarget("elbow_down");
            state.demoTimer = setTimeout(() => {
                state.preferredConfig = "elbow_up";
                moveToTarget("elbow_up");
            }, 2200 / Math.max(state.speed, 0.4));
        } else {
            showBanner(`${demo.name}: ${demo.description}`, "info");
            animateToAngles(demo.theta1, demo.theta2);
        }
    }

    function stopDemoSequence() {
        state.demoRunning = false;
        clearTimeout(state.demoTimer);
    }

    function startAutoDemoSequence() {
        stopDemoSequence();
        const sequence = ["straight", "vertical", "right_angle", "move_to_target", "unreachable"];
        state.demoRunning = true;
        state.demoStepIndex = 0;

        const playNext = () => {
            if (!state.demoRunning || state.isPaused) return;
            const id = sequence[state.demoStepIndex];
            runDemo(id);
            state.demoStepIndex = (state.demoStepIndex + 1) % sequence.length;
            state.demoTimer = setTimeout(playNext, 2600 / Math.max(state.speed, 0.4));
        };
        playNext();
    }

    function resetAll() {
        stopDemoSequence();
        hideBanner();
        Object.assign(state, {
            ...DEFAULTS,
            zoom: 1.0,
            panX: 0,
            panY: 0,
            trail: [],
            isPaused: false,
            highlightPart: "none",
            preferredConfig: "elbow_down",
        });
        document.querySelectorAll(".demo-chip").forEach((c) => c.classList.remove("active"));
        syncControlDisplays();
        animateToAngles(DEFAULTS.theta1, DEFAULTS.theta2);
    }

    function updateTourStep() {
        const step = TOUR_STEPS[state.tourIndex];
        el("tour-step-badge").textContent = `Step ${state.tourIndex + 1} of ${TOUR_STEPS.length}`;
        el("tour-title").textContent = step.title;
        el("tour-body").textContent = step.body;
        el("btn-tour-prev").disabled = state.tourIndex === 0;
        el("btn-tour-next").textContent = state.tourIndex === TOUR_STEPS.length - 1 ? "Finish" : "Next Step";
        state.highlightPart = step.highlight || "none";
        if (typeof step.action === "function") step.action();
    }

    // ------------------------- Event Listeners -------------------------
    function bindSliderAndNumber(slider, numInput, prop, isAngle = false) {
        const apply = (raw) => {
            const val = parseFloat(raw);
            if (!Number.isFinite(val)) return;
            if ((prop === "l1" || prop === "l2") && val <= 0) {
                showBanner("Arm lengths must be greater than 0.");
                return;
            }
            hideBanner();
            stopDemoSequence();
            state[prop] = val;
            if (isAngle) {
                state.isAnimating = false;
                if (prop === "theta1") state.animTheta1 = val;
                if (prop === "theta2") state.animTheta2 = val;
                const fk = localFK(state.l1, state.l2, state.animTheta1, state.animTheta2);
                addTrailPoint(fk.x2, fk.y2);
            }
            syncControlDisplays();
            scheduleBackendSync();
        };
        slider.addEventListener("input", () => apply(slider.value));
        numInput.addEventListener("change", () => apply(numInput.value));
    }

    function initEvents() {
        bindSliderAndNumber(inputs.sliderTheta1, inputs.inputTheta1, "theta1", true);
        bindSliderAndNumber(inputs.sliderTheta2, inputs.inputTheta2, "theta2", true);
        bindSliderAndNumber(inputs.sliderL1, inputs.inputL1, "l1");
        bindSliderAndNumber(inputs.sliderL2, inputs.inputL2, "l2");
        bindSliderAndNumber(inputs.sliderSpeed, inputs.inputSpeed, "speed");
        bindSliderAndNumber(inputs.sliderTx, inputs.inputTx, "targetX");
        bindSliderAndNumber(inputs.sliderTy, inputs.inputTy, "targetY");

        // Primary action buttons
        el("btn-move-target").addEventListener("click", () => moveToTarget(state.preferredConfig));
        el("btn-start-demo").addEventListener("click", startAutoDemoSequence);
        el("btn-pause").addEventListener("click", () => {
            state.isPaused = !state.isPaused;
            el("btn-pause").textContent = state.isPaused ? "Resume" : "Pause";
            if (state.isPaused) clearTimeout(state.demoTimer);
        });
        el("btn-reset").addEventListener("click", resetAll);
        el("btn-header-reset").addEventListener("click", resetAll);
        el("btn-clear-path").addEventListener("click", () => {
            state.trail = [];
            drawScene();
        });
        el("btn-dismiss-banner").addEventListener("click", hideBanner);

        // Theme toggle
        el("btn-theme-toggle").addEventListener("click", () => {
            const html = document.documentElement;
            const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
            html.setAttribute("data-theme", next);
            el("theme-icon").textContent = next === "dark" ? "☀️" : "🌙";
            drawScene();
        });

        // Show Calculations button
        el("btn-show-calc-header").addEventListener("click", () => {
            openMathPanel("calc");
            el("math-panel-body").scrollIntoView({ behavior: "smooth", block: "nearest" });
        });

        // Guided tutorial ("How It Works")
        el("btn-how-it-works").addEventListener("click", () => {
            state.tourOpen = true;
            state.tourIndex = 0;
            el("tour-card").classList.remove("hidden");
            updateTourStep();
        });
        el("btn-tour-close").addEventListener("click", () => {
            state.tourOpen = false;
            state.highlightPart = "none";
            el("tour-card").classList.add("hidden");
        });
        el("btn-tour-prev").addEventListener("click", () => {
            if (state.tourIndex > 0) {
                state.tourIndex -= 1;
                updateTourStep();
            }
        });
        el("btn-tour-next").addEventListener("click", () => {
            if (state.tourIndex < TOUR_STEPS.length - 1) {
                state.tourIndex += 1;
                updateTourStep();
            } else {
                state.tourOpen = false;
                state.highlightPart = "none";
                el("tour-card").classList.add("hidden");
            }
        });

        // Visual overlay toggles
        el("chk-vectors").addEventListener("change", (e) => { state.showVectors = e.target.checked; });
        el("chk-ghost").addEventListener("change", (e) => { state.showGhost = e.target.checked; });
        el("chk-ellipse").addEventListener("change", (e) => { state.showEllipse = e.target.checked; });

        // Elbow configuration buttons
        el("btn-elbow-down").addEventListener("click", () => moveToTarget("elbow_down"));
        el("btn-elbow-up").addEventListener("click", () => moveToTarget("elbow_up"));

        // Quick demo chips
        document.querySelectorAll(".demo-chip").forEach((chip) => {
            chip.addEventListener("click", () => runDemo(chip.dataset.demo));
        });

        // Zoom controls
        el("btn-zoom-in").addEventListener("click", () => {
            state.zoom = Math.min(3.0, state.zoom * 1.2);
            el("zoom-label").textContent = `${Math.round(state.zoom * 100)}%`;
        });
        el("btn-zoom-out").addEventListener("click", () => {
            state.zoom = Math.max(0.4, state.zoom / 1.2);
            el("zoom-label").textContent = `${Math.round(state.zoom * 100)}%`;
        });
        el("btn-fit-view").addEventListener("click", () => {
            state.zoom = 1.0;
            state.panX = 0;
            state.panY = 0;
            el("zoom-label").textContent = "100%";
        });

        // Canvas click-to-target, hover readout, drag-to-pan, wheel zoom
        canvas.addEventListener("mousedown", (e) => {
            state.isDragging = true;
            state.dragMoved = false;
            state.dragStartX = e.clientX;
            state.dragStartY = e.clientY;
            state.panStartX = state.panX;
            state.panStartY = state.panY;
        });
        window.addEventListener("mousemove", (e) => {
            const rect = canvas.getBoundingClientRect();
            if (e.target === canvas) {
                const w = canvasToWorld(e.clientX - rect.left, e.clientY - rect.top);
                el("canvas-cursor-readout").textContent = `Cursor: (${Math.round(w.x)}, ${Math.round(w.y)}) · Click to set target`;
            }
            if (!state.isDragging) return;
            const dx = e.clientX - state.dragStartX;
            const dy = e.clientY - state.dragStartY;
            if (Math.hypot(dx, dy) > 5) {
                state.dragMoved = true;
                state.panX = state.panStartX + dx;
                state.panY = state.panStartY + dy;
            }
        });
        window.addEventListener("mouseup", (e) => {
            if (!state.isDragging) return;
            state.isDragging = false;
            if (!state.dragMoved && e.target === canvas) {
                const rect = canvas.getBoundingClientRect();
                const w = canvasToWorld(e.clientX - rect.left, e.clientY - rect.top);
                setTargetValues(Math.round(w.x), Math.round(w.y));
                moveToTarget(state.preferredConfig);
            }
        });
        canvas.addEventListener("wheel", (e) => {
            e.preventDefault();
            const factor = e.deltaY < 0 ? 1.12 : 0.89;
            state.zoom = Math.max(0.4, Math.min(3.0, state.zoom * factor));
            el("zoom-label").textContent = `${Math.round(state.zoom * 100)}%`;
        }, { passive: false });

        // Bottom math panel tabs & collapse toggle
        el("btn-toggle-math").addEventListener("click", () => {
            const body = el("math-panel-body");
            const collapsed = body.classList.toggle("collapsed");
            el("btn-toggle-math").textContent = collapsed ? "Expand Panel" : "Collapse Panel";
            el("btn-toggle-math").setAttribute("aria-expanded", String(!collapsed));
        });
        document.querySelectorAll(".tab-btn").forEach((btn) => {
            btn.addEventListener("click", () => openMathPanel(btn.dataset.tab));
        });

        // Module 5 linear system solve button
        el("btn-solve-step").addEventListener("click", solveDifferentialStep);

        // Responsive resize
        window.addEventListener("resize", resizeCanvas);
    }

    // ------------------------- Boot -------------------------
    async function init() {
        syncControlDisplays();
        initEvents();
        resizeCanvas();

        try {
            const res = await fetch("/api/defaults");
            const payload = await res.json();
            if (payload.ok && Array.isArray(payload.demos)) {
                state.demos = payload.demos;
            }
        } catch {
            // Backend warning will show during analysis call
        }

        const fk = localFK(state.l1, state.l2, state.animTheta1, state.animTheta2);
        addTrailPoint(fk.x2, fk.y2);
        await fetchRobotAnalysis();
        requestAnimationFrame(animationLoop);
    }

    init();
})();

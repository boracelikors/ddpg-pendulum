"""Planar elbow (2-link) manipulator: Python port of the MATLAB model in matlab/.

Each function mirrors one MATLAB file; parameter values are copied from parat.m.
Joint angles are measured from the +x axis (q1) and relative to link 1 (q2);
gravity acts along -y.
"""
import numpy as np

# ---- simulation parameters (parat.m) ----
STEP_TIME = 0.001
STOP_TIME = 2.0
NO_OF_ITERATIONS = int(np.floor(STOP_TIME / STEP_TIME + 1))

# ---- link parameters (parat.m) ----
l1, lc1, w1, h1, m1 = 0.5, 0.25, 0.2, 0.1, 5.0
I1 = (1 / 12) * m1 * (l1**2 + w1**2)
l2, lc2, w2, h2, m2 = 0.4, 0.2, 0.1, 0.05, 4.0
I2 = (1 / 12) * m2 * (l2**2 + w2**2)

G_C = 9.81                                   # gravity constant
B = np.array([[5.4, 0.0], [0.0, 5.1]])       # viscous joint friction

# ---- wall parameters (parat.m) ----
X_WALL, B_WALL, K_WALL = 1.0, 3000.0, 100000.0

# ---- reference and initial state (parat.m) ----
Q_REF = np.array([1.0, 1.0])
Q0 = np.zeros(2)
Q_DOT0 = np.zeros(2)


def d_computation(theta):
    """Inertia matrix D(q)  (d_computation_fnc.m)."""
    cosq2 = np.cos(theta[1])
    D = np.zeros((2, 2))
    D[0, 0] = m1 * lc1**2 + m2 * (l1**2 + lc2**2 + 2 * l1 * lc2 * cosq2) + I1 + I2
    D[0, 1] = m2 * (lc2**2 + l1 * lc2 * cosq2) + I2
    D[1, 0] = D[0, 1]
    D[1, 1] = m2 * lc2**2 + I2
    return D


def c_computation(theta, theta_dot):
    """Centripetal / Coriolis matrix C(q, q_dot)  (c_computation_fnc.m)."""
    h = -m2 * l1 * lc2 * np.sin(theta[1])
    C = np.zeros((2, 2))
    C[0, 0] = h * theta_dot[1]
    C[0, 1] = h * (theta_dot[0] + theta_dot[1])
    C[1, 0] = -h * theta_dot[0]
    C[1, 1] = 0.0
    return C


def g_computation(theta):
    """Gravity torque vector g(q)  (g_computation_fnc.m)."""
    cosq1 = np.cos(theta[0])
    cosq12 = np.cos(theta[0] + theta[1])
    return np.array([
        ((m1 * lc1 + m2 * l1) * cosq1 + m2 * lc2 * cosq12) * G_C,
        m2 * lc2 * cosq12 * G_C,
    ])


def j_computation(theta):
    """Tool Jacobian J(q)  (j_computation_fnc.m)."""
    s1, c1 = np.sin(theta[0]), np.cos(theta[0])
    s12, c12 = np.sin(theta[0] + theta[1]), np.cos(theta[0] + theta[1])
    return np.array([
        [-l1 * s1 - l2 * s12, -l2 * s12],
        [l1 * c1 + l2 * c12, l2 * c12],
    ])


def forward_kinematics(theta):
    """Tool position [x, y]  (forward_kinematics_fnc.m)."""
    return np.array([
        l1 * np.cos(theta[0]) + l2 * np.cos(theta[0] + theta[1]),
        l1 * np.sin(theta[0]) + l2 * np.sin(theta[0] + theta[1]),
    ])


def inverse_kinematics(p_input):
    """Elbow-down IK  (inverse_kinematics_fnc.m). Returns [555, 555] if unreachable."""
    x, y = p_input
    d = (x**2 + y**2 - l1**2 - l2**2) / (2 * l1 * l2)
    if abs(d) > 1:
        return np.array([555.0, 555.0])
    theta2 = np.arctan2(np.sqrt(1 - d**2), d)
    theta1 = np.arctan2(y, x) - np.arctan2(l2 * np.sin(theta2), l1 + l2 * np.cos(theta2))
    return np.array([theta1, theta2])


def external_force(tool_pos, tool_vel):
    """Wall contact force on the tool  (external_force_computation_fnc.m).

    Spring-damper wall at x = X_WALL; the damper only acts while pushing in.
    Note: the arm reaches at most l1 + l2 = 0.9 m < X_WALL, so this is always zero
    for the parameters in parat.m. It is kept so the model matches the MATLAB code.
    """
    f_spring = K_WALL * (tool_pos[0] - X_WALL) if tool_pos[0] > X_WALL else 0.0
    f_damper = B_WALL * tool_vel[0] if (tool_pos[0] > X_WALL and tool_vel[0] > 0) else 0.0
    return np.array([f_spring + f_damper, 0.0])


def step(q, q_dot, tau, dt=STEP_TIME):
    """One simulation cycle of pd_tester.m with a given joint torque.

    Returns (q_next, q_dot_next, p_tool, F_E). Integration is semi-implicit Euler,
    exactly as in MATLAB: velocity first, then position with the new velocity.
    p_tool and F_E are evaluated at the state *before* the update (as logged in MATLAB).
    """
    D = d_computation(q)
    C = c_computation(q, q_dot)
    g = g_computation(q)
    J = j_computation(q)
    p_tool = forward_kinematics(q)
    v_tool = J @ q_dot
    F_E = external_force(p_tool, v_tool)
    q_dotdot = np.linalg.inv(D) @ (tau - C @ q_dot - B @ q_dot - g - J.T @ F_E)
    q_dot = q_dot + dt * q_dotdot
    q = q + dt * q_dot
    return q, q_dot, p_tool, F_E

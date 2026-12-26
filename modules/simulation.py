import numpy as np
from scipy.integrate import solve_ivp
from modules.musculoskeletal import hill_muscle_result

def run_elbow_simulation(biceps_activation, triceps_activation, target_angle_deg, load_kg, duration, n=300):
    """
    Educational single-DOF elbow model with a bounded joint controller.
    Muscle activation sliders define available agonist/antagonist torque capacity.
    A proportional-derivative command is limited by those capacities; the resulting
    muscle torque drives the joint dynamics.
    """
    t_eval = np.linspace(0.0, duration, n)
    inertia = 0.14 + 0.025 * load_kg
    r_biceps, r_triceps = 0.040, 0.025
    fmax_biceps, fmax_triceps = 150.0, 120.0
    target = np.deg2rad(np.clip(target_angle_deg, 0, 150))
    gravity_torque = 0.04 * load_kg
    damping = 0.85
    stiffness = 0.12
    kp, kd = 3.0, 1.8

    biceps_capacity = hill_muscle_result(
        biceps_activation, fmax_biceps, 1.0, 0.0, r_biceps
    )["active_force"] * r_biceps
    triceps_capacity = hill_muscle_result(
        triceps_activation, fmax_triceps, 1.0, 0.0, r_triceps
    )["active_force"] * r_triceps

    def rhs(t, y):
        q, qd = y
        error = target - q
        commanded_torque = kp * error - kd * qd
        muscle_torque = float(np.clip(commanded_torque, -triceps_capacity, biceps_capacity))
        passive_torque = -stiffness * q
        gravity = gravity_torque * np.cos(q)
        qdd = (muscle_torque + passive_torque - damping * qd - gravity) / inertia
        return [qd, qdd]

    sol = solve_ivp(rhs, (0, duration), [0.0, 0.0], t_eval=t_eval, rtol=1e-7, atol=1e-9)
    angle = np.rad2deg(sol.y[0])
    velocity = np.rad2deg(sol.y[1])
    angle = np.clip(angle, 0.0, 150.0)

    # Reconstruct the bounded muscle torque and corresponding muscle force for display.
    q = np.deg2rad(angle)
    qd = np.deg2rad(velocity)
    command = kp * (target - q) - kd * qd
    muscle_torque = np.clip(command, -triceps_capacity, biceps_capacity)
    biceps_torque = np.maximum(muscle_torque, 0.0)
    triceps_torque = np.maximum(-muscle_torque, 0.0)
    biceps_force = biceps_torque / r_biceps
    triceps_force = triceps_torque / r_triceps
    net_torque = muscle_torque - stiffness * q - damping * qd - gravity_torque * np.cos(q)

    return {
        "time": t_eval, "angle": angle, "angular_velocity": velocity,
        "biceps_force": biceps_force, "triceps_force": triceps_force,
        "net_torque": net_torque, "target_angle": float(target_angle_deg)
    }

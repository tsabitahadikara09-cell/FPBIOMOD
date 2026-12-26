import numpy as np

def force_length_factor(norm_length):
    """Gaussian active force-length relation; normalized to 1 at optimal length."""
    return float(np.exp(-((norm_length - 1.0) / 0.45) ** 2))

def force_velocity_factor(norm_velocity):
    """
    Smooth illustrative Hill-like force-velocity relation.
    Positive velocity = shortening; negative velocity = lengthening.
    """
    v = float(np.clip(norm_velocity, -1.0, 1.0))
    if v >= 0:
        return float(max(0.0, (1.0 - v) / (1.0 + 1.5 * v)))
    return float(min(1.5, 1.0 + 0.5 * (-v)))

def passive_force_factor(norm_length):
    """Passive force is negligible below slack length and rises exponentially above it."""
    stretch = max(0.0, float(norm_length) - 1.0)
    return float(0.05 * (np.exp(4.0 * stretch) - 1.0))

def hill_muscle_result(activation, fmax, norm_length, norm_velocity, moment_arm):
    fl = force_length_factor(norm_length)
    fv = force_velocity_factor(norm_velocity)
    active = float(np.clip(activation, 0, 1) * fmax * fl * fv)
    passive = float(fmax * passive_force_factor(norm_length))
    total = active + passive
    return {
        "length_factor": fl, "velocity_factor": fv,
        "active_force": active, "passive_force": passive,
        "total_force": total, "torque": total * moment_arm
    }

def activation_curve(target_activation, duration=5.0, tau=0.25, n=100):
    t = np.linspace(0, duration, n)
    a = target_activation * (1 - np.exp(-t / tau))
    return t, a

def force_length_curve():
    l = np.linspace(0.5, 1.5, 150)
    f = np.exp(-((l - 1.0) / 0.45) ** 2)
    return l, f

def force_velocity_curve():
    v = np.linspace(-1.0, 1.0, 150)
    f = np.array([force_velocity_factor(x) for x in v])
    return v, f

def torque_curve(force, moment_arm):
    return float(force * moment_arm)

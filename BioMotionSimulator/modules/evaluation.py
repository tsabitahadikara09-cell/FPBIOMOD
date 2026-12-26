import numpy as np
from modules.simulation import run_elbow_simulation

def evaluate_simulation(data):
    angle = np.asarray(data["angle"], dtype=float)
    time = np.asarray(data["time"], dtype=float)
    target = float(data.get("target_angle", angle[-1]))
    final = float(angle[-1])
    peak = float(np.max(angle))
    # Rise time: first time the response reaches 90% of target.
    threshold = 0.9 * target
    indices = np.where(angle >= threshold)[0] if target > 0 else np.array([], dtype=int)
    rise = float(time[indices[0]]) if len(indices) else float("inf")
    overshoot = max(0.0, (peak - target) / max(abs(target), 1e-9) * 100.0) if target else 0.0
    return {
        "final_angle": final, "target_angle": target, "peak_angle": peak,
        "rise_time": rise, "overshoot": overshoot,
        "steady_state_error": abs(target - final)
    }

def compare_scenarios(triceps_activation, target, load, duration):
    scenarios = {}
    for activation, label in [(0.35, "Aktivasi rendah (0.35)"), (0.60, "Aktivasi sedang (0.60)"), (0.85, "Aktivasi tinggi (0.85)")]:
        scenarios[label] = run_elbow_simulation(activation, triceps_activation, target, load, duration)
    return scenarios

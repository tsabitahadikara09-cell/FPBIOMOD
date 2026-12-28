"""First-order activation dynamics and stimulation delay."""
import numpy as np

def activation_step(previous, delayed_recruitment, dt=0.001, tr=0.020, tf=0.200):
    u = float(np.clip(delayed_recruitment, 0.0, 1.0))
    a = float(np.clip(previous, 0.0, 1.0))
    adot = ((u-a)*u)/tr + (u-a-(u-a)*u)/tf
    return float(np.clip(a + adot*dt, 0.0, 1.0))

def delayed_signal(signal, delay_samples):
    x = np.asarray(signal, dtype=float)
    if delay_samples <= 0: return x.copy()
    return np.concatenate([np.zeros(min(delay_samples, len(x))), x[:max(0, len(x)-delay_samples)]])[:len(x)]

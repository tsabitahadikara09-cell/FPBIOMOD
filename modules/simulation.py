"""FES-driven FCR wrist palmar-flexion simulation (1-DOF reduced model)."""
import numpy as np
from scipy.integrate import solve_ivp
from modules.musculoskeletal import hill_muscle_result
from modules.subject_parameters import get_subject_parameters
from modules.recruitment import recruitment_curve
from modules.activation_dynamics import activation_step
from modules.muscle_model import fcr_force
from modules.motion_equation import wrist_acceleration, wrist_passive_torque


def run_elbow_simulation(
    biceps_activation,
    triceps_activation,
    target_angle_deg,
    load_kg,
    duration,
    n=300
):
    """Simulasi gerakan elbow berbasis aktivasi otot."""

    t_eval = np.linspace(0.0, duration, n)

    inertia = 0.14 + 0.025 * load_kg
    r_biceps = 0.040
    r_triceps = 0.025

    fmax_biceps = 150.0
    fmax_triceps = 120.0

    target = np.deg2rad(np.clip(target_angle_deg, 0, 150))
    gravity_torque = 0.04 * load_kg

    damping = 0.85
    stiffness = 0.12
    kp = 3.0
    kd = 1.8

    biceps_capacity = (
        hill_muscle_result(
            biceps_activation,
            fmax_biceps,
            1.0,
            0.0,
            r_biceps
        )["active_force"] * r_biceps
    )

    triceps_capacity = (
        hill_muscle_result(
            triceps_activation,
            fmax_triceps,
            1.0,
            0.0,
            r_triceps
        )["active_force"] * r_triceps
    )

    def rhs(t, y):
        q, qd = y

        commanded_torque = kp * (target - q) - kd * qd

        muscle_torque = np.clip(
            commanded_torque,
            -triceps_capacity,
            biceps_capacity
        )

        passive_torque = -stiffness * q
        gravity = gravity_torque * np.cos(q)

        qdd = (
            muscle_torque
            + passive_torque
            - damping * qd
            - gravity
        ) / inertia

        return [qd, qdd]

    sol = solve_ivp(
        rhs,
        (0, duration),
        [0.0, 0.0],
        t_eval=t_eval,
        rtol=1e-7,
        atol=1e-9
    )

    angle = np.clip(np.rad2deg(sol.y[0]), 0.0, 150.0)
    velocity = np.rad2deg(sol.y[1])

    q = np.deg2rad(angle)
    qd = np.deg2rad(velocity)

    command = kp * (target - q) - kd * qd

    muscle_torque = np.clip(
        command,
        -triceps_capacity,
        biceps_capacity
    )

    biceps_torque = np.maximum(muscle_torque, 0.0)
    triceps_torque = np.maximum(-muscle_torque, 0.0)

    biceps_force = biceps_torque / r_biceps
    triceps_force = triceps_torque / r_triceps

    net_torque = (
        muscle_torque
        - stiffness * q
        - damping * qd
        - gravity_torque * np.cos(q)
    )

    return {
        "time": t_eval,
        "angle": angle,
        "angular_velocity": velocity,
        "biceps_force": biceps_force,
        "triceps_force": triceps_force,
        "net_torque": net_torque,
        "target_angle": float(target_angle_deg)
    }

def stimulation_profile(kind='Step Response', duration=30.0, dt=0.001, amplitude=1.0, start_time=None, end_time=None):
    t=np.arange(0.0,float(duration)+dt/2,dt); u=np.zeros_like(t)
    if kind=='Step Response':
        start=5.0 if start_time is None else float(start_time); end=25.0 if end_time is None else float(end_time)
        u[(t>=start)&(t<end)]=float(amplitude)
    elif kind=='Ramp Response':
        start=10.0 if start_time is None else float(start_time); end=float(duration) if end_time is None else float(end_time)
        mask=t>=start
        u[mask]=np.clip((t[mask]-start)/max(end-start,dt),0,1)*float(amplitude)
    elif kind=='Custom':
        start=0.0 if start_time is None else float(start_time); end=float(duration) if end_time is None else float(end_time)
        u[(t>=start)&(t<end)]=float(amplitude)
    else: raise ValueError('Unknown stimulation profile.')
    return t,u

def run_fes_simulation(subject_id=1, profile='Step Response', duration=30.0, amplitude=1.0,
                       frequency_hz=20.0, pulse_width_ms=0.2, dt=0.001,
                       start_time=None, end_time=None):
    p=get_subject_parameters(subject_id); t,u=stimulation_profile(profile,duration,dt,amplitude,start_time,end_time)
    n=len(t); stim_sample=np.zeros(n); period=max(1,int(round(1.0/max(frequency_hz,1e-6)/dt)))
    held=0.0
    for i in range(n):
        if i%period==0: held=u[i]
        stim_sample[i]=held
    recruited=recruitment_curve(stim_sample,subject_id)
    delay=max(0,int(round(p['dead_time_s']/dt)))
    delayed=np.concatenate([np.zeros(delay),recruited[:max(0,n-delay)]])[:n]
    activation=np.zeros(n); angle=np.zeros(n); velocity=np.zeros(n); force=np.zeros(n)
    active_torque=np.zeros(n); passive_torque=np.zeros(n); net_torque=np.zeros(n); muscle_length=np.zeros(n)
    # Semi-implicit Euler at the 1-ms integration interval used in the MATLAB generators.
    q=0.0; qd=0.0; a=0.0
    for i in range(n):
        a=activation_step(a,delayed[i],dt,p['Tr'],p['Tf'])
        m=fcr_force(a,q,qd); tau_a=m['force']*m['moment_arm']; tau_p=wrist_passive_torque(q,qd)
        qdd=wrist_acceleration(tau_a,q,qd)
        qd += qdd*dt; q += qd*dt
        # keep numerical integration within a broad physiologic simulation envelope
        q=float(np.clip(q,-0.35,1.35)); qd=float(np.clip(qd,-8,8))
        activation[i]=a; angle[i]=q; velocity[i]=qd; force[i]=m['force']; active_torque[i]=tau_a
        passive_torque[i]=tau_p; net_torque[i]=tau_a+tau_p; muscle_length[i]=m['length']
    return {"time":t,"stim":u,"stim_sampled":stim_sample,"recruitment":recruited,"delayed_recruitment":delayed,
            "activation":activation,"angle_rad":angle,"angle":np.rad2deg(angle),"angular_velocity":np.rad2deg(velocity),
            "force":force,"active_torque":active_torque,"passive_torque":passive_torque,"net_torque":net_torque,
            "muscle_length":muscle_length,"subject_id":int(subject_id),"profile":profile,
            "frequency_hz":float(frequency_hz),"pulse_width_ms":float(pulse_width_ms),"dt":float(dt)}

"""FCR Hill-type muscle model using constants in Musculoskeletal.m."""
import numpy as np
FCR = {"index": 8, "pcsa": 1.99, "fmax": 1.99*2.2*9.8, "lopt": 0.164,
       "rest_length": 0.19678, "vmax": 1.640, "moment_arm_coeff": (1.77, -0.081, -0.24, 0.05, 0.07, 0.04)}

def fcr_moment_arm(theta_rad):
    c=FCR['moment_arm_coeff']; q=float(theta_rad)
    return (c[0]+c[1]*q+c[2]*q**2+c[3]*q**3+c[4]*q**4+c[5]*q**5)/100.0

def fcr_muscle_length(theta_rad):
    q=float(theta_rad)
    # FCR wrist length change polynomial (Musculoskeletal.m, joint 6).
    lc=(-2.10-1.74*q+0.036*q*q+0.040*q**3)/100.0
    return FCR['rest_length'] + lc

def force_velocity_factor(velocity):
    vmax=FCR['vmax']; v=float(np.clip(velocity,-vmax,vmax))
    if v <= 0: return float((vmax-v)/(vmax+2.5*v))
    den=vmax-2.5*2.5*v
    return float(1.3-0.3*((vmax+2.5*v)/den)) if abs(den)>1e-9 else 1.3

def fcr_force(activation, theta_rad, angular_velocity):
    length=fcr_muscle_length(theta_rad)
    lf=max(0.0, 1.0-((length-FCR['lopt'])/(0.5*FCR['lopt']))**2)
    # FCR muscle velocity from the change in musculotendon length.
    eps=1e-5
    dldq=(fcr_muscle_length(theta_rad+eps)-fcr_muscle_length(theta_rad-eps))/(2*eps)
    muscle_velocity=dldq*float(angular_velocity)
    vf=force_velocity_factor(muscle_velocity)
    force=float(np.clip(activation,0,1))*FCR['fmax']*lf*vf
    return {"force": max(0.0,force), "length": length, "length_factor": lf,
            "velocity_factor": vf, "muscle_velocity": muscle_velocity,
            "moment_arm": fcr_moment_arm(theta_rad)}

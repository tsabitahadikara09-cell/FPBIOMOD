"""Reduced 1-DOF wrist palmar-flexion dynamics from the supplied 7-DOF model.
The full MATLAB MotionEquation.m is a coupled 7-DOF Lagrange system. This module
retains the wrist-6 FCR force/moment-arm and passive wrist parameters while
reducing the motion equation to the requested isolated 1-DOF wrist task.
"""
import numpy as np

def wrist_passive_torque(theta, omega):
    # PV row 12 in Musculoskeletal.m: [PEsh=12, PExm=100, MMax=12, K0=.33, B0=.1]
    pesh, pexm, mmax, k0, b0 = 12.0, 100.0, 12.0, 0.33, 0.1
    k1=mmax/np.exp(pesh); k2=pesh/pexm
    q=float(theta); qd=float(omega); base=0.0
    if q < base:
        return float(k0*(base-q)+k1*(np.exp(k2*(base-q))-1.0)-b0*qd)
    return float(k0*(base-q)-k1*(np.exp(k2*(q-base))-1.0)-b0*qd)

def wrist_acceleration(active_torque, theta, omega, inertia=0.000844, gravity_torque=0.53*9.8*0.04):
    # Distal hand inertia and mass/COM from SP in Musculoskeletal.m (ITh, Mh, lh).
    passive=wrist_passive_torque(theta,omega)
    gravity=-gravity_torque*np.sin(float(theta))
    return float((active_torque+passive+gravity)/max(float(inertia),1e-8))

import numpy as np
import plotly.graph_objects as go

def joint_positions_2d(angle_deg, upper_len=0.30, fore_len=0.26):
    """Return shoulder, elbow and wrist coordinates in a sagittal 2D plane."""
    q = np.deg2rad(angle_deg)
    shoulder = np.array([0.0, 0.0])
    elbow = np.array([upper_len, 0.0])
    # Angle is elbow flexion from the straight-arm configuration.
    wrist = elbow + fore_len * np.array([np.cos(q), np.sin(q)])
    return shoulder, elbow, wrist

def joint_positions_3d(angle_deg, upper_len=0.30, fore_len=0.26):
    shoulder = np.array([0.0, 0.0, 0.0])
    elbow = np.array([upper_len, 0.0, 0.0])
    q = np.deg2rad(angle_deg)
    wrist = elbow + fore_len * np.array([np.cos(q), 0.0, np.sin(q)])
    return elbow, wrist

def make_2d_arm_figure(angle_deg, upper_len=0.30, fore_len=0.26):
    s, e, w = joint_positions_2d(angle_deg, upper_len, fore_len)
    fig = go.Figure()
    fig.add_shape(type="circle", x0=s[0]-0.025, y0=s[1]-0.025, x1=s[0]+0.025, y1=s[1]+0.025,
                  fillcolor="#d9e8f6", line_color="#5aaeea")
    fig.add_trace(go.Scatter(x=[s[0], e[0]], y=[s[1], e[1]], mode="lines+markers",
        line=dict(color="#42a5f5", width=18), marker=dict(size=13, color="#eaf5ff", line=dict(color="#42a5f5", width=3)), name="Humerus"))
    fig.add_trace(go.Scatter(x=[e[0], w[0]], y=[e[1], w[1]], mode="lines+markers",
        line=dict(color="#ff9d66", width=18), marker=dict(size=13, color="#eaf5ff", line=dict(color="#ff9d66", width=3)), name="Forearm"))
    fig.add_trace(go.Scatter(x=[e[0]], y=[e[1]], mode="markers", marker=dict(size=14, color="#f7fbff"), name="Elbow"))
    fig.add_annotation(x=e[0]+0.12, y=e[1]+0.10, text=f"θ = {angle_deg:.0f}°", showarrow=False, font=dict(color="#5ce6d1", size=14))
    fig.update_layout(xaxis=dict(visible=False, range=[-0.12, 0.72], scaleanchor="y", scaleratio=1),
                      yaxis=dict(visible=False, range=[-0.22, 0.55]), showlegend=False)
    return fig

def make_3d_arm_figure(angle_deg, upper_len=0.30, fore_len=0.26):
    elbow, wrist = joint_positions_3d(angle_deg, upper_len, fore_len)
    shoulder = np.array([0., 0., 0.])
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=[shoulder[0], elbow[0]], y=[shoulder[1], elbow[1]], z=[shoulder[2], elbow[2]],
        mode="lines+markers", line=dict(color="#42a5f5", width=12), marker=dict(size=6, color="#eaf5ff"), name="Upper arm"))
    fig.add_trace(go.Scatter3d(x=[elbow[0], wrist[0]], y=[elbow[1], wrist[1]], z=[elbow[2], wrist[2]],
        mode="lines+markers", line=dict(color="#ff9d66", width=12), marker=dict(size=6, color="#eaf5ff"), name="Forearm"))
    fig.add_trace(go.Scatter3d(x=[elbow[0]], y=[elbow[1]], z=[elbow[2]], mode="markers",
        marker=dict(size=7, color="#5ce6d1"), name="Elbow joint"))
    fig.update_layout(scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
        xaxis=dict(backgroundcolor="#0b1b2d", gridcolor="#24445f", color="#9eb7cb"),
        yaxis=dict(backgroundcolor="#0b1b2d", gridcolor="#24445f", color="#9eb7cb"),
        zaxis=dict(backgroundcolor="#0b1b2d", gridcolor="#24445f", color="#9eb7cb"),
        aspectmode="data", camera=dict(eye=dict(x=1.6, y=1.5, z=1.2))))
    return fig

def motion_curves(start_deg, end_deg, duration, n=100):
    t = np.linspace(0, duration, n)
    # Smooth cubic interpolation (zero velocity at start and end).
    u = t / duration
    smooth = 3*u**2 - 2*u**3
    angle = start_deg + (end_deg - start_deg) * smooth
    velocity = np.gradient(angle, t)
    return t, angle, velocity

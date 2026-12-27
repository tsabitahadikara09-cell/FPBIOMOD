"""Procedural educational 3D wrist geometry for BioMotion Simulator."""
import math
import numpy as np
import plotly.graph_objects as go

BONE_COLOR = "#e9dfcf"


def _ellipsoid(center, radii, color, name, resolution=16):
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi, resolution)
    x = center[0] + radii[0] * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radii[1] * np.outer(np.ones_like(u), np.cos(v))
    z = center[2] + radii[2] * np.outer(np.sin(u), np.sin(v))
    return go.Surface(
        x=x, y=y, z=z, colorscale=[[0, color], [1, color]],
        showscale=False, opacity=1.0, name=name, hoverinfo="skip",
        lighting=dict(ambient=0.55, diffuse=0.82, specular=0.35, roughness=0.45),
    )


def _bone_segment(p0, p1, radius, name, sides=16):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    axis = p1 - p0
    norm = np.linalg.norm(axis)
    if norm <= 1e-10:
        return None
    axis /= norm
    helper = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(axis, helper)) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    vertices = []
    for point in (p0, p1):
        for idx in range(sides):
            angle = 2 * math.pi * idx / sides
            vertices.append(point + radius * (math.cos(angle) * u + math.sin(angle) * v))
    ii, jj, kk = [], [], []
    for idx in range(sides):
        nxt = (idx + 1) % sides
        ii.extend([idx, idx, idx + sides])
        jj.extend([nxt, nxt + sides, nxt])
        kk.extend([idx + sides, nxt + sides, nxt])
    return go.Mesh3d(
        x=[p[0] for p in vertices], y=[p[1] for p in vertices], z=[p[2] for p in vertices],
        i=ii, j=jj, k=kk, color=BONE_COLOR, name=name, hoverinfo="skip",
        lighting=dict(ambient=0.55, diffuse=0.82, specular=0.35, roughness=0.45),
    )


def _add_bone(fig, start, end, radius, name):
    mesh = _bone_segment(start, end, radius, name)
    if mesh is not None:
        fig.add_trace(mesh)
    fig.add_trace(_ellipsoid(start, (radius, radius, radius), BONE_COLOR, name))
    fig.add_trace(_ellipsoid(end, (radius, radius, radius), BONE_COLOR, name))


def _add_tendon(fig, points, color, name, width=7):
    pts = np.asarray(points, dtype=float)
    fig.add_trace(go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines",
        line=dict(color=color, width=width), name=name, hoverinfo="skip",
    ))


def build_wrist_figure(
    show_radius=True, show_ulna=True, show_carpals=True,
    show_metacarpals=True, show_phalanges=True,
    show_fcr=True, show_fcu=True, show_fcr_tendon=True,
    show_fcu_tendon=True, fcr_activation=70, fcu_activation=10,
):
    """Build the interactive wrist model. All geometry is generated in Python."""
    fig = go.Figure()

    if show_radius:
        _add_bone(fig, (-0.075, -0.62, 0.0), (-0.065, -0.035, 0.0), 0.035, "Radius")
        fig.add_trace(_ellipsoid((-0.065, -0.02, 0.0), (0.052, 0.055, 0.045), BONE_COLOR, "Radius distal end"))
    if show_ulna:
        _add_bone(fig, (0.075, -0.62, 0.0), (0.065, -0.045, 0.0), 0.027, "Ulna")
        fig.add_trace(_ellipsoid((0.065, -0.025, 0.0), (0.04, 0.045, 0.04), BONE_COLOR, "Ulna distal end"))

    if show_carpals:
        centers = [
            (-0.075, 0.025, 0.0), (-0.025, 0.045, 0.018), (0.025, 0.045, 0.018),
            (0.075, 0.025, 0.0), (-0.07, 0.095, 0.0), (-0.02, 0.105, 0.015),
            (0.03, 0.105, 0.015), (0.075, 0.09, 0.0),
        ]
        for idx, center in enumerate(centers, start=1):
            fig.add_trace(_ellipsoid(center, (0.031, 0.034, 0.029), BONE_COLOR, f"Carpal {idx}"))

    finger_x = [-0.15, -0.075, 0.0, 0.075, 0.15]
    if show_metacarpals:
        for idx, x in enumerate(finger_x):
            _add_bone(fig, (x * 0.55, 0.12, 0.0), (x, 0.34 if idx else 0.25, 0.0), 0.014, f"Metacarpal {idx + 1}")

    if show_phalanges:
        for idx, x in enumerate(finger_x):
            y = 0.34 if idx else 0.25
            lengths = [0.105, 0.085, 0.07] if idx else [0.10, 0.075]
            for part, length in enumerate(lengths, start=1):
                _add_bone(fig, (x, y, 0.0), (x, y + length, 0.0), 0.011 if part > 1 else 0.013,
                          f"Phalanx {idx + 1}-{part}")
                y += length + 0.012

    fcr_level = max(0.0, min(100.0, float(fcr_activation))) / 100.0
    fcu_level = max(0.0, min(100.0, float(fcu_activation))) / 100.0
    if show_fcr:
        radius = 0.026 + 0.012 * fcr_level
        fig.add_trace(_ellipsoid((-0.055, -0.31, 0.035), (radius, 0.22, 0.035), "#e52f50", "FCR Muscle"))
    if show_fcu:
        radius = 0.022 + 0.010 * fcu_level
        fig.add_trace(_ellipsoid((0.075, -0.32, 0.025), (radius, 0.20, 0.032), "#1769e8", "FCU Muscle"))
    if show_fcr_tendon:
        _add_tendon(fig, [(-0.055, -0.16, 0.05), (-0.055, -0.02, 0.05), (-0.075, 0.07, 0.045), (-0.075, 0.22, 0.035)], "#f2a8c4", "FCR Tendon")
    if show_fcu_tendon:
        _add_tendon(fig, [(0.075, -0.17, 0.045), (0.075, -0.02, 0.045), (0.09, 0.07, 0.04), (0.09, 0.22, 0.03)], "#9edfff", "FCU Tendon")

    fig.update_layout(
        height=650, margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(visible=False, range=[-0.38, 0.38]),
            yaxis=dict(visible=False, range=[-0.72, 0.78]),
            zaxis=dict(visible=False, range=[-0.13, 0.15]),
            aspectmode="manual", aspectratio=dict(x=0.72, y=1.55, z=0.42),
            camera=dict(eye=dict(x=1.55, y=-0.35, z=0.85), up=dict(x=0, y=1, z=0)),
        ),
        uirevision="biomotion-wrist-model",
    )
    return fig

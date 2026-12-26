import streamlit as st
import numpy as np
import plotly.graph_objects as go

from modules.motion_system import (
    make_2d_arm_figure, make_3d_arm_figure, motion_curves,
    joint_positions_2d, joint_positions_3d
)
from modules.musculoskeletal import (
    hill_muscle_result, activation_curve, force_length_curve,
    force_velocity_curve, torque_curve
)
from modules.simulation import run_elbow_simulation
from modules.evaluation import evaluate_simulation, compare_scenarios

st.set_page_config(page_title="BioMotion Simulator", page_icon="🦾", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #071321; color: #e8f1fb; }
[data-testid="stSidebar"] { background: #0b1b2d; border-right: 1px solid #1d3a53; }
[data-testid="stSidebar"] * { color: #e8f1fb !important; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1600px; }
h1, h2, h3 { color: #f1f7ff !important; }
p, label, .stMarkdown { color: #d7e4f2; }
div[data-testid="stMetric"] { background: #10243a; border: 1px solid #24445f; padding: 13px 15px; border-radius: 12px; }
div[data-testid="stMetricLabel"] { color: #9eb7cb !important; }
div[data-testid="stMetricValue"] { color: #5ce6d1 !important; }
.stButton > button { background: linear-gradient(90deg,#35d6c4,#5cebd7); color: #06202b; border: 0; border-radius: 9px; font-weight: 700; }
.stButton > button:hover { background: #8af5e7; color: #06202b; border: 0; }
div[data-baseweb="select"] > div, .stNumberInput input, .stTextInput input { background: #10243a; color: #e8f1fb; border-color: #31536e; }
div[data-testid="stTabs"] button { color: #d9e8f5; }
.panel { background: #0d2034; border: 1px solid #284965; border-radius: 13px; padding: 15px; }
.subtle { color: #91aabe; font-size: 0.88rem; }
.kicker { color: #5ce6d1; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; font-size: .75rem; }

/* Home dashboard refinement */
[data-testid="stSidebar"] { min-width: 185px; max-width: 185px; }
[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] > label { display:none; }
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] { gap: 5px; }
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {
    background: transparent; border-radius: 9px; padding: 7px 10px; margin: 0;
    border: 1px solid transparent; transition: all .15s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background: #132f43; border-color: #28566c;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg,#087c78,#126f70); border-color: #1b9d98;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label p {
    color: #eaf7ff !important; font-size: .82rem; font-weight: 600;
}
.home-shell {
    background: radial-gradient(circle at 82% 40%, rgba(0,164,220,.16), transparent 27%),
                linear-gradient(110deg,#0a1a2b 0%,#0b1b2e 58%,#0a2035 100%);
    border: 1px solid #24445f; border-radius: 16px; overflow: hidden;
    padding: 25px 27px 17px; min-height: 455px; position: relative;
    box-shadow: 0 12px 35px rgba(0,0,0,.18);
}
.home-eyebrow { color:#54e8dc; font-size:.68rem; letter-spacing:.13em; font-weight:800; margin-bottom:10px; }
.home-title { color:#eff7ff; font-size:2.15rem; line-height:1.1; font-weight:800; margin:0 0 9px 0; }
.home-subtitle { color:#e3eef8; font-size:1.05rem; line-height:1.35; font-weight:500; margin:0 0 10px; max-width:510px; }
.home-description { color:#c0d1df; font-size:.82rem; line-height:1.55; max-width:510px; margin-bottom:15px; }
.home-cta {
    display:inline-block; background:linear-gradient(90deg,#4de3d3,#31cbbd);
    color:#06212c !important; text-decoration:none; font-weight:800; font-size:.8rem;
    padding:10px 17px; border-radius:8px; box-shadow:0 4px 15px rgba(47,218,202,.16);
}
.home-cta:hover { background:#8af5e7; }
.home-hero-grid { display:grid; grid-template-columns:1.13fr .87fr; gap:8px; align-items:center; }
.home-figure { min-height:250px; display:flex; justify-content:center; align-items:center; }
.home-figure svg { width:100%; max-width:340px; height:auto; filter:drop-shadow(0 0 15px rgba(0,177,255,.25)); }
.home-feature-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-top:19px; }
.home-feature {
    min-height:105px; background:linear-gradient(145deg,rgba(22,52,78,.96),rgba(12,34,55,.96));
    border:1px solid #315978; border-radius:11px; padding:12px 13px; text-align:center;
}
.home-feature-icon { color:#53e5d7; font-size:1.45rem; line-height:1; margin-bottom:6px; }
.home-feature-title { color:#f0f7ff; font-size:.79rem; font-weight:800; margin-bottom:5px; }
.home-feature-desc { color:#b7cbdc; font-size:.68rem; line-height:1.4; }
@media (max-width: 850px) {
  .home-shell { padding:20px 17px; }
  .home-hero-grid { grid-template-columns:1fr; }
  .home-figure { min-height:150px; max-height:190px; }
  .home-feature-grid { grid-template-columns:1fr; }
  .home-title { font-size:1.7rem; }
}

</style>
""", unsafe_allow_html=True)

# ---------- Shared helpers ----------
def section_title(title, subtitle=None):
    st.markdown(f"<div class='kicker'>BIOMECHANICS WORKSPACE</div><h1 style='margin-bottom:0'>{title}</h1>", unsafe_allow_html=True)
    if subtitle:
        st.caption(subtitle)

def plotly_dark(fig, height=330):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(7,19,33,0.45)", font=dict(color="#dce9f6"),
        margin=dict(l=12, r=12, t=35, b=12), height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    fig.update_xaxes(gridcolor="#203a50", zerolinecolor="#31536e")
    fig.update_yaxes(gridcolor="#203a50", zerolinecolor="#31536e")
    return fig

def sidebar():
    st.sidebar.markdown("""
    <div style="display:flex;align-items:center;gap:10px;margin:3px 0 25px 2px;">
      <div style="font-size:30px;color:#5ce6d1;line-height:1;">♧</div>
      <div style="font-weight:800;color:#f1f7ff;font-size:15px;line-height:1.2;">
        BioMotion<br/>Simulator
      </div>
    </div>
    """, unsafe_allow_html=True)
    pages = ["Home", "Motion System", "Musculoskeletal", "Simulation", "Results"]
    choice = st.sidebar.radio("NAVIGATION", pages, index=0, label_visibility="collapsed")
    return choice

page = sidebar()

# ---------- HOME ----------
if page == "Home":
    # Decorative anatomical illustration is inline SVG so it does not depend on
    # external image hosting and works after deployment to Streamlit Cloud.
    anatomy_svg = """
    <svg viewBox="0 0 360 390" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Ilustrasi anatomi tubuh manusia">
      <defs>
        <linearGradient id="bone" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#a6f4ff"/><stop offset=".48" stop-color="#25aeea"/><stop offset="1" stop-color="#075caa"/>
        </linearGradient>
        <linearGradient id="muscle" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#ffb27b"/><stop offset="1" stop-color="#e75b52"/>
        </linearGradient>
        <filter id="glow"><feGaussianBlur stdDeviation="4" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
      </defs>
      <g fill="none" stroke="url(#bone)" stroke-linecap="round" stroke-linejoin="round" filter="url(#glow)">
        <!-- head and neck -->
        <path stroke-width="5" d="M190 22 C165 15 145 32 143 57 C140 79 151 98 169 104 L171 125 L203 126 L205 100 C221 85 226 56 215 36 C209 27 200 23 190 22Z"/>
        <path stroke-width="2" d="M151 57 Q175 42 215 55 M151 72 Q180 61 218 71 M161 88 Q184 82 210 88 M173 105 L174 124 M201 104 L201 124"/>
        <!-- rib cage and spine -->
        <path stroke-width="6" d="M173 126 L160 151 L151 192 L157 230 L177 254 L213 252 L234 230 L237 191 L225 151 L204 126"/>
        <path stroke-width="3" d="M188 126 L188 246 M168 145 Q188 132 210 145 Q224 157 222 170 Q188 182 163 169 Q159 157 168 145Z"/>
        <path stroke-width="3" d="M160 177 Q188 192 229 177 M157 190 Q188 207 233 190 M158 204 Q190 220 233 204 M164 220 Q190 235 227 220"/>
        <path stroke-width="5" d="M176 250 L171 290 L174 335 M211 250 L216 290 L212 335"/>
        <!-- pelvis -->
        <path stroke-width="5" d="M173 249 Q151 256 147 277 L165 300 L190 306 L217 299 L236 276 Q230 256 211 249"/>
        <!-- left arm -->
        <path stroke-width="7" d="M160 143 L128 165 L100 203 L76 234"/>
        <path stroke-width="5" d="M128 165 L116 181 L98 204 L87 220"/>
        <path stroke-width="4" d="M76 234 L64 248 M76 234 L80 251 M76 234 L91 244"/>
        <!-- right arm -->
        <path stroke-width="8" d="M226 145 L256 164 L277 201 L297 235"/>
        <path stroke-width="5" d="M256 164 L267 183 L280 203 L290 222"/>
        <path stroke-width="4" d="M297 235 L308 249 M297 235 L292 253 M297 235 L282 246"/>
        <!-- legs -->
        <path stroke-width="8" d="M171 294 L159 342 L149 383 M216 294 L229 342 L239 383"/>
        <path stroke-width="5" d="M159 342 L149 383 M229 342 L239 383"/>
      </g>
      <g fill="none" stroke="url(#muscle)" stroke-width="9" stroke-linecap="round" opacity=".95" filter="url(#glow)">
        <path d="M239 158 Q259 163 269 185 L282 207"/>
        <path d="M252 170 Q268 183 276 203"/>
      </g>
      <g fill="#5ce6d1">
        <circle cx="188" cy="126" r="4"/><circle cx="256" cy="164" r="4"/><circle cx="280" cy="203" r="4"/>
      </g>
    </svg>
    """

    st.markdown(f"""
    <div class="home-shell">
      <div class="home-hero-grid">
        <div>
          <div class="home-eyebrow">INTERACTIVE BIOMECHANICS PLATFORM</div>
          <h1 class="home-title">BioMotion Simulator</h1>
          <div class="home-subtitle">Interactive 2D &amp; 3D Motion System and<br/>Musculoskeletal Modelling</div>
          <div class="home-description">
            Aplikasi simulasi biomekanika manusia untuk memodelkan sistem gerak (2D &amp; 3D)
            dan sistem muskuloskeletal, serta menganalisis hubungan aktivasi otot, gaya otot,
            torsi sendi, dan gerakan yang dihasilkan.
          </div>
          <a class="home-cta" href="#home-modules">Mulai Simulasi&nbsp; →</a>
        </div>
        <div class="home-figure">{anatomy_svg}</div>
      </div>
      <div class="home-feature-grid" id="home-modules">
        <div class="home-feature">
          <div class="home-feature-icon">〽</div>
          <div class="home-feature-title">Motion System<br/>Modelling</div>
          <div class="home-feature-desc">Pemodelan &amp; simulasi gerakan 2D dan 3D</div>
        </div>
        <div class="home-feature">
          <div class="home-feature-icon">♧</div>
          <div class="home-feature-title">Musculoskeletal<br/>Modelling</div>
          <div class="home-feature-desc">Pemodelan gaya otot, torsi sendi, dan dinamika</div>
        </div>
        <div class="home-feature">
          <div class="home-feature-icon">▥</div>
          <div class="home-feature-title">Simulation &amp;<br/>Analysis</div>
          <div class="home-feature-desc">Integrasi model gerak dan otot serta analisis hasil</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

# ---------- MOTION SYSTEM ----------
elif page == "Motion System":
    section_title("Motion System Modelling", "Simulasi kinematika anggota tubuh dalam bidang 2D dan ruang 3D.")
    mode = st.segmented_control("Mode simulasi", ["2D Simulation", "3D Simulation"], default="2D Simulation")
    a, b, c = st.columns([0.9, 1.35, 1.0], gap="medium")
    with a:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("### Parameter gerakan")
        limb = st.selectbox("Anggota tubuh", ["Upper Limb (Lengan)"])
        movement = st.selectbox("Jenis gerakan", ["Elbow Flexion – Extension"])
        start_deg = st.slider("Sudut awal (°)", 0, 150, 0)
        end_deg = st.slider("Sudut akhir (°)", 0, 150, 120)
        duration = st.slider("Durasi (s)", 1.0, 10.0, 5.0, 0.5)
        upper_len = st.slider("Panjang humerus (m)", 0.20, 0.40, 0.30, 0.01)
        fore_len = st.slider("Panjang forearm (m)", 0.18, 0.36, 0.26, 0.01)
        run_motion = st.button("▶ Jalankan Simulasi", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    theta = np.linspace(start_deg, end_deg, 100)
    t = np.linspace(0, duration, 100)
    if mode == "2D Simulation":
        with b:
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.markdown("### Visualisasi gerakan 2D")
            chosen = end_deg if run_motion or "motion_angle" not in st.session_state else st.session_state["motion_angle"]
            st.plotly_chart(plotly_dark(make_2d_arm_figure(chosen, upper_len, fore_len), 390), use_container_width=True, config={"displayModeBar": False})
            st.markdown("</div>", unsafe_allow_html=True)
        with c:
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.markdown("### Informasi gerakan")
            st.metric("Sudut target", f"{end_deg:.1f}°")
            st.metric("Rentang gerak", f"{abs(end_deg-start_deg):.1f}°")
            st.metric("Kecepatan rata-rata", f"{abs(end_deg-start_deg)/duration:.1f} °/s")
            st.markdown("### Grafik hasil")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=t, y=np.linspace(start_deg,end_deg,100), name="Sudut sendi", line=dict(color="#45e4d2", width=3)))
            fig.update_layout(xaxis_title="Waktu (s)", yaxis_title="Sudut (°)")
            st.plotly_chart(plotly_dark(fig, 250), use_container_width=True, config={"displayModeBar": False})
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        with b:
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.markdown("### Visualisasi gerakan 3D")
            st.plotly_chart(plotly_dark(make_3d_arm_figure(end_deg, upper_len, fore_len), 390), use_container_width=True, config={"displayModeBar": False})
            st.markdown("</div>", unsafe_allow_html=True)
        with c:
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.markdown("### Informasi gerakan")
            elbow, wrist = joint_positions_3d(end_deg, upper_len, fore_len)
            st.metric("Sudut siku", f"{end_deg:.1f}°")
            st.write(f"Posisi siku: ({elbow[0]:.2f}, {elbow[1]:.2f}, {elbow[2]:.2f}) m")
            st.write(f"Posisi pergelangan: ({wrist[0]:.2f}, {wrist[1]:.2f}, {wrist[2]:.2f}) m")
            st.markdown("**Lintasan ujung lengan bawah**")
            positions = [joint_positions_3d(x, upper_len, fore_len)[1] for x in theta]
            arr = np.array(positions)
            fig = go.Figure(go.Scatter3d(x=arr[:,0], y=arr[:,1], z=arr[:,2], mode="lines", line=dict(color="#45e4d2", width=6)))
            fig.update_layout(scene=dict(xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)"))
            st.plotly_chart(plotly_dark(fig, 250), use_container_width=True, config={"displayModeBar": False})
            st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Catatan: visualisasi ini menggunakan model lengan 2-segmen sederhana dengan sendi siku sebagai satu derajat kebebasan.")

# ---------- MUSCULOSKELETAL ----------
elif page == "Musculoskeletal":
    section_title("Musculoskeletal Modelling", "Model gaya otot Hill-Type sederhana untuk mempelajari aktivasi, panjang, kecepatan, dan torsi.")
    tab1, tab2, tab3, tab4 = st.tabs(["Model Otot", "Length–Force", "Velocity–Force", "Joint Torque"])
    with tab1:
        x, y, z = st.columns([0.9, 1.2, 1.0], gap="medium")
        with x:
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.markdown("### Parameter otot")
            activation = st.slider("Aktivasi otot (a)", 0.0, 1.0, 0.60, 0.05)
            fmax = st.number_input("Gaya maksimum (N)", 100.0, 3000.0, 1500.0, 50.0)
            norm_length = st.slider("Panjang otot relatif (l/l₀)", 0.5, 1.5, 1.0, 0.05)
            norm_velocity = st.slider("Kecepatan kontraksi relatif (v/vmax)", -1.0, 1.0, 0.0, 0.05)
            moment_arm = st.slider("Moment arm (m)", 0.01, 0.08, 0.04, 0.005)
            st.markdown("</div>", unsafe_allow_html=True)
        result = hill_muscle_result(activation, fmax, norm_length, norm_velocity, moment_arm)
        with y:
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.markdown("### Hill-Type Muscle Model")
            st.latex(r"F_{active}=aF_{max}f_l(l)f_v(v)")
            st.latex(r"F_{total}=F_{active}+F_{passive}")
            st.markdown("**Komponen model**")
            st.markdown("""
            <div style="display:flex;gap:8px;align-items:center;justify-content:center;margin:18px 0;">
              <div style="border:1px solid #5ce6d1;border-radius:9px;padding:12px;text-align:center;min-width:88px;">
                <b>CE</b><br/><small>Contractile<br/>Element</small>
              </div>
              <div style="color:#5ce6d1;font-size:22px;">—</div>
              <div style="border:1px solid #5ce6d1;border-radius:9px;padding:12px;text-align:center;min-width:88px;">
                <b>SE</b><br/><small>Series Elastic<br/>Element</small>
              </div>
            </div>
            <div style="border:1px solid #36536b;border-radius:9px;padding:10px;text-align:center;">
              <b>PE · Parallel Elastic Element</b><br/><small>Komponen elastis paralel terhadap elemen kontraktil</small>
            </div>
            """, unsafe_allow_html=True)
            st.caption("Skema konseptual Hill-type muscle model: elemen kontraktil (CE), elastis seri (SE), dan elastis paralel (PE).")
            st.markdown("</div>", unsafe_allow_html=True)
        with z:
            st.markdown("<div class='panel'>", unsafe_allow_html=True)
            st.markdown("### Hasil perhitungan")
            st.metric("Gaya aktif", f"{result['active_force']:.1f} N")
            st.metric("Gaya pasif", f"{result['passive_force']:.1f} N")
            st.metric("Gaya total", f"{result['total_force']:.1f} N")
            st.metric("Torsi", f"{result['torque']:.2f} N·m")
            st.markdown("### Respons aktivasi")
            tt, aa = activation_curve(activation)
            fig = go.Figure(go.Scatter(x=tt, y=aa, line=dict(color="#45e4d2", width=3), name="Aktivasi"))
            fig.update_layout(xaxis_title="Waktu (s)", yaxis_title="Aktivasi")
            st.plotly_chart(plotly_dark(fig, 220), use_container_width=True, config={"displayModeBar": False})
            st.markdown("</div>", unsafe_allow_html=True)
    with tab2:
        st.markdown("### Length–Force Relationship")
        lengths, forces = force_length_curve()
        fig = go.Figure(go.Scatter(x=lengths, y=forces, line=dict(color="#45e4d2", width=3), fill="tozeroy"))
        fig.add_vline(x=1.0, line_dash="dash", line_color="#f6b95f")
        fig.update_layout(xaxis_title="Panjang otot relatif (l/l₀)", yaxis_title="Gaya aktif relatif")
        st.plotly_chart(plotly_dark(fig, 420), use_container_width=True)
        st.info("Model ilustratif menggunakan kurva Gaussian yang mencapai puncak pada panjang optimal l/l₀ = 1.")
    with tab3:
        st.markdown("### Force–Velocity Relationship")
        velocities, forces = force_velocity_curve()
        fig = go.Figure(go.Scatter(x=velocities, y=forces, line=dict(color="#b58cff", width=3)))
        fig.update_layout(xaxis_title="Kecepatan kontraksi relatif (v/vmax)", yaxis_title="Gaya aktif relatif")
        st.plotly_chart(plotly_dark(fig, 420), use_container_width=True)
        st.info("Kurva konsentris dan eksentris disederhanakan untuk demonstrasi hubungan gaya–kecepatan.")
    with tab4:
        st.markdown("### Joint Torque")
        q = st.slider("Sudut siku (°)", 0, 150, 90)
        f = st.slider("Gaya otot (N)", 0, 2000, 900, 25)
        r = st.slider("Moment arm (m)", 0.01, 0.08, 0.04, 0.005)
        torque = torque_curve(f, r)
        st.metric("Torsi otot", f"{torque:.2f} N·m")
        st.latex(r"\tau = F \times r")
        st.caption(f"Sudut sendi saat ini: {q}°. Untuk model sederhana, moment arm dianggap konstan.")

# ---------- SIMULATION ----------
elif page == "Simulation":
    section_title("Simulation & Analysis", "Integrasi model otot dan dinamika sendi siku untuk menghasilkan respons gerakan.")
    p, v, r = st.columns([0.9, 1.15, 1.0], gap="medium")
    with p:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("### Skenario simulasi")
        a_b = st.slider("Aktivasi biceps", 0.0, 1.0, 0.70, 0.05)
        a_t = st.slider("Aktivasi triceps", 0.0, 1.0, 0.10, 0.05)
        target = st.slider("Sudut target (°)", 0, 140, 110)
        mass = st.slider("Massa beban tangan (kg)", 0.0, 5.0, 0.5, 0.1)
        duration = st.slider("Durasi simulasi (s)", 1.0, 10.0, 5.0, 0.5)
        run = st.button("▶ Jalankan Simulasi", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    if run or "simulation_data" not in st.session_state:
        data = run_elbow_simulation(a_b, a_t, target, mass, duration)
        st.session_state["simulation_data"] = data
        st.session_state["simulation_inputs"] = dict(a_b=a_b, a_t=a_t, target=target, mass=mass, duration=duration)
    data = st.session_state["simulation_data"]
    with v:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("### Visualisasi posisi akhir")
        st.plotly_chart(plotly_dark(make_2d_arm_figure(float(data["angle"][-1]), 0.30, 0.26), 390), use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)
    with r:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("### Hasil simulasi")
        st.metric("Sudut akhir", f"{data['angle'][-1]:.1f}°")
        st.metric("Gaya biceps (akhir)", f"{data['biceps_force'][-1]:.1f} N")
        st.metric("Torsi bersih (akhir)", f"{data['net_torque'][-1]:.2f} N·m")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=data["time"], y=data["angle"], name="Sudut (°)", line=dict(color="#45e4d2", width=3)))
        fig.add_trace(go.Scatter(x=data["time"], y=data["net_torque"], name="Torsi bersih (N·m)", yaxis="y2", line=dict(color="#b58cff", width=2)))
        fig.update_layout(xaxis_title="Waktu (s)", yaxis=dict(title="Sudut (°)"), yaxis2=dict(title="Torsi (N·m)", overlaying="y", side="right"))
        st.plotly_chart(plotly_dark(fig, 270), use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)
    st.caption("Model dinamika satu sendi dengan parameter lumped sederhana. Hasil merupakan simulasi edukasional, bukan prediksi klinis.")

# ---------- RESULTS ----------
elif page == "Results":
    section_title("Results & Evaluation", "Ringkasan simulasi, perbandingan skenario aktivasi, dan evaluasi respons.")
    if "simulation_data" not in st.session_state:
        st.info("Jalankan simulasi terlebih dahulu pada halaman **Simulation** untuk mengisi hasil aktual.")
    else:
        data = st.session_state["simulation_data"]
        metrics = evaluate_simulation(data)
        t1, t2, t3 = st.tabs(["Ringkasan Hasil", "Perbandingan Skenario", "Evaluasi Model"])
        with t1:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Sudut akhir", f"{metrics['final_angle']:.1f}°")
            c2.metric("Rise time", f"{metrics['rise_time']:.2f} s" if np.isfinite(metrics["rise_time"]) else "N/A")
            c3.metric("Overshoot", f"{metrics['overshoot']:.1f}%")
            c4.metric("Steady-state error", f"{metrics['steady_state_error']:.1f}°")
            left, right = st.columns([1, 1.5])
            with left:
                st.markdown("<div class='panel'>", unsafe_allow_html=True)
                st.markdown("### Ringkasan simulasi")
                st.write(f"Sudut akhir: **{metrics['final_angle']:.2f}°**")
                st.write(f"Sudut target: **{metrics['target_angle']:.2f}°**")
                st.write(f"Gaya biceps maksimum: **{np.max(data['biceps_force']):.1f} N**")
                st.write(f"Gaya triceps maksimum: **{np.max(data['triceps_force']):.1f} N**")
                st.write(f"Torsi bersih maksimum: **{np.max(np.abs(data['net_torque'])):.2f} N·m**")
                st.markdown("</div>", unsafe_allow_html=True)
            with right:
                fig = go.Figure(go.Scatter(x=data["time"], y=data["angle"], line=dict(color="#45e4d2", width=3), name="Sudut aktual"))
                fig.add_hline(y=metrics["target_angle"], line_dash="dash", line_color="#f6b95f", annotation_text="Target")
                fig.update_layout(xaxis_title="Waktu (s)", yaxis_title="Sudut (°)")
                st.plotly_chart(plotly_dark(fig, 340), use_container_width=True)
        with t2:
            base = st.session_state.get("simulation_inputs", dict(a_b=0.7, a_t=0.1, target=110, mass=0.5, duration=5.0))
            scenarios = compare_scenarios(base["a_t"], base["target"], base["mass"], base["duration"])
            fig = go.Figure()
            for label, scenario in scenarios.items():
                fig.add_trace(go.Scatter(x=scenario["time"], y=scenario["angle"], name=label, line=dict(width=3)))
            fig.update_layout(xaxis_title="Waktu (s)", yaxis_title="Sudut siku (°)")
            st.plotly_chart(plotly_dark(fig, 420), use_container_width=True)
            st.caption("Perbandingan menggunakan tiga tingkat aktivasi biceps dengan parameter lain dibuat tetap.")
        with t3:
            st.markdown("### Evaluasi model")
            st.write("Metrik dihitung dari respons sudut sendi hasil simulasi terhadap target yang ditentukan.")
            st.write(f"- **Rise time:** {metrics['rise_time']:.2f} s" if np.isfinite(metrics["rise_time"]) else "- **Rise time:** belum mencapai 90% target.")
            st.write(f"- **Overshoot:** {metrics['overshoot']:.2f}%")
            st.write(f"- **Steady-state error:** {metrics['steady_state_error']:.2f}°")
            st.write(f"- **Peak angle:** {metrics['peak_angle']:.2f}°")
            st.warning("Evaluasi ini berlaku untuk model matematis sederhana yang digunakan. Validasi eksperimental diperlukan sebelum interpretasi fisiologis atau klinis.")

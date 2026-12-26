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
    st.sidebar.markdown("## 🦾 BioMotion\n### Simulator")
    st.sidebar.markdown("<div class='subtle'>Interactive motion & muscle modelling</div>", unsafe_allow_html=True)
    pages = ["Home", "Motion System", "Musculoskeletal", "Simulation", "Results"]
    choice = st.sidebar.radio("NAVIGATION", pages, index=0, label_visibility="visible")
    st.sidebar.divider()
    st.sidebar.caption("FINAL EXAM PROJECT")
    st.sidebar.caption("2D / 3D • Hill-Type Muscle • Dynamics")
    return choice

page = sidebar()

# ---------- HOME ----------
if page == "Home":
    st.markdown("<div class='kicker'>INTERACTIVE BIOMECHANICS PLATFORM</div>", unsafe_allow_html=True)
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.title("BioMotion Simulator")
        st.subheader("Interactive 2D & 3D Motion System and Musculoskeletal Modelling")
        st.write(
            "Platform simulasi biomekanika untuk mempelajari bagaimana gerakan anggota tubuh "
            "terbentuk dari kinematika, aktivasi otot, gaya otot, dan torsi sendi."
        )
        if st.button("Mulai Simulasi  →", use_container_width=True):
            st.session_state["nav_hint"] = "Motion System"
            st.info("Pilih **Motion System** pada navigasi sidebar untuk memulai.")
        st.markdown("#### Modul utama")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("<div class='panel'><h3>〽 Motion System</h3><p class='subtle'>Pemodelan gerakan 2D dan 3D serta kinematika sendi.</p></div>", unsafe_allow_html=True)
        with c2:
            st.markdown("<div class='panel'><h3>♧ Musculoskeletal</h3><p class='subtle'>Aktivasi otot, gaya otot, dan torsi sendi.</p></div>", unsafe_allow_html=True)
        with c3:
            st.markdown("<div class='panel'><h3>▥ Simulation</h3><p class='subtle'>Integrasi model dan analisis respons gerakan.</p></div>", unsafe_allow_html=True)
    with right:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        fig = make_3d_arm_figure(110, 0.34, 0.30)
        st.plotly_chart(plotly_dark(fig, 460), use_container_width=True, config={"displayModeBar": False})
        st.markdown("<p class='subtle'>Model ilustratif lengan atas dan bawah. Parameter antropometri dapat diubah pada halaman Motion System.</p></div>", unsafe_allow_html=True)
    st.divider()
    st.markdown("### Alur pemodelan")
    steps = st.columns(4)
    for col, n, title, desc in zip(
        steps, ["01", "02", "03", "04"],
        ["Input parameter", "Model matematis", "Simulasi", "Evaluasi"],
        ["Sudut, panjang segmen, dan massa", "Kinematika dan model otot", "Gerakan serta gaya terhadap waktu", "Grafik dan metrik respons"]
    ):
        with col:
            st.markdown(f"<div class='panel'><div class='kicker'>{n}</div><h3>{title}</h3><p class='subtle'>{desc}</p></div>", unsafe_allow_html=True)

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

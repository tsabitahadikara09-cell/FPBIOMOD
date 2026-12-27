# BioMotion Simulator

Streamlit application for an educational final-exam project covering:
- 2D and 3D elbow motion kinematics
- Hill-type muscle force modelling
- Single-degree-of-freedom elbow dynamics
- Simulation result evaluation and scenario comparison

## Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Upload this project to a GitHub repository.
2. In Streamlit Community Cloud, select **New app**.
3. Choose the repository, branch, and `app.py`.
4. Deploy.

## Project structure

```text
BioMotionSimulator/
├── app.py
├── requirements.txt
├── README.md
└── modules/
    ├── __init__.py
    ├── motion_system.py
    ├── musculoskeletal.py
    ├── simulation.py
    └── evaluation.py
```

## Model scope and limitations

This is a simplified, educational single-joint elbow model. The 2D/3D visuals use two rigid segments, and the dynamics use lumped inertia, constant muscle activation during each run, simplified muscle force-length/force-velocity factors, fixed moment arms, passive stiffness, damping, and a simple load torque. The values are illustrative and should not be interpreted as patient-specific or clinically validated predictions.

For a more advanced model, add subject-specific anthropometry, measured muscle parameters, angle-dependent moment arms, activation dynamics, joint constraints, and validation against experimental motion-capture or dynamometer data.


## Struktur kode

- `app.py` berisi seluruh frontend, CSS, sidebar, navigasi, dan layout Streamlit.
- `modules/motion_system.py` menangani visualisasi gerakan 2D.
- `modules/musculoskeletal.py` menangani model otot dan torsi.
- `modules/simulation.py` menangani simulasi gerakan.
- `modules/model_3d.py` membangun model pergelangan tangan 3D secara prosedural.
- `modules/evaluation.py` menangani evaluasi hasil.
- `modules/home.py` disediakan untuk logika backend khusus Home.

Motion System hanya menampilkan simulasi 2D. Model anatomi pergelangan tangan berada pada halaman sidebar tersendiri bernama `3D Model`.

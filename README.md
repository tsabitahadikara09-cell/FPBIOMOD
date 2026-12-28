# BioMotion Simulator — FES–FCR Wrist Model

Streamlit educational simulator for the wrist palmar-flexion response to functional electrical stimulation (FES) of the Flexor Carpi Radialis (FCR).

## UI pages

- **Home** — original dashboard and visual identity retained.
- **Subject & Recruitment** — 16 subject recruitment parameters transcribed from `SubjectParam.m` and FCR recruitment curve from `RecruitmentCurve.m`.
- **Musculoskeletal Model** — FCR muscle length, force-length/force-velocity factors, moment arm, force and active torque.
- **FES Simulation** — Step, Ramp and Custom stimulation; delayed recruitment, activation dynamics, FCR force, torque and wrist response.
- **3D Model** — existing procedural 3D wrist anatomy page retained.
- **Results & Validation** — simulation response and comparison against MATLAB-generated Step/Ramp CSV files using MAE and RMSE.

## Project structure

```text
FPBIOMOD/
├── app.py
├── modules/
│   ├── activation_dynamics.py
│   ├── evaluation.py
│   ├── home.py
│   ├── model_3d.py
│   ├── motion_equation.py
│   ├── motion_system.py
│   ├── muscle_model.py
│   ├── musculoskeletal.py
│   ├── recruitment.py
│   ├── simulation.py
│   ├── subject_parameters.py
│   └── validation.py
├── data/
│   ├── Step Response Subject 1, FCR.csv
│   └── Ramp Response Subject 1, FCR.csv
├── anatomy_file/anatomy_path/rb.png
├── requirements.txt
└── README.md
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Model scope and limitation

The subject recruitment parameters, FCR index (8), stimulation delay, activation time constants, stimulation sampling interval and reference CSV structure are based on the supplied MATLAB project. The current Python motion implementation is a **reduced-order 1-DOF wrist palmar-flexion model**. The supplied MATLAB `MotionEquation.m` describes a coupled 7-DOF Lagrange system; this project does not claim a full equation-by-equation port of that 7-DOF model. The 3D wrist visualization is a procedural educational geometry, not a clinical anatomical reconstruction.

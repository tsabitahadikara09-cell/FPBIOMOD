# BioMotion Simulator – FES/FCR Extension

A Streamlit educational simulator for upper-limb motion and an FES-driven 1-DOF wrist palmar-flexion model based on the supplied MATLAB project files.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Main pages

- **Home** – project overview.
- **Motion System** – original 2D arm motion demonstration.
- **Musculoskeletal** – original generic Hill-type teaching page.
- **Simulation** – retained legacy elbow demonstration.
- **FES Configuration** – subject-specific FCR recruitment and activation parameters (S1–S16).
- **FES Simulation** – FES Step, Ramp, and Custom input simulation for wrist palmar flexion.
- **3D Model** – procedural educational wrist anatomy view.
- **Results** – legacy elbow results.
- **Validation** – compare FES simulation with supplied MATLAB CSV reference data.

## FES model implementation

The new backend separates subject parameters, recruitment, activation dynamics, FCR muscle mechanics, wrist motion, simulation, and validation into modules under `modules/`.

The following source parameters are implemented from the supplied MATLAB files and model description:

- Subject-specific FCR recruitment parameters from `SubjectParam.m`.
- Recruitment equation from `RecruitmentCurve.m`.
- 50 ms delay, `Tr = 20 ms`, `Tf = 200 ms` activation dynamics.
- 20 Hz stimulation and 0.2 ms pulse width as the default settings.
- FCR PCSA, optimum length, maximum contraction velocity, wrist moment-arm polynomial, and wrist passive torque parameters from `Musculoskeletal.m`.
- 1 ms simulation time step matching the MATLAB Step/Ramp generators.
- Reference CSVs for Subject 1 Step and Ramp responses.

## Important modelling scope

The provided MATLAB `MotionEquation.m` is a coupled 7-DOF Lagrange model. The new Python FES simulator currently uses a **reduced 1-DOF wrist palmar-flexion equation**, retaining the FCR wrist muscle mechanics and passive wrist terms for the specific 1-DOF FES task. It is not a line-by-line port of the complete coupled 7-DOF dynamics. Validation scores therefore indicate agreement with the reference data for this reduced model and must not be presented as proof of reproducing the complete MATLAB model.

The 3D wrist anatomy is a procedural geometric educational visualization, not a clinically accurate anatomical reconstruction. This software is for academic simulation and is not intended for diagnosis, treatment planning, or clinical stimulation settings.

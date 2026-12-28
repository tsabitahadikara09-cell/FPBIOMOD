# BioMotion Simulator — Streamlit Version

Aplikasi BioMotion dikembalikan ke Streamlit agar dapat dijalankan lokal melalui VS Code maupun dideploy ke Streamlit Community Cloud.

## Fitur dan halaman
- Home
- Subject & Recruitment
- Musculoskeletal Model
- FES Simulation
- 3D Model (Plotly 3D interaktif: rotate, zoom, pan)
- Results & Validation (membaca CSV referensi otomatis dari folder `data/`)

## Grafik lebih smooth
Kurva kontinu ditampilkan dengan interpolasi PCHIP untuk visualisasi yang lebih halus. Data simulasi asli dan metrik validasi MAE/RMSE tidak diubah. Sinyal stimulasi berbentuk step tetap ditampilkan sebagai step.

## Menjalankan lokal
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
- Repository berisi folder project `FPBIOMOD/` atau isi folder ini sebagai root repository.
- Main file path: `app.py` jika folder ini menjadi root; atau `FPBIOMOD/app.py` jika folder luarnya yang di-push.
- Pastikan folder `data/` dan `anatomy_file/` ikut terunggah.

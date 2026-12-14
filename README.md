# Bank Marketing Analytics — Streamlit

## 1. Persiapan
Pastikan Python 3.10 atau lebih baru sudah terpasang.

Buka folder project ini di VS Code, lalu buka Terminal → New Terminal.

## 2. Buat virtual environment (disarankan)
Windows:
```powershell
python -m venv .venv
.venv\Scripts\activate
```

Jika PowerShell memblokir aktivasi:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## 3. Install dependency
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Jalankan Streamlit
```bash
python -m streamlit run app.py
```
Browser akan terbuka di alamat lokal Streamlit (biasanya http://localhost:8501).

## Struktur folder
```text
bank_marketing_streamlit/
├── app.py
├── bank-full.csv
├── requirements.txt
└── README.md
```

Dataset `bank-full.csv` harus berada satu folder dengan `app.py`. File menggunakan separator titik koma (`;`), dan aplikasi sudah membacanya dengan `sep=";"`.

## Catatan
- Menu Ringkasan, EDA, Analisis Kualitas Data, PCA & Clustering, Pemodelan, dan Prediksi tersedia sebagai tab di bagian atas.
- Pelatihan tiga model berjalan saat tombol **Latih Model** ditekan.
- Dataset asli tetap dipertahankan. Preprocessing dilakukan di pipeline model.
- Model Random Forest dapat disimpan dan diunduh sebagai `.pkl`.\n- Prediksi nasabah mendukung pemrosesan massal seluruh dataset atau file CSV baru dan hasilnya dapat diunduh.

# 📦 Capstone Project Bimbingan Karir Data Science — Prediksi Pengajuan Retur Pesanan E-Commerce

**Universitas Dian Nuswantoro (UDINUS)** — Program Bimbingan Karir Peminatan Data Science (2026–2027).

Proyek *end-to-end* Machine Learning untuk memprediksi potensi pengajuan retur pesanan e-commerce (`return_requested`: `1` = Retur, `0` = Tidak Retur) menggunakan dataset `BK_DS_Ecommerce_Return.csv` (25.000 baris, 27 kolom), mencakup audit kualitas data, pemodelan 9 variasi model (3 kategori × 3 skenario) anti-*data leakage*, interpretasi fitur, hingga *deployment* ke **Streamlit Cloud**.

---

## 📁 Struktur Proyek

```text
.
├── BK_DS_Ecommerce_Return.csv             # Dataset mentah Kaggle (25.000 x 27)
├── Capstone_BK_DS_Ecommerce_Return.ipynb  # Notebook lengkap (EDA -> 9 Model -> Export)
├── app.py                                 # Aplikasi web Streamlit Cloud
├── requirements.txt                       # Dependensi Python untuk Streamlit Cloud
├── .streamlit/
│   └── config.toml                        # Tema & konfigurasi Streamlit
├── models/
│   ├── best_return_model.joblib           # Pipeline model terbaik (Tuned Random Forest)
│   └── model_metadata.json                # Metrik 9 model, best params, feature importance
├── PANDUAN_PRESENTASI_YOUTUBE.md          # Skrip panduan video presentasi 10–15 menit
└── README.md
```

---

## 📊 Ringkasan Hasil Evaluasi 9 Model

| Skenario | Kategori Model | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|
| 1. Direct Modeling *(mentah, ada leakage)* | Konvensional | Logistic Regression | 0.8358 | 0.7014 | 0.5976 | 0.6454 | 0.8667 |
| 1. Direct Modeling *(mentah, ada leakage)* | Ensemble Bagging | Random Forest | 0.9644* | 0.9589* | 0.8960* | 0.9264* | 0.9893* |
| 1. Direct Modeling *(mentah, ada leakage)* | Ensemble Voting | Voting (LR + KNN + DT) | 0.8754 | 0.8754 | 0.5848 | 0.7012 | 0.9176 |
| 2. Preprocessing *(bersih, anti-leakage)* | Konvensional | Logistic Regression | 0.8205 | 0.6053 | 0.8100 | 0.6929 | 0.8988 |
| 2. Preprocessing *(bersih, anti-leakage)* | Ensemble Bagging | Random Forest | 0.8557 | 0.7194 | 0.6931 | 0.7060 | 0.8962 |
| 2. Preprocessing *(bersih, anti-leakage)* | Ensemble Voting | Voting (LR + KNN + DT) | 0.8291 | 0.6681 | 0.6284 | 0.6477 | 0.8756 |
| 3. Hyperparameter Tuning *(5-Fold Stratified CV)* | Konvensional | Logistic Regression | 0.8429 | 0.6679 | 0.7390 | 0.7017 | 0.8989 |
| **3. Hyperparameter Tuning *(Model Terbaik)*** | **Ensemble Bagging** | **Random Forest** | **0.8513** | **0.6858** | **0.7474** | **0.7153** | **0.8995** |
| 3. Hyperparameter Tuning *(5-Fold Stratified CV)* | Ensemble Voting | Voting (LR + KNN + DT) | 0.8510 | 0.6997 | 0.7077 | 0.7037 | 0.8981 |

> \* **Catatan Data Leakage:** Skor tinggi pada Skenario 1 (*Direct Modeling*) tidak valid untuk produksi karena mengandung target leakage dari kolom `return_reason` (baru terisi setelah retur terjadi) serta 5.842 baris duplikat identik yang tersebar di train & test. Model terbaik ditetapkan dari skenario anti-leakage (**Tuned Random Forest**).

---

## 💻 Menjalankan Aplikasi Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan berjalan di `http://localhost:8501`.

---

## ☁️ Panduan Pengumpulan 3 Luaran Wajib

### 1. Link Notebook Google Colab
1. Buka [Google Colab](https://colab.research.google.com/) -> **File -> Upload notebook** -> pilih `Capstone_BK_DS_Ecommerce_Return.ipynb`.
2. Notebook sudah dilengkapi kode unduh otomatis dataset Kaggle jika file CSV belum ada, dan seluruh output + grafik sudah tersimpan di dalamnya. Anda dapat klik **Runtime -> Run all** untuk memverifikasi ulang di Colab.
3. Klik tombol **Share** (kanan atas) -> ubah akses menjadi **Anyone with the link (Viewer)** -> salin tautannya.

### 2. Unggah ke GitHub & Deploy ke Streamlit Cloud
1. Buat repository baru (Public) di GitHub, misalnya `capstone-bk-ds-ecommerce-return`.
2. Dari folder proyek ini, jalankan:
   ```bash
   git init
   git add app.py requirements.txt .streamlit models Capstone_BK_DS_Ecommerce_Return.ipynb README.md .gitignore
   git commit -m "Capstone Project Bimbingan Karir Data Science - Ecommerce Return Prediction"
   git branch -M main
   git remote add origin https://github.com/<USERNAME_GITHUB_ANDA>/capstone-bk-ds-ecommerce-return.git
   git push -u origin main
   ```
   *(Catatan: `BK_DS_Ecommerce_Return.csv` tidak wajib di-push untuk Streamlit Cloud karena aplikasi hanya membutuhkan `models/best_return_model.joblib` dan `models/model_metadata.json`, namun boleh disertakan karena ukurannya hanya ~4 MB).*
3. Buka [Streamlit Community Cloud](https://share.streamlit.io/) -> Login dengan GitHub -> klik **Create app** -> **Deploy a public app from GitHub**.
4. Isi konfigurasi:
   - **Repository:** `<USERNAME_GITHUB_ANDA>/capstone-bk-ds-ecommerce-return`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Klik **Deploy!** Tunggu 1–3 menit hingga aplikasi aktif secara publik, lalu uji form prediksi & salin URL publiknya.

### 3. Video Presentasi Individu (YouTube)
- Durasi wajib **10–15 menit**, diunggah ke YouTube dengan visibilitas **Public** atau **Unlisted** (jangan *Private*).
- Gunakan panduan skrip terstruktur di file `PANDUAN_PRESENTASI_YOUTUBE.md`.

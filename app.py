import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Prediksi Retur E-Commerce — Capstone Data Science UDINUS",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 60%, #0EA5E9 100%);
            padding: 1.5rem 2rem;
            border-radius: 14px;
            color: white;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.18);
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: white;
        }
        .main-header p {
            margin: 0.4rem 0 0 0;
            font-size: 0.96rem;
            color: #E0F2FE;
        }
        .metric-card {
            background: white;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        .risk-box-high {
            background: #FEF2F2;
            border-left: 6px solid #DC2626;
            padding: 1.1rem 1.25rem;
            border-radius: 10px;
            color: #7F1D1D;
        }
        .risk-box-med {
            background: #FFFBEB;
            border-left: 6px solid #D97706;
            padding: 1.1rem 1.25rem;
            border-radius: 10px;
            color: #78350F;
        }
        .risk-box-low {
            background: #F0FDF4;
            border-left: 6px solid #16A34A;
            padding: 1.1rem 1.25rem;
            border-radius: 10px;
            color: #14532D;
        }
        .section-label {
            font-size: 0.95rem;
            font-weight: 700;
            color: #1E3A8A;
            margin-top: 0.5rem;
            margin-bottom: 0.35rem;
            border-bottom: 2px solid #DBEAFE;
            padding-bottom: 0.2rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_return_model.joblib"
META_PATH = BASE_DIR / "models" / "model_metadata.json"


@st.cache_resource(show_spinner="Memuat model Machine Learning...")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_metadata():
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ==============================================================================
# VALIDASI ARTEFAK MODEL
# ==============================================================================
if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error(
        "File model (`models/best_return_model.joblib`) atau metadata (`models/model_metadata.json`) "
        "belum ditemukan. Jalankan notebook `Capstone_BK_DS_Ecommerce_Return.ipynb` terlebih dahulu."
    )
    st.stop()

model = load_model()
meta = load_metadata()
cat_opts = meta["category_options"]
num_def = meta["numeric_defaults"]
feature_cols = meta["feature_columns"]
best_m = meta["best_metrics"]
ds_stats = meta["dataset_stats"]

# ==============================================================================
# PRESET SKENARIO DEMO
# ==============================================================================
PRESETS = {
    "low": {
        "support_contact_count": 0,
        "survey_satisfaction_score": 8.6,
        "order_amount_hike_pct": 21.5,
        "customer_rating": 5,
        "customer_segment": "Consumer",
        "account_age_months": 14,
        "estimated_monthly_spend_usd": 420.0,
        "preferred_contact_channel": "App Push",
        "product_category": "Books",
        "order_value_band": "50-99",
        "order_priority": "High",
        "payment_method": "Credit Card",
        "package_size": "Small",
        "product_weight_kg": 0.45,
        "delivery_status": "Delivered",
        "shipping_method": "Express",
        "promised_delivery_days": 2,
        "warehouse_processing_hours": 6.5,
        "delivery_attempts": 1,
        "locker_distance_km": 2.4,
    },
    "medium": {
        "support_contact_count": 2,
        "survey_satisfaction_score": 5.5,
        "order_amount_hike_pct": 14.8,
        "customer_rating": 3,
        "customer_segment": "Small Business",
        "account_age_months": 4,
        "estimated_monthly_spend_usd": 240.0,
        "preferred_contact_channel": "Email",
        "product_category": "Fashion",
        "order_value_band": "100-499",
        "order_priority": "Normal",
        "payment_method": "Debit Card",
        "package_size": "Medium",
        "product_weight_kg": 1.35,
        "delivery_status": "In Transit",
        "shipping_method": "Standard",
        "promised_delivery_days": 7,
        "warehouse_processing_hours": 22.0,
        "delivery_attempts": 2,
        "locker_distance_km": 4.2,
    },
    "high": {
        "support_contact_count": 5,
        "survey_satisfaction_score": 2.8,
        "order_amount_hike_pct": 11.5,
        "customer_rating": 1,
        "customer_segment": "Premium",
        "account_age_months": 0,
        "estimated_monthly_spend_usd": 140.0,
        "preferred_contact_channel": "Phone",
        "product_category": "Electronics",
        "order_value_band": "500-999",
        "order_priority": "Low",
        "payment_method": "Cash on Delivery",
        "package_size": "Large",
        "product_weight_kg": 4.8,
        "delivery_status": "Delayed",
        "shipping_method": "International",
        "promised_delivery_days": 13,
        "warehouse_processing_hours": 42.5,
        "delivery_attempts": 3,
        "locker_distance_km": 8.5,
    },
}

# Inisialisasi session state form
if "form_initialized" not in st.session_state:
    for k, v in PRESETS["medium"].items():
        st.session_state[f"inp_{k}"] = v
    st.session_state["form_initialized"] = True


def apply_preset(preset_key: str):
    for k, v in PRESETS[preset_key].items():
        st.session_state[f"inp_{k}"] = v


def analyze_risk_factors(row: dict):
    """Identifikasi pemicu risiko utama berdasarkan temuan EDA & model."""
    factors = []
    actions = []

    if row["support_contact_count"] >= 3:
        factors.append(
            f"**Kontak layanan dukungan tinggi ({int(row['support_contact_count'])}×):** "
            "Faktor risiko #1 terkuat; tingkat retur historis >55% pada >=3 kontak CS."
        )
        actions.append("Prioritaskan eskalasi tiket oleh tim Customer Care senior dalam <2 jam.")
    elif row["support_contact_count"] == 2:
        factors.append("**Kontak CS sedang (2×):** Perlu pemantauan agar keluhan terselesaikan tuntas.")
        actions.append("Kirim tindak lanjut proaktif untuk memastikan kendala pelanggan selesai.")

    if row["survey_satisfaction_score"] < 5.0:
        factors.append(
            f"**Skor kepuasan survei rendah ({row['survey_satisfaction_score']:.1f}/10):** "
            "Segmen skor <5 memiliki tingkat retur historis >50%."
        )
        actions.append("Tawarkan kompensasi retensi (voucher/penggantian parsial) sebelum pengajuan retur.")

    if row["order_amount_hike_pct"] <= 13.0:
        factors.append(
            f"**Kenaikan nilai pesanan rendah ({row['order_amount_hike_pct']:.1f}%):** "
            "Kelompok persentase terendah mencatat tingkat retur ~50%."
        )

    if row["customer_rating"] <= 2:
        factors.append(
            f"**Rating produk rendah ({int(row['customer_rating'])}/5):** "
            "Indikasi ketidaksesuaian ekspektasi atau cacat barang."
        )
        actions.append("Audit QC batch produk / penjual terkait serta hubungi pelanggan via saluran pilihan.")

    if row["account_age_months"] <= 1:
        factors.append(
            "**Akun pelanggan baru (<=1 bulan):** Historis tingkat retur pelanggan baru (~42%) "
            "hampir 2× lipat pelanggan lama."
        )
        actions.append("Berikan panduan penggunaan produk & layanan bantuan khusus pelanggan baru.")

    if row["delivery_status"] in ("Delayed", "Failed Delivery"):
        factors.append(
            f"**Kendala pengiriman ({row['delivery_status']}):** Keterlambatan meningkatkan risiko retur (~33%)."
        )
        actions.append("Koordinasi langsung dengan kurir logistik dan kirim notifikasi kompensasi ongkir.")

    if row["warehouse_processing_hours"] >= 35.0:
        factors.append(
            f"**Waktu proses gudang lama ({row['warehouse_processing_hours']:.1f} jam):** "
            "Berpotensi memicu keterlambatan & ketidakpuasan."
        )

    if not factors:
        factors.append("Tidak ditemukan pemicu risiko kritis pada interaksi CS, kepuasan, maupun pengiriman.")
    if not actions:
        actions.append("Pertahankan standar layanan & kirim ucapan terima kasih otomatis pascapengiriman.")

    return factors, actions


# ==============================================================================
# SIDEBAR RINGKASAN MODEL
# ==============================================================================
with st.sidebar:
    st.image(
        "https://img.icons8.com/fluency/96/return-purchase.png",
        width=68,
    )
    st.title("Capstone Data Science")
    st.caption("Bimbingan Karir UDINUS • E-Commerce Return Prediction")
    st.divider()

    st.subheader("Model Aktif (Production)")
    st.markdown(f"**Model:** {meta['best_model_name']}")
    st.markdown(f"**Kategori:** {meta['best_model_category']}")
    st.markdown(f"**Skenario:** {meta['best_model_scenario']}")

    c1, c2 = st.columns(2)
    c1.metric("F1-Score", f"{best_m['F1-Score']:.4f}")
    c2.metric("Accuracy", f"{best_m['Accuracy']*100:.2f}%")
    c3, c4 = st.columns(2)
    c3.metric("Recall", f"{best_m['Recall']*100:.2f}%")
    c4.metric("ROC-AUC", f"{best_m['ROC-AUC']:.4f}")

    st.divider()
    st.subheader("Ringkasan Data Bersih")
    st.markdown(
        f"""
        - **Data Mentah:** {ds_stats['raw_rows']:,} baris × {ds_stats['raw_cols']} kolom  
        - **Duplikat Dihapus:** {ds_stats['duplicate_rows_removed']:,} baris  
        - **Data Unik Valid:** {ds_stats['clean_rows']:,} baris  
        - **Fitur Model:** {ds_stats['clean_features']} fitur (bebas *leakage*)  
        - **Proporsi Retur:** {ds_stats['return_rate_pct']:.1f}% (rasio 3:1)
        """
    )

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.markdown(
    """
    <div class="main-header">
        <h1>📦 Sistem Prediksi Pengajuan Retur Pesanan E-Commerce</h1>
        <p>Capstone Project Bimbingan Karir Data Science — Universitas Dian Nuswantoro (UDINUS) |
        Pipeline Machine Learning Anti-Data Leakage & Tuned Random Forest</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# TABS NAVIGASI
# ==============================================================================
tab_pred, tab_batch, tab_eval, tab_interp = st.tabs([
    "🔮 Prediksi Pesanan",
    "📂 Prediksi Batch (CSV)",
    "📊 Perbandingan 9 Model",
    "🔍 Interpretasi Fitur & EDA",
])

# ------------------------------------------------------------------------------
# TAB 1: PREDIKSI PESANAN TUNGGAL
# ------------------------------------------------------------------------------
with tab_pred:
    st.markdown("#### Simulasi Cepat (Preset Demo)")
    pcol1, pcol2, pcol3, pcol4 = st.columns([1.2, 1.2, 1.2, 2.4])
    with pcol1:
        st.button("🟢 Contoh Risiko Rendah", on_click=apply_preset, args=("low",), width="stretch")
    with pcol2:
        st.button("🟡 Contoh Risiko Sedang", on_click=apply_preset, args=("medium",), width="stretch")
    with pcol3:
        st.button("🔴 Contoh Risiko Tinggi", on_click=apply_preset, args=("high",), width="stretch")
    with pcol4:
        st.caption("Klik salah satu preset di kiri untuk mengisi form otomatis, atau sesuaikan setiap parameter di bawah.")

    st.divider()

    col_form, col_result = st.columns([1.35, 1.0], gap="large")

    with col_form:
        with st.form("prediction_form"):
            st.markdown('<div class="section-label">1. Interaksi & Kepuasan Pelanggan (Faktor Utama)</div>', unsafe_allow_html=True)
            r1c1, r1c2 = st.columns(2)
            support_contact_count = r1c1.slider(
                "Jumlah Kontak Layanan Dukungan (CS)",
                min_value=0, max_value=10, step=1, key="inp_support_contact_count",
                help="Berapa kali pelanggan menghubungi CS terkait pesanan ini."
            )
            survey_satisfaction_score = r1c2.slider(
                "Skor Kepuasan Survei (1 – 10)",
                min_value=1.0, max_value=10.0, step=0.1, key="inp_survey_satisfaction_score",
                help="Skor kepuasan pelanggan dari survei layanan."
            )
            r1c3, r1c4 = st.columns(2)
            order_amount_hike_pct = r1c3.slider(
                "Persentase Kenaikan Nilai Pesanan (%)",
                min_value=11.0, max_value=30.0, step=0.1, key="inp_order_amount_hike_pct",
                help="Persentase kenaikan nilai pesanan pelanggan dibanding periode sebelumnya."
            )
            customer_rating = r1c4.slider(
                "Rating Pelanggan terhadap Pesanan (1 – 5)",
                min_value=1, max_value=5, step=1, key="inp_customer_rating",
                help="Rating bintang pesanan dalam skala 1–5."
            )

            st.markdown('<div class="section-label">2. Profil Pelanggan</div>', unsafe_allow_html=True)
            r2c1, r2c2 = st.columns(2)
            customer_segment = r2c1.selectbox(
                "Segmen Pelanggan", options=cat_opts["customer_segment"], key="inp_customer_segment"
            )
            account_age_months = r2c2.slider(
                "Usia Akun (Bulan) [0 = <1 bln, 21 = >20 bln]",
                min_value=0, max_value=21, step=1, key="inp_account_age_months"
            )
            r2c3, r2c4 = st.columns(2)
            estimated_monthly_spend_usd = r2c3.number_input(
                "Estimasi Belanja Bulanan (USD)",
                min_value=20.0, max_value=800.0, step=10.0, key="inp_estimated_monthly_spend_usd"
            )
            preferred_contact_channel = r2c4.selectbox(
                "Saluran Komunikasi Pilihan", options=cat_opts["preferred_contact_channel"], key="inp_preferred_contact_channel"
            )

            st.markdown('<div class="section-label">3. Detail Pesanan & Produk</div>', unsafe_allow_html=True)
            r3c1, r3c2, r3c3 = st.columns(3)
            product_category = r3c1.selectbox(
                "Kategori Produk", options=cat_opts["product_category"], key="inp_product_category"
            )
            order_value_band = r3c2.selectbox(
                "Rentang Nilai Pesanan (USD)", options=cat_opts["order_value_band"], key="inp_order_value_band"
            )
            order_priority = r3c3.selectbox(
                "Prioritas Pesanan", options=cat_opts["order_priority"], key="inp_order_priority"
            )
            r3c4, r3c5, r3c6 = st.columns(3)
            payment_method = r3c4.selectbox(
                "Metode Pembayaran", options=cat_opts["payment_method"], key="inp_payment_method"
            )
            package_size = r3c5.selectbox(
                "Ukuran Paket", options=cat_opts["package_size"], key="inp_package_size"
            )
            product_weight_kg = r3c6.number_input(
                "Berat Produk (kg)",
                min_value=0.1, max_value=300.0, step=0.1, key="inp_product_weight_kg"
            )

            st.markdown('<div class="section-label">4. Pengiriman & Pergudangan</div>', unsafe_allow_html=True)
            r4c1, r4c2, r4c3 = st.columns(3)
            delivery_status = r4c1.selectbox(
                "Status Pengiriman", options=cat_opts["delivery_status"], key="inp_delivery_status"
            )
            shipping_method = r4c2.selectbox(
                "Metode Pengiriman", options=cat_opts["shipping_method"], key="inp_shipping_method"
            )
            promised_delivery_days = r4c3.slider(
                "Estimasi Kirim Dijanjikan (Hari)",
                min_value=0, max_value=15, step=1, key="inp_promised_delivery_days"
            )
            r4c4, r4c5, r4c6 = st.columns(3)
            warehouse_processing_hours = r4c4.number_input(
                "Lama Proses Gudang (Jam)",
                min_value=1.0, max_value=48.0, step=0.5, key="inp_warehouse_processing_hours"
            )
            delivery_attempts = r4c5.selectbox(
                "Jumlah Percobaan Kirim", options=[1, 2, 3], key="inp_delivery_attempts"
            )
            locker_distance_km = r4c6.number_input(
                "Jarak ke Loker Paket (km)",
                min_value=0.3, max_value=35.0, step=0.1, key="inp_locker_distance_km"
            )

            submitted = st.form_submit_button(
                "🚀 Prediksi Potensi Retur", type="primary", width="stretch"
            )

    # Susun DataFrame input sesuai urutan exact kolom fitur Pipeline
    input_record = {
        "product_weight_kg": float(product_weight_kg),
        "customer_segment": customer_segment,
        "order_priority": order_priority,
        "delivery_status": delivery_status,
        "package_size": package_size,
        "product_category": product_category,
        "account_age_months": float(account_age_months),
        "order_value_band": order_value_band,
        "payment_method": payment_method,
        "promised_delivery_days": float(promised_delivery_days),
        "warehouse_processing_hours": float(warehouse_processing_hours),
        "shipping_method": shipping_method,
        "customer_rating": float(customer_rating),
        "delivery_attempts": float(delivery_attempts),
        "survey_satisfaction_score": float(survey_satisfaction_score),
        "order_amount_hike_pct": float(order_amount_hike_pct),
        "support_contact_count": float(support_contact_count),
        "locker_distance_km": float(locker_distance_km),
        "preferred_contact_channel": preferred_contact_channel,
        "estimated_monthly_spend_usd": float(estimated_monthly_spend_usd),
    }
    input_df = pd.DataFrame([input_record])[feature_cols]

    pred_class = int(model.predict(input_df)[0])
    pred_prob = float(model.predict_proba(input_df)[0, 1])
    prob_pct = pred_prob * 100.0

    with col_result:
        st.markdown("### Hasil Prediksi & Analisis Risiko")

        # Gauge Chart Probabilitas
        gauge_color = "#DC2626" if pred_prob >= 0.50 else ("#D97706" if pred_prob >= 0.35 else "#16A34A")
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_pct,
                number={"suffix": "%", "valueformat": ".1f", "font": {"size": 38, "color": gauge_color}},
                title={"text": "Probabilitas Pengajuan Retur", "font": {"size": 15}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": gauge_color},
                    "bgcolor": "white",
                    "steps": [
                        {"range": [0, 35], "color": "#DCFCE7"},
                        {"range": [35, 50], "color": "#FEF3C7"},
                        {"range": [50, 100], "color": "#FEE2E2"},
                    ],
                    "threshold": {
                        "line": {"color": "#1E293B", "width": 3},
                        "thickness": 0.78,
                        "value": 50,
                    },
                },
            )
        )
        fig_gauge.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_gauge, width="stretch")

        # Status Keputusan
        if pred_class == 1:
            st.markdown(
                f"""
                <div class="risk-box-high">
                    <h4 style="margin:0 0 0.3rem 0;">⚠️ PREDIKSI: BERPOTENSI RETUR (Kelas 1)</h4>
                    <p style="margin:0;">Pesanan ini memiliki probabilitas retur sebesar <b>{prob_pct:.1f}%</b>
                    (melampaui ambang batas keputusan 50%). Intervensi layanan proaktif sangat disarankan.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif pred_prob >= 0.35:
            st.markdown(
                f"""
                <div class="risk-box-med">
                    <h4 style="margin:0 0 0.3rem 0;">🟡 PREDIKSI: TIDAK RETUR — WASPADA (Kelas 0)</h4>
                    <p style="margin:0;">Probabilitas retur berada pada zona waspada sebesar <b>{prob_pct:.1f}%</b>.
                    Disarankan pemantauan pascapengiriman.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="risk-box-low">
                    <h4 style="margin:0 0 0.3rem 0;">✅ PREDIKSI: TIDAK BERPOTENSI RETUR (Kelas 0)</h4>
                    <p style="margin:0;">Probabilitas retur rendah sebesar <b>{prob_pct:.1f}%</b>.
                    Pesanan diprediksi selesai dengan baik tanpa pengajuan retur.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Faktor Kunci pada Pesanan Ini")
        factors, actions = analyze_risk_factors(input_record)
        for f_txt in factors:
            st.markdown(f"- {f_txt}")

        st.markdown("#### Rekomendasi Aksi Bisnis")
        for a_txt in actions:
            st.markdown(f"- {a_txt}")

# ------------------------------------------------------------------------------
# TAB 2: PREDIKSI BATCH (CSV)
# ------------------------------------------------------------------------------
with tab_batch:
    st.subheader("Prediksi Massal (Batch CSV)")
    st.write(
        "Unggah file CSV yang memuat 20 kolom fitur bersih untuk memprediksi potensi retur banyak pesanan sekaligus."
    )

    sample_batch = pd.DataFrame([PRESETS["low"], PRESETS["medium"], PRESETS["high"]])[feature_cols]
    st.download_button(
        label="⬇️ Unduh Template CSV Sampel (3 Pesanan)",
        data=sample_batch.to_csv(index=False).encode("utf-8"),
        file_name="template_prediksi_retur.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Unggah file CSV pesanan", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing_cols = [c for c in feature_cols if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Kolom wajib berikut belum ada di file CSV: {', '.join(missing_cols)}")
        else:
            X_batch = batch_df[feature_cols].copy()
            preds = model.predict(X_batch)
            probs = model.predict_proba(X_batch)[:, 1]

            out_df = batch_df.copy()
            out_df["prediksi_retur"] = preds
            out_df["label_prediksi"] = np.where(preds == 1, "Berpotensi Retur", "Tidak Retur")
            out_df["probabilitas_retur_%"] = (probs * 100).round(2)

            b1, b2, b3 = st.columns(3)
            b1.metric("Total Pesanan Diproses", f"{len(out_df):,}")
            b2.metric("Diprediksi Retur (1)", f"{int((preds == 1).sum()):,} ({(preds == 1).mean()*100:.1f}%)")
            b3.metric("Rata-Rata Probabilitas Retur", f"{probs.mean()*100:.2f}%")

            st.dataframe(out_df, width="stretch")
            st.download_button(
                label="💾 Unduh Hasil Prediksi CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_retur.csv",
                mime="text/csv",
                type="primary",
            )

# ------------------------------------------------------------------------------
# TAB 3: PERBANDINGAN 9 MODEL & EVALUASI
# ------------------------------------------------------------------------------
with tab_eval:
    st.subheader("Tabel Perbandingan 9 Variasi Model (3 Kategori × 3 Skenario)")
    comp_df = pd.DataFrame(meta["comparison_9_models"])
    st.dataframe(
        comp_df.style.highlight_max(
            subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            color="#DBEAFE",
        ),
        width="stretch",
        hide_index=True,
    )

    st.warning(
        "**Catatan Metodologis Penting (Anti-Data Leakage):** Skor tinggi pada Skenario 1 (*Direct Modeling*, "
        "khususnya Random Forest F1 = 0,9264) bersifat **semu / tidak valid** karena masih menyertakan kolom "
        "`return_reason` (*target leakage* yang baru muncul setelah retur diajukan) serta 5.842 baris duplikat "
        "yang bocor antara data latih dan uji. Oleh karena itu, pemilihan model terbaik dilakukan khusus pada "
        "skenario bersih anti-leakage (Skenario 2 & 3)."
    )

    ec1, ec2 = st.columns(2)
    with ec1:
        fig_f1 = px.bar(
            comp_df, x="Model", y="F1-Score", color="Skenario", barmode="group",
            text_auto=".3f", title="Perbandingan F1-Score Lintas Skenario",
            color_discrete_sequence=["#94A3B8", "#3B82F6", "#1D4ED8"],
        )
        fig_f1.update_layout(yaxis_range=[0, 1.06], legend_title_text="Skenario")
        st.plotly_chart(fig_f1, width="stretch")

    with ec2:
        fig_acc = px.bar(
            comp_df, x="Model", y="Accuracy", color="Skenario", barmode="group",
            text_auto=".3f", title="Perbandingan Accuracy Lintas Skenario",
            color_discrete_sequence=["#94A3B8", "#10B981", "#047857"],
        )
        fig_acc.update_layout(yaxis_range=[0, 1.06], legend_title_text="Skenario")
        st.plotly_chart(fig_acc, width="stretch")

    st.divider()
    cm_col, param_col = st.columns([1.0, 1.2])
    with cm_col:
        st.markdown(f"#### Confusion Matrix — {meta['best_model_name']} (Tuned)")
        cm = np.array(meta["best_confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            x=["Prediksi: Tidak Retur (0)", "Prediksi: Retur (1)"],
            y=["Aktual: Tidak Retur (0)", "Aktual: Retur (1)"],
            aspect="auto",
        )
        fig_cm.update_traces(textfont_size=16)
        fig_cm.update_layout(height=340, coloraxis_showscale=False)
        st.plotly_chart(fig_cm, width="stretch")

    with param_col:
        st.markdown("#### Konfigurasi Optimal Hasil Hyperparameter Tuning (5-Fold Stratified CV)")
        for m_name, p_info in meta["all_best_params"].items():
            with st.expander(f"{m_name} — Best CV F1: {p_info['cv_f1']:.4f}", expanded=(m_name == meta["best_model_name"])):
                st.json(p_info["params"])

# ------------------------------------------------------------------------------
# TAB 4: INTERPRETASI FITUR & RINGKASAN EDA
# ------------------------------------------------------------------------------
with tab_interp:
    st.subheader(f"Interpretasi Model Terbaik ({meta['best_model_name']} — Tuned)")

    ic1, ic2 = st.columns(2)
    with ic1:
        perm_df = pd.DataFrame(meta["permutation_importance"]).head(10).iloc[::-1]
        fig_perm = px.bar(
            perm_df, x="Importance_Mean", y="Fitur", orientation="h",
            error_x="Importance_Std", title="Top 10 Permutation Importance (Penurunan F1 Data Uji)",
            color="Importance_Mean", color_continuous_scale="Reds",
        )
        fig_perm.update_layout(coloraxis_showscale=False, xaxis_title="Mean Decrease in F1-Score")
        st.plotly_chart(fig_perm, width="stretch")

    with ic2:
        mdi_df = pd.DataFrame(meta["mdi_importance_top15"]).head(10).iloc[::-1]
        fig_mdi = px.bar(
            mdi_df, x="Importance", y="Fitur", orientation="h",
            title="Top 10 Feature Importance (Mean Decrease in Impurity)",
            color="Importance", color_continuous_scale="Teal",
        )
        fig_mdi.update_layout(coloraxis_showscale=False, xaxis_title="Importance Score")
        st.plotly_chart(fig_mdi, width="stretch")

    st.markdown("#### Ringkasan Temuan Audit Kualitas Data (EDA)")
    st.markdown(
        """
        1. **Duplikasi Tersembunyi:** `order_id` unik di 25.000 baris, tetapi tanpa `order_id` ditemukan **5.842 baris duplikat identik** (23,37%) yang dihapus sebelum pemisahan data sehingga tersisa **19.158 pesanan unik**.
        2. **Target Leakage:** Kolom `return_reason` hanya muncul setelah retur diajukan (tingkat retur 87,12% bila terisi vs 4,03% bila kosong), sehingga wajib dihapus.
        3. **Missing Value & Placeholder Tersembunyi:** `product_certification` (95,28% kosong) dan `origin_zone_code` (40,22% kosong, 10.801 kode unik) dihapus; placeholder `?`, `-`, `tidak diisi` di 13 kolom dikonversi ke `NaN` dan diimputasi di dalam `Pipeline`.
        4. **Perbaikan Format & Outlier:** Anomali Excel `Oct-49` diperbaiki menjadi `10-49`, format `account_age_months` (`<1`, `>20`, `X months`) dinormalisasi ke numerik, nilai mustahil `warehouse_processing_hours` (`<0` & `>1000` jam) dan `customer_rating` (`150, 200, 999`) dibersihkan serta diskalakan anti-leakage.
        5. **Ketidakseimbangan Kelas:** Target `return_requested` memiliki rasio **75% : 25% (3:1)**, ditangani khusus pada data latih via `class_weight` dan dioptimasi menggunakan **Stratified 5-Fold CV** berbasis **F1-Score**.
        """
    )

    st.markdown("#### Kamus 20 Fitur yang Digunakan Model")
    feature_dict = pd.DataFrame([
        ("support_contact_count", "Numerik", "Jumlah kontak pelanggan ke layanan dukungan (faktor risiko terkuat)"),
        ("survey_satisfaction_score", "Numerik", "Skor kepuasan pelanggan dari survei (skala 1–10)"),
        ("order_amount_hike_pct", "Numerik", "Persentase kenaikan nilai pesanan pelanggan (%)"),
        ("customer_rating", "Numerik", "Rating pelanggan terhadap pesanan (skala 1–5)"),
        ("account_age_months", "Numerik", "Usia akun pelanggan dalam bulan (0 = <1 bln, 21 = >20 bln)"),
        ("warehouse_processing_hours", "Numerik", "Lama pemrosesan pesanan di gudang (1–48 jam)"),
        ("promised_delivery_days", "Numerik", "Estimasi lama pengiriman yang dijanjikan (0–15 hari)"),
        ("delivery_attempts", "Numerik", "Jumlah percobaan pengiriman paket (1–3 kali)"),
        ("product_weight_kg", "Numerik", "Berat produk dalam kilogram"),
        ("locker_distance_km", "Numerik", "Jarak pelanggan ke loker pengambilan paket (km)"),
        ("estimated_monthly_spend_usd", "Numerik", "Estimasi pengeluaran belanja bulanan pelanggan (USD)"),
        ("order_priority", "Ordinal", "Tingkat prioritas pesanan (Low < Normal < High < Urgent)"),
        ("package_size", "Ordinal", "Ukuran paket (Small < Medium < Large < Oversized)"),
        ("order_value_band", "Ordinal", "Rentang nilai pesanan (10-49 s.d. 1000+)"),
        ("customer_segment", "Nominal", "Segmen pelanggan (Consumer, Small Business, Enterprise, Premium)"),
        ("delivery_status", "Nominal", "Status pengiriman (Delivered, In Transit, Delayed, Failed Delivery)"),
        ("product_category", "Nominal", "Kategori produk (12 kategori e-commerce)"),
        ("payment_method", "Nominal", "Metode pembayaran (Credit Card, Debit Card, PayPal, dll.)"),
        ("shipping_method", "Nominal", "Metode pengiriman (Same Day, Express, Standard, Economy, International)"),
        ("preferred_contact_channel", "Nominal", "Saluran komunikasi pilihan pelanggan (App Push, Email, Phone, SMS)"),
    ], columns=["Nama Fitur", "Tipe", "Deskripsi"])
    st.dataframe(feature_dict, width="stretch", hide_index=True)

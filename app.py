"""Jaya Jaya Institut — Student Dropout Early Warning System & Executive Dashboard.

Streamlit prototype combining:
1. Executive Business Dashboard (interactive Plotly analytics on 4,424 students)
2. Early Warning Monitor (real-time risk scoring for 794 active Enrolled students)
3. Single Student Dropout Predictor (with 1-click demo personas, risk gauge & tailored actions)
4. Batch CSV Prediction (upload student records & export prioritized intervention lists)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    APPLICATION_MODE_MAP,
    ATTENDANCE_MAP,
    COURSE_MAP,
    GENDER_MAP,
    MARITAL_STATUS_MAP,
    PREV_QUAL_MAP,
    RAW_FEATURE_COLUMNS,
    FeatureEngineer,  # noqa: F401 - required for joblib unpickling
    build_human_readable_df,
    classify_risk_tier,
)

# ==============================================================================
# Page Configuration & Styling
# ==============================================================================

st.set_page_config(
    page_title="Jaya Jaya Institut — Early Warning & Student Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(135deg, #0F2942 0%, #1B4965 60%, #2A6F97 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 16px rgba(15, 41, 66, 0.16);
    }
    .hero-banner h1 { color: #FFFFFF; margin: 0 0 0.25rem 0; font-size: 1.65rem; }
    .hero-banner p { color: #E2EEF8; margin: 0; font-size: 0.96rem; }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E3E9F0;
        border-left: 5px solid #1B4965;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
    }
    .kpi-card.danger { border-left-color: #C83E37; }
    .kpi-card.warning { border-left-color: #E9A825; }
    .kpi-card.success { border-left-color: #2A9D8F; }
    .kpi-label { font-size: 0.80rem; font-weight: 600; color: #5C6B7A; text-transform: uppercase; letter-spacing: 0.4px; }
    .kpi-value { font-size: 1.65rem; font-weight: 800; color: #0F2942; margin: 0.15rem 0; }
    .kpi-sub { font-size: 0.80rem; color: #6C7A89; }
    .risk-box {
        padding: 1.1rem 1.3rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border: 1px solid transparent;
    }
    .risk-high { background: #FDF2F2; border-color: #F5B7B1; color: #78281F; }
    .risk-med  { background: #FEF9E7; border-color: #F9E79F; color: #7D6608; }
    .risk-low  { background: #E8F8F5; border-color: #A3E4D7; color: #0E6251; }
    .driver-pill {
        display: inline-block;
        padding: 0.3rem 0.7rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.2rem 0.25rem 0.2rem 0;
    }
    .pill-red { background: #FADBD8; color: #922B21; }
    .pill-green { background: #D1F2EB; color: #0E6251; }
    .pill-amber { background: #FCF3CF; color: #7D6608; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PALETTE_STATUS = {
    "Graduate": "#1B4965",
    "Enrolled": "#E9A825",
    "Dropout": "#C83E37",
}
PALETTE_RISK = {
    "High Risk": "#C83E37",
    "Medium Risk": "#E9A825",
    "Low Risk": "#2A9D8F",
}

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "dropout_model.joblib"
META_PATH = BASE_DIR / "model" / "model_metadata.json"
DATA_PATH = BASE_DIR / "data.csv"


# ==============================================================================
# Cached Resource Loaders
# ==============================================================================


@st.cache_resource
def load_model_and_meta():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


@st.cache_data
def load_dataset(_model, threshold: float) -> pd.DataFrame:
    df_raw = pd.read_csv(DATA_PATH, sep=";")
    df_hr = build_human_readable_df(df_raw)
    df_hr.insert(0, "Student_ID", [f"JJI-{i + 1:04d}" for i in range(len(df_hr))])
    probs = _model.predict_proba(df_raw[RAW_FEATURE_COLUMNS])[:, 1]
    df_hr["Predicted_dropout_prob"] = np.round(probs, 4)
    df_hr["Predicted_risk_tier"] = [classify_risk_tier(p, threshold) for p in probs]
    return df_hr


def render_kpi(label: str, value: str, sub: str, variant: str = ""):
    st.markdown(
        f"""
        <div class="kpi-card {variant}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def explain_student_drivers(row: dict) -> tuple[list[str], list[str], list[str]]:
    """Return (risk_drivers, protective_factors, recommendations) for a single student."""
    risks, positives, actions = [], [], []

    s1_enr = max(row["Curricular_units_1st_sem_enrolled"], 0)
    s2_enr = max(row["Curricular_units_2nd_sem_enrolled"], 0)
    s1_rate = row["Curricular_units_1st_sem_approved"] / s1_enr if s1_enr > 0 else 0.0
    s2_rate = row["Curricular_units_2nd_sem_approved"] / s2_enr if s2_enr > 0 else 0.0

    if row["Tuition_fees_up_to_date"] == 0:
        risks.append("SPP Menunggak (historis dropout 86,6%)")
        actions.append(
            "**Intervensi Finansial Segera:** Hubungi bagian keuangan untuk skema relaksasi/cicilan SPP dan evaluasi kelayakan bantuan dana darurat."
        )
    else:
        positives.append("Pembayaran SPP Lancar")

    if row["Debtor"] == 1:
        risks.append("Status Debtor / Memiliki Tunggakan (dropout 62,0%)")
        actions.append(
            "**Restrukturisasi Tunggakan:** Jadwalkan mediasi administrasi pembayaran agar tunggakan tidak menghambat registrasi KRS."
        )

    if row["Scholarship_holder"] == 1:
        positives.append("Penerima Beasiswa (dropout hanya 12,2%)")
    else:
        risks.append("Non-Beasiswa")

    if s2_enr > 0 and s2_rate < 0.50:
        risks.append(f"Kelulusan MK Sem 2 Rendah ({s2_rate * 100:.0f}%)")
        actions.append(
            "**Klinik Akademik & Peer-Tutoring:** Wajibkan sesi bimbingan belajar intensif bersama dosen wali dan tutor sebaya untuk mata kuliah inti."
        )
    elif s2_enr > 0 and s2_rate >= 0.80:
        positives.append(f"Kelulusan MK Sem 2 Kuat ({s2_rate * 100:.0f}%)")

    if s1_enr > 0 and s1_rate < 0.50:
        risks.append(f"Kelulusan MK Sem 1 Rendah ({s1_rate * 100:.0f}%)")

    if row["Curricular_units_2nd_sem_grade"] < row["Curricular_units_1st_sem_grade"] - 2.0:
        risks.append("Tren Nilai Menurun Tajam (Sem 1 → Sem 2)")
        actions.append(
            "**Konseling Psikologis & Akademik:** Telusuri hambatan non-akademik atau adaptasi perkuliahan penyebab penurunan performa."
        )

    if row["Age_at_enrollment"] >= 23:
        risks.append(f"Mahasiswa Usia Dewasa ({int(row['Age_at_enrollment'])} thn)")
        actions.append(
            "**Dukungan Fleksibel:** Tawarkan akses materi rekaman (*hybrid*) dan jadwal konsultasi di luar jam kerja reguler."
        )

    if row["Daytime_evening_attendance"] == 0:
        risks.append("Kelas Malam (dropout 42,9%)")

    if row["Course"] in (33, 9130, 9119, 9991):
        risks.append(f"Prodi Risiko Tinggi ({COURSE_MAP.get(row['Course'], row['Course'])})")

    if not actions:
        actions.append(
            "**Pemantauan Rutin:** Pertahankan progres akademik yang baik; jadwalkan *check-in* ringan bersama dosen pembimbing di tengah semester."
        )

    return risks, positives, actions


# ==============================================================================
# Load Model & Data
# ==============================================================================

if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error(
        "Artefak model belum ditemukan (`model/dropout_model.joblib`). "
        "Jalankan `notebook.ipynb` terlebih dahulu untuk melatih dan menyimpan model."
    )
    st.stop()

model, meta = load_model_and_meta()
OPT_THRESHOLD = float(meta["optimal_threshold"])
df_all = load_dataset(model, OPT_THRESHOLD)


# ==============================================================================
# Sidebar Navigation & Model Info
# ==============================================================================

with st.sidebar:
    st.markdown("## 🎓 Jaya Jaya Institut")
    st.caption("Student Performance & Dropout Early Warning System")
    st.divider()

    page = st.radio(
        "Navigasi Aplikasi",
        [
            "📊 Executive Dashboard",
            "🚨 Early Warning (Mahasiswa Aktif)",
            "🔮 Prediksi Risiko Individual",
            "📂 Prediksi Batch (CSV)",
        ],
        index=0,
    )

    st.divider()
    st.markdown("### 🤖 Info Model ML")
    tm = meta["test_metrics"]
    st.markdown(
        f"""
        - **Algoritma:** `{meta['model_name']}`
        - **Test ROC-AUC:** `{tm['ROC_AUC']:.4f}`
        - **Test Accuracy:** `{tm['Accuracy'] * 100:.2f}%`
        - **Test Recall (Dropout):** `{tm['Recall'] * 100:.2f}%`
        - **Test F1 (Dropout):** `{tm['F1']:.4f}`
        - **Threshold Operasional:** `{OPT_THRESHOLD:.2f}`
        """
    )
    st.caption("Dataset: 4.424 mahasiswa Jaya Jaya Institut")


# ==============================================================================
# PAGE 1: EXECUTIVE DASHBOARD
# ==============================================================================

if page == "📊 Executive Dashboard":
    st.markdown(
        """
        <div class="hero-banner">
            <h1>📊 Executive Student Performance & Retention Dashboard</h1>
            <p>Pemantauan menyeluruh performa akademik, risiko finansial, dan sebaran dropout mahasiswa Jaya Jaya Institut (N = 4.424).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Interactive Filter Bar
    with st.expander("🔍 Filter Data Dashboard", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        courses_sel = f1.multiselect(
            "Program Studi",
            options=sorted(df_all["Course_name"].unique()),
            default=[],
            placeholder="Semua Program Studi",
        )
        att_sel = f2.multiselect(
            "Jadwal Kuliah",
            options=["Daytime", "Evening"],
            default=["Daytime", "Evening"],
        )
        tuition_sel = f3.multiselect(
            "Status SPP",
            options=["Up to Date", "Overdue"],
            default=["Up to Date", "Overdue"],
        )
        schol_sel = f4.multiselect(
            "Status Beasiswa",
            options=["Scholarship", "Non-Scholarship"],
            default=["Scholarship", "Non-Scholarship"],
        )

    dff = df_all.copy()
    if courses_sel:
        dff = dff[dff["Course_name"].isin(courses_sel)]
    if att_sel:
        dff = dff[dff["Attendance_label"].isin(att_sel)]
    if tuition_sel:
        dff = dff[dff["Tuition_status"].isin(tuition_sel)]
    if schol_sel:
        dff = dff[dff["Scholarship_status"].isin(schol_sel)]

    if len(dff) == 0:
        st.warning("Tidak ada data yang cocok dengan kombinasi filter Anda.")
        st.stop()

    # KPI Row
    total_n = len(dff)
    n_drop = int((dff["Status"] == "Dropout").sum())
    n_grad = int((dff["Status"] == "Graduate").sum())
    n_enr = int((dff["Status"] == "Enrolled").sum())
    n_enr_hr = int(
        ((dff["Status"] == "Enrolled") & (dff["Predicted_risk_tier"] == "High Risk")).sum()
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi("Total Mahasiswa", f"{total_n:,}", "Cohort terfilter")
    with k2:
        render_kpi(
            "Tingkat Dropout",
            f"{n_drop / total_n * 100:.1f}%",
            f"{n_drop:,} mahasiswa putus kuliah",
            "danger",
        )
    with k3:
        render_kpi(
            "Tingkat Kelulusan",
            f"{n_grad / total_n * 100:.1f}%",
            f"{n_grad:,} mahasiswa lulus",
            "success",
        )
    with k4:
        render_kpi(
            "Mahasiswa Aktif",
            f"{n_enr:,}",
            f"{n_enr / total_n * 100:.1f}% berstatus Enrolled",
            "warning",
        )
    with k5:
        render_kpi(
            "Aktif High Risk",
            f"{n_enr_hr:,}",
            "Butuh intervensi segera (>=70%)",
            "danger",
        )

    st.write("")

    # Row 1 Charts: Status Composition + Financial Drivers
    c1, c2 = st.columns([1.05, 1.45])
    with c1:
        st.subheader("Komposisi Status Akademik")
        st_cnt = dff["Status"].value_counts().reset_index()
        st_cnt.columns = ["Status", "Jumlah"]
        fig_donut = px.pie(
            st_cnt,
            names="Status",
            values="Jumlah",
            hole=0.52,
            color="Status",
            color_discrete_map=PALETTE_STATUS,
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        fig_donut.update_layout(margin=dict(t=15, b=15, l=10, r=10), height=340)
        st.plotly_chart(fig_donut, width="stretch")

    with c2:
        st.subheader("Tingkat Dropout Berdasarkan Faktor Finansial & Demografi")
        factor_rows = []
        for col, lbl in [
            ("Tuition_status", "SPP"),
            ("Debtor_status", "Tunggakan"),
            ("Scholarship_status", "Beasiswa"),
            ("Gender_label", "Gender"),
            ("Attendance_label", "Jadwal"),
        ]:
            g = dff.groupby(col)["Is_dropout"].agg(["size", "mean"]).reset_index()
            for _, r in g.iterrows():
                factor_rows.append(
                    {
                        "Segmen": f"{lbl}: {r[col]}",
                        "Dropout_Rate": r["mean"] * 100,
                        "Jumlah": int(r["size"]),
                    }
                )
        fdf = pd.DataFrame(factor_rows).sort_values("Dropout_Rate", ascending=True)
        overall_dr = dff["Is_dropout"].mean() * 100
        fig_fin = px.bar(
            fdf,
            x="Dropout_Rate",
            y="Segmen",
            orientation="h",
            text=fdf.apply(lambda r: f"{r['Dropout_Rate']:.1f}% (n={r['Jumlah']:,})", axis=1),
            color="Dropout_Rate",
            color_continuous_scale=["#1B4965", "#E9A825", "#C83E37"],
            range_color=[10, 85],
        )
        fig_fin.add_vline(
            x=overall_dr,
            line_dash="dash",
            line_color="#444444",
            annotation_text=f"Avg {overall_dr:.1f}%",
        )
        fig_fin.update_traces(textposition="outside")
        fig_fin.update_layout(
            xaxis_title="Dropout Rate (%)",
            yaxis_title="",
            xaxis_range=[0, 105],
            coloraxis_showscale=False,
            margin=dict(t=15, b=15, l=10, r=20),
            height=340,
        )
        st.plotly_chart(fig_fin, width="stretch")

    # Row 2 Charts: Course Landscape + Academic Trajectory
    c3, c4 = st.columns([1.4, 1.1])
    with c3:
        st.subheader("Peta Tingkat Dropout per Program Studi")
        crs = (
            dff.groupby("Course_name")
            .agg(Jumlah=("Is_dropout", "size"), Dropout_Rate=("Is_dropout", "mean"))
            .reset_index()
        )
        crs["Dropout_Rate"] *= 100
        crs = crs.sort_values("Dropout_Rate", ascending=True)
        fig_crs = px.bar(
            crs,
            x="Dropout_Rate",
            y="Course_name",
            orientation="h",
            text=crs.apply(lambda r: f"{r['Dropout_Rate']:.1f}% (n={int(r['Jumlah'])})", axis=1),
            color="Dropout_Rate",
            color_continuous_scale=["#1B4965", "#E9A825", "#C83E37"],
            range_color=[15, 65],
        )
        fig_crs.add_vline(x=overall_dr, line_dash="dash", line_color="#444444")
        fig_crs.update_traces(textposition="outside")
        fig_crs.update_layout(
            xaxis_title="Dropout Rate (%)",
            yaxis_title="",
            xaxis_range=[0, 84],
            coloraxis_showscale=False,
            margin=dict(t=10, b=15, l=10, r=20),
            height=460,
        )
        st.plotly_chart(fig_crs, width="stretch")

    with c4:
        st.subheader("Lintasan Kelulusan MK: Sem 1 vs Sem 2")
        traj = (
            dff.groupby("Status")[["sem1_approval_rate", "sem2_approval_rate"]]
            .mean()
            .reset_index()
            .melt(id_vars="Status", var_name="Semester", value_name="Rate")
        )
        traj["Semester"] = traj["Semester"].map(
            {"sem1_approval_rate": "Semester 1", "sem2_approval_rate": "Semester 2"}
        )
        traj["Rate"] *= 100
        fig_traj = px.line(
            traj,
            x="Semester",
            y="Rate",
            color="Status",
            markers=True,
            color_discrete_map=PALETTE_STATUS,
            text=traj["Rate"].map(lambda v: f"{v:.1f}%"),
        )
        fig_traj.update_traces(line=dict(width=3.5), marker=dict(size=10), textposition="top center")
        fig_traj.update_layout(
            yaxis_title="Rata-rata Kelulusan MK (%)",
            yaxis_range=[0, 108],
            xaxis_title="",
            margin=dict(t=15, b=15, l=10, r=10),
            height=225,
        )
        st.plotly_chart(fig_traj, width="stretch")

        st.subheader("Dropout Rate Berdasarkan Kelompok Usia")
        age_order = ["<=19", "20-22", "23-26", "27-35", ">35"]
        age_df = (
            dff.groupby("Age_group")["Is_dropout"]
            .agg(["size", "mean"])
            .reindex(age_order)
            .dropna()
            .reset_index()
        )
        age_df["Dropout_Rate"] = age_df["mean"] * 100
        fig_age = px.bar(
            age_df,
            x="Age_group",
            y="Dropout_Rate",
            text=age_df["Dropout_Rate"].map(lambda v: f"{v:.1f}%"),
            color="Dropout_Rate",
            color_continuous_scale=["#1B4965", "#E9A825", "#C83E37"],
            range_color=[20, 60],
        )
        fig_age.update_traces(textposition="outside")
        fig_age.update_layout(
            xaxis_title="Usia Saat Mendaftar",
            yaxis_title="Dropout Rate (%)",
            yaxis_range=[0, 78],
            coloraxis_showscale=False,
            margin=dict(t=10, b=10, l=10, r=10),
            height=215,
        )
        st.plotly_chart(fig_age, width="stretch")


# ==============================================================================
# PAGE 2: EARLY WARNING MONITOR (ACTIVE ENROLLED COHORT)
# ==============================================================================

elif page == "🚨 Early Warning (Mahasiswa Aktif)":
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🚨 Early Warning Monitor — Cohort Mahasiswa Aktif (Enrolled)</h1>
            <p>Pemetaan risiko dropout berbasis Machine Learning pada 794 mahasiswa aktif untuk prioritas intervensi konseling akademik & finansial.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df_enr = df_all[df_all["Status"] == "Enrolled"].copy()

    n_total = len(df_enr)
    n_high = int((df_enr["Predicted_risk_tier"] == "High Risk").sum())
    n_med = int((df_enr["Predicted_risk_tier"] == "Medium Risk").sum())
    n_low = int((df_enr["Predicted_risk_tier"] == "Low Risk").sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("Total Mahasiswa Aktif", f"{n_total:,}", "Status Enrolled saat ini")
    with k2:
        render_kpi(
            "High Risk (>=70%)",
            f"{n_high:,}",
            f"{n_high / n_total * 100:.1f}% — Intervensi Wajib",
            "danger",
        )
    with k3:
        render_kpi(
            f"Medium Risk ({int(OPT_THRESHOLD * 100)}-69%)",
            f"{n_med:,}",
            f"{n_med / n_total * 100:.1f}% — Pemantauan Berkala",
            "warning",
        )
    with k4:
        render_kpi(
            "Low Risk",
            f"{n_low:,}",
            f"{n_low / n_total * 100:.1f}% — Jalur Aman",
            "success",
        )

    st.write("")
    c1, c2 = st.columns([1.05, 1.35])
    with c1:
        st.subheader("Distribusi Skor Risiko Mahasiswa Aktif")
        fig_hist = px.histogram(
            df_enr,
            x="Predicted_dropout_prob",
            color="Predicted_risk_tier",
            nbins=25,
            color_discrete_map=PALETTE_RISK,
            category_orders={"Predicted_risk_tier": ["High Risk", "Medium Risk", "Low Risk"]},
        )
        fig_hist.add_vline(
            x=OPT_THRESHOLD,
            line_dash="dash",
            line_color="#E9A825",
            annotation_text=f"Threshold ({OPT_THRESHOLD:.2f})",
        )
        fig_hist.add_vline(
            x=0.70,
            line_dash="dash",
            line_color="#C83E37",
            annotation_text="High Risk (0.70)",
        )
        fig_hist.update_layout(
            xaxis_title="Probabilitas Prediksi Dropout",
            yaxis_title="Jumlah Mahasiswa",
            margin=dict(t=15, b=15, l=10, r=10),
            height=340,
        )
        st.plotly_chart(fig_hist, width="stretch")

    with c2:
        st.subheader("Program Studi dengan Mahasiswa High Risk Terbanyak")
        hr_crs = (
            df_enr[df_enr["Predicted_risk_tier"] == "High Risk"]["Course_name"]
            .value_counts()
            .head(10)
            .reset_index()
        )
        hr_crs.columns = ["Program Studi", "Mahasiswa_High_Risk"]
        hr_crs = hr_crs.sort_values("Mahasiswa_High_Risk", ascending=True)
        fig_hr = px.bar(
            hr_crs,
            x="Mahasiswa_High_Risk",
            y="Program Studi",
            orientation="h",
            text="Mahasiswa_High_Risk",
            color_discrete_sequence=["#C83E37"],
        )
        fig_hr.update_traces(textposition="outside")
        fig_hr.update_layout(
            xaxis_title="Jumlah Mahasiswa Aktif High Risk",
            yaxis_title="",
            margin=dict(t=15, b=15, l=10, r=25),
            height=340,
        )
        st.plotly_chart(fig_hr, width="stretch")

    st.subheader("Daftar Prioritas Intervensi Mahasiswa Aktif")
    fc1, fc2 = st.columns([1, 2])
    tier_filter = fc1.multiselect(
        "Filter Risk Tier",
        options=["High Risk", "Medium Risk", "Low Risk"],
        default=["High Risk", "Medium Risk"],
    )
    course_filter = fc2.multiselect(
        "Filter Program Studi",
        options=sorted(df_enr["Course_name"].unique()),
        default=[],
        placeholder="Semua Program Studi",
    )

    view_df = df_enr[df_enr["Predicted_risk_tier"].isin(tier_filter)].copy()
    if course_filter:
        view_df = view_df[view_df["Course_name"].isin(course_filter)]
    view_df = view_df.sort_values("Predicted_dropout_prob", ascending=False)

    show_cols = [
        "Student_ID",
        "Predicted_risk_tier",
        "Predicted_dropout_prob",
        "Course_name",
        "Tuition_status",
        "Debtor_status",
        "Scholarship_status",
        "Age_at_enrollment",
        "Curricular_units_1st_sem_approved",
        "Curricular_units_2nd_sem_approved",
        "Curricular_units_2nd_sem_grade",
    ]
    display_table = view_df[show_cols].rename(
        columns={
            "Predicted_risk_tier": "Risk Tier",
            "Predicted_dropout_prob": "Risk Prob",
            "Course_name": "Program Studi",
            "Tuition_status": "SPP",
            "Debtor_status": "Debtor",
            "Scholarship_status": "Beasiswa",
            "Age_at_enrollment": "Usia",
            "Curricular_units_1st_sem_approved": "MK Lulus S1",
            "Curricular_units_2nd_sem_approved": "MK Lulus S2",
            "Curricular_units_2nd_sem_grade": "Nilai S2",
        }
    )
    st.dataframe(
        display_table.style.format({"Risk Prob": "{:.1%}", "Nilai S2": "{:.2f}"}),
        width="stretch",
        height=360,
    )

    csv_bytes = display_table.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Unduh Daftar Prioritas Intervensi (CSV)",
        data=csv_bytes,
        file_name="jaya_jaya_early_warning_priority_list.csv",
        mime="text/csv",
    )


# ==============================================================================
# PAGE 3: SINGLE STUDENT DROPOUT PREDICTOR
# ==============================================================================

elif page == "🔮 Prediksi Risiko Individual":
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🔮 Prediksi Risiko Dropout Mahasiswa (Individual Simulator)</h1>
            <p>Simulasikan profil akademik & finansial mahasiswa untuk mendapatkan probabilitas risiko dropout, faktor pemicu utama, dan rekomendasi intervensi.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    defaults = meta["feature_defaults"]

    # Preset Personas for effortless reviewer testing
    PRESETS = {
        "🔴 Contoh: Risiko Tinggi (Tunggakan SPP & MK Gagal)": {
            "Course": 9119,
            "Daytime_evening_attendance": 0,
            "Gender": 1,
            "Age_at_enrollment": 27,
            "Marital_status": 2,
            "Tuition_fees_up_to_date": 0,
            "Debtor": 1,
            "Scholarship_holder": 0,
            "Admission_grade": 115.0,
            "Previous_qualification_grade": 120.0,
            "Curricular_units_1st_sem_enrolled": 6,
            "Curricular_units_1st_sem_evaluations": 6,
            "Curricular_units_1st_sem_approved": 2,
            "Curricular_units_1st_sem_grade": 10.5,
            "Curricular_units_2nd_sem_enrolled": 6,
            "Curricular_units_2nd_sem_evaluations": 4,
            "Curricular_units_2nd_sem_approved": 1,
            "Curricular_units_2nd_sem_grade": 9.5,
        },
        "🟡 Contoh: Risiko Menengah (Borderline — Butuh Bimbingan)": {
            "Course": 9147,
            "Daytime_evening_attendance": 1,
            "Gender": 1,
            "Age_at_enrollment": 22,
            "Marital_status": 1,
            "Tuition_fees_up_to_date": 1,
            "Debtor": 0,
            "Scholarship_holder": 0,
            "Admission_grade": 124.0,
            "Previous_qualification_grade": 126.0,
            "Curricular_units_1st_sem_enrolled": 6,
            "Curricular_units_1st_sem_evaluations": 8,
            "Curricular_units_1st_sem_approved": 4,
            "Curricular_units_1st_sem_grade": 11.4,
            "Curricular_units_2nd_sem_enrolled": 6,
            "Curricular_units_2nd_sem_evaluations": 8,
            "Curricular_units_2nd_sem_approved": 3,
            "Curricular_units_2nd_sem_grade": 10.8,
        },
        "🟢 Contoh: Risiko Rendah (Berprestasi & Beasiswa)": {
            "Course": 9500,
            "Daytime_evening_attendance": 1,
            "Gender": 0,
            "Age_at_enrollment": 19,
            "Marital_status": 1,
            "Tuition_fees_up_to_date": 1,
            "Debtor": 0,
            "Scholarship_holder": 1,
            "Admission_grade": 142.0,
            "Previous_qualification_grade": 145.0,
            "Curricular_units_1st_sem_enrolled": 7,
            "Curricular_units_1st_sem_evaluations": 7,
            "Curricular_units_1st_sem_approved": 7,
            "Curricular_units_1st_sem_grade": 14.5,
            "Curricular_units_2nd_sem_enrolled": 7,
            "Curricular_units_2nd_sem_evaluations": 7,
            "Curricular_units_2nd_sem_approved": 7,
            "Curricular_units_2nd_sem_grade": 14.8,
        },
    }

    st.markdown("**Pilih Profil Simulasi Cepat (atau ubah langsung di form bawah):**")
    p_cols = st.columns(3)
    if "active_preset" not in st.session_state:
        st.session_state["active_preset"] = list(PRESETS.keys())[0]

    for col, pname in zip(p_cols, PRESETS.keys()):
        if col.button(pname, width="stretch"):
            st.session_state["active_preset"] = pname

    preset = PRESETS[st.session_state["active_preset"]]

    with st.form("single_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### 1️⃣ Profil & Program Studi")
            course_keys = list(COURSE_MAP.keys())
            course_code = st.selectbox(
                "Program Studi",
                options=course_keys,
                index=course_keys.index(preset["Course"]),
                format_func=lambda k: f"{COURSE_MAP[k]} ({k})",
            )
            attendance = st.radio(
                "Jadwal Kuliah",
                options=[1, 0],
                index=0 if preset["Daytime_evening_attendance"] == 1 else 1,
                format_func=lambda k: ATTENDANCE_MAP[k],
                horizontal=True,
            )
            gender = st.radio(
                "Gender",
                options=[0, 1],
                index=0 if preset["Gender"] == 0 else 1,
                format_func=lambda k: GENDER_MAP[k],
                horizontal=True,
            )
            age = st.slider("Usia Saat Mendaftar (Tahun)", 17, 65, int(preset["Age_at_enrollment"]))
            marital_keys = list(MARITAL_STATUS_MAP.keys())
            marital = st.selectbox(
                "Status Pernikahan",
                options=marital_keys,
                index=marital_keys.index(preset["Marital_status"]),
                format_func=lambda k: MARITAL_STATUS_MAP[k],
            )
            app_keys = list(APPLICATION_MODE_MAP.keys())
            app_mode = st.selectbox(
                "Jalur Pendaftaran",
                options=app_keys,
                index=0,
                format_func=lambda k: APPLICATION_MODE_MAP[k],
            )

        with col2:
            st.markdown("#### 2️⃣ Finansial & Nilai Masuk")
            tuition_ok = st.radio(
                "Pembayaran SPP Lancar (Up to Date)?",
                options=[1, 0],
                index=0 if preset["Tuition_fees_up_to_date"] == 1 else 1,
                format_func=lambda k: "Ya (Lancar)" if k == 1 else "Tidak (Menunggak)",
                horizontal=True,
            )
            debtor = st.radio(
                "Memiliki Tunggakan (Debtor)?",
                options=[0, 1],
                index=0 if preset["Debtor"] == 0 else 1,
                format_func=lambda k: "Tidak" if k == 0 else "Ya (Debtor)",
                horizontal=True,
            )
            scholarship = st.radio(
                "Penerima Beasiswa?",
                options=[0, 1],
                index=0 if preset["Scholarship_holder"] == 0 else 1,
                format_func=lambda k: "Tidak" if k == 0 else "Ya (Beasiswa)",
                horizontal=True,
            )
            displaced = st.radio(
                "Mahasiswa Perantau (Displaced)?",
                options=[1, 0],
                index=0,
                format_func=lambda k: "Ya" if k == 1 else "Tidak",
                horizontal=True,
            )
            admission_grade = st.number_input(
                "Nilai Seleksi Masuk (0-200)",
                min_value=90.0,
                max_value=200.0,
                value=float(preset["Admission_grade"]),
                step=0.5,
            )
            prev_grade = st.number_input(
                "Nilai Pendidikan Sebelumnya (0-200)",
                min_value=90.0,
                max_value=200.0,
                value=float(preset["Previous_qualification_grade"]),
                step=0.5,
            )

        with col3:
            st.markdown("#### 3️⃣ Performa Akademik Sem 1 & 2")
            sc1, sc2 = st.columns(2)
            s1_enr = sc1.number_input("MK Diambil S1", 0, 26, int(preset["Curricular_units_1st_sem_enrolled"]))
            s1_app = sc2.number_input("MK Lulus S1", 0, 26, int(preset["Curricular_units_1st_sem_approved"]))
            s1_evl = sc1.number_input("Evaluasi S1", 0, 45, int(preset["Curricular_units_1st_sem_evaluations"]))
            s1_grd = sc2.number_input("Nilai Rata-Rata S1 (0-20)", 0.0, 20.0, float(preset["Curricular_units_1st_sem_grade"]), step=0.1)

            s2_enr = sc1.number_input("MK Diambil S2", 0, 26, int(preset["Curricular_units_2nd_sem_enrolled"]))
            s2_app = sc2.number_input("MK Lulus S2", 0, 26, int(preset["Curricular_units_2nd_sem_approved"]))
            s2_evl = sc1.number_input("Evaluasi S2", 0, 45, int(preset["Curricular_units_2nd_sem_evaluations"]))
            s2_grd = sc2.number_input("Nilai Rata-Rata S2 (0-20)", 0.0, 20.0, float(preset["Curricular_units_2nd_sem_grade"]), step=0.1)

        submitted = st.form_submit_button("🔍 Prediksi Risiko Dropout", type="primary", width="stretch")

    # Build full 36-feature input vector using defaults for secondary background fields
    input_row = dict(defaults)
    input_row.update(
        {
            "Course": int(course_code),
            "Daytime_evening_attendance": int(attendance),
            "Gender": int(gender),
            "Age_at_enrollment": int(age),
            "Marital_status": int(marital),
            "Application_mode": int(app_mode),
            "Tuition_fees_up_to_date": int(tuition_ok),
            "Debtor": int(debtor),
            "Scholarship_holder": int(scholarship),
            "Displaced": int(displaced),
            "Admission_grade": float(admission_grade),
            "Previous_qualification_grade": float(prev_grade),
            "Curricular_units_1st_sem_enrolled": int(s1_enr),
            "Curricular_units_1st_sem_evaluations": int(s1_evl),
            "Curricular_units_1st_sem_approved": int(min(s1_app, s1_enr)),
            "Curricular_units_1st_sem_grade": float(s1_grd if s1_app > 0 else 0.0),
            "Curricular_units_2nd_sem_enrolled": int(s2_enr),
            "Curricular_units_2nd_sem_evaluations": int(s2_evl),
            "Curricular_units_2nd_sem_approved": int(min(s2_app, s2_enr)),
            "Curricular_units_2nd_sem_grade": float(s2_grd if s2_app > 0 else 0.0),
        }
    )

    input_df = pd.DataFrame([input_row])[RAW_FEATURE_COLUMNS]
    prob = float(model.predict_proba(input_df)[0, 1])
    tier = classify_risk_tier(prob, OPT_THRESHOLD)

    st.divider()
    r1, r2 = st.columns([1, 1.35])

    with r1:
        gauge_color = PALETTE_RISK[tier]
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "font": {"size": 42, "color": gauge_color}},
                title={"text": "Probabilitas Risiko Dropout", "font": {"size": 16}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": gauge_color},
                    "steps": [
                        {"range": [0, OPT_THRESHOLD * 100], "color": "#E8F8F5"},
                        {"range": [OPT_THRESHOLD * 100, 70], "color": "#FEF9E7"},
                        {"range": [70, 100], "color": "#FDF2F2"},
                    ],
                    "threshold": {
                        "line": {"color": "#0F2942", "width": 3},
                        "thickness": 0.8,
                        "value": OPT_THRESHOLD * 100,
                    },
                },
            )
        )
        fig_gauge.update_layout(height=280, margin=dict(t=40, b=10, l=25, r=25))
        st.plotly_chart(fig_gauge, width="stretch")

    with r2:
        box_cls = "risk-high" if tier == "High Risk" else ("risk-med" if tier == "Medium Risk" else "risk-low")
        badge_icon = "🔴" if tier == "High Risk" else ("🟡" if tier == "Medium Risk" else "🟢")
        st.markdown(
            f"""
            <div class="risk-box {box_cls}">
                <h3 style="margin:0 0 0.35rem 0;">{badge_icon} Kategori Risiko: {tier} ({prob * 100:.1f}%)</h3>
                <p style="margin:0;">
                    Threshold operasional deteksi dini adalah <b>{OPT_THRESHOLD * 100:.0f}%</b>.
                    {'Mahasiswa ini sangat disarankan segera menerima intervensi bimbingan khusus.' if tier != 'Low Risk' else 'Mahasiswa berada di jalur kelulusan yang sehat.'}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        risks, positives, actions = explain_student_drivers(input_row)
        st.markdown("**Faktor Pemicu & Protektor Terdeteksi:**")
        pills_html = "".join(f'<span class="driver-pill pill-red">⚠️ {r}</span>' for r in risks)
        pills_html += "".join(f'<span class="driver-pill pill-green">✅ {p}</span>' for p in positives)
        st.markdown(pills_html, unsafe_allow_html=True)

        st.markdown("**Rekomendasi Tindak Lanjut Konselor Akademik:**")
        for a in actions:
            st.markdown(f"- {a}")


# ==============================================================================
# PAGE 4: BATCH CSV PREDICTION
# ==============================================================================

elif page == "📂 Prediksi Batch (CSV)":
    st.markdown(
        """
        <div class="hero-banner">
            <h1>📂 Prediksi Batch Mahasiswa (Upload CSV)</h1>
            <p>Unggah berkas CSV berisi data banyak mahasiswa sekaligus untuk mendapatkan skor probabilitas dropout & prioritas intervensi secara instan.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_df = pd.read_csv(DATA_PATH, sep=";")[RAW_FEATURE_COLUMNS].head(25)
    st.download_button(
        label="📄 Unduh Template Contoh CSV (25 Mahasiswa)",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="template_batch_students.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Unggah berkas CSV (pemisah `,` atau `;`)", type=["csv"])
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        try:
            text_head = raw_bytes[:1024].decode("utf-8", errors="ignore")
            sep = ";" if text_head.count(";") > text_head.count(",") else ","
            batch_df = pd.read_csv(uploaded, sep=sep)
        except Exception as exc:
            st.error(f"Gagal membaca CSV: {exc}")
            st.stop()

        missing_cols = [c for c in RAW_FEATURE_COLUMNS if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Kolom wajib berikut tidak ditemukan dalam CSV: {missing_cols}")
            st.stop()

        probs = model.predict_proba(batch_df[RAW_FEATURE_COLUMNS])[:, 1]
        out_df = batch_df.copy()
        out_df.insert(0, "Predicted_risk_tier", [classify_risk_tier(p, OPT_THRESHOLD) for p in probs])
        out_df.insert(0, "Predicted_dropout_prob", np.round(probs, 4))
        out_df.insert(0, "Course_name", out_df["Course"].map(COURSE_MAP).fillna("Other"))
        out_df = out_df.sort_values("Predicted_dropout_prob", ascending=False)

        b1, b2, b3 = st.columns(3)
        with b1:
            render_kpi("Total Baris Diproses", f"{len(out_df):,}", "Berhasil diprediksi")
        with b2:
            n_hr = int((out_df["Predicted_risk_tier"] == "High Risk").sum())
            render_kpi("High Risk (>=70%)", f"{n_hr:,}", f"{n_hr / len(out_df) * 100:.1f}%", "danger")
        with b3:
            n_mr = int((out_df["Predicted_risk_tier"] == "Medium Risk").sum())
            render_kpi("Medium Risk", f"{n_mr:,}", f"{n_mr / len(out_df) * 100:.1f}%", "warning")

        st.write("")
        st.dataframe(
            out_df[
                [
                    "Course_name",
                    "Predicted_risk_tier",
                    "Predicted_dropout_prob",
                    "Tuition_fees_up_to_date",
                    "Scholarship_holder",
                    "Age_at_enrollment",
                    "Curricular_units_2nd_sem_approved",
                    "Curricular_units_2nd_sem_grade",
                ]
            ].style.format({"Predicted_dropout_prob": "{:.1%}"}),
            width="stretch",
            height=360,
        )

        st.download_button(
            label="⬇️ Unduh Hasil Prediksi Batch (CSV)",
            data=out_df.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_dropout_batch.csv",
            mime="text/csv",
        )

"""Generates a clean, executive-grade static visual preview of the Jaya Jaya Institut
Student Performance & Early Warning Dashboard (`dashboard/dashboard-preview.png`)
directly from the curated dashboard CSV and model metadata.
"""

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "dashboard" / "student_performance_dashboard.csv"
META_PATH = BASE_DIR / "model" / "model_metadata.json"
OUT_IMG = BASE_DIR / "dashboard" / "dashboard-preview.png"


def main():
    df = pd.read_csv(CSV_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    total_n = len(df)
    n_drop = int((df["Status"] == "Dropout").sum())
    n_grad = int((df["Status"] == "Graduate").sum())
    n_enr = int((df["Status"] == "Enrolled").sum())
    enr_df = df[df["Status"] == "Enrolled"]
    n_hr = int((enr_df["Predicted_risk_tier"] == "High Risk").sum())
    overall_dr = n_drop / total_n * 100

    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(19, 11.8), facecolor="#F4F7FA")
    gs_kpi = gridspec.GridSpec(
        1, 4, left=0.035, right=0.975, top=0.88, bottom=0.765, wspace=0.14
    )
    gs_mid = gridspec.GridSpec(
        1, 12, left=0.145, right=0.975, top=0.705, bottom=0.415, wspace=0.75
    )
    gs_bot = gridspec.GridSpec(
        1, 12, left=0.195, right=0.975, top=0.345, bottom=0.065, wspace=0.75
    )

    # Top Title Banner
    fig.patches.append(
        plt.Rectangle(
            (0, 0.905),
            1,
            0.095,
            transform=fig.transFigure,
            facecolor="#0F2942",
            edgecolor="none",
            zorder=0,
        )
    )
    fig.text(
        0.035,
        0.958,
        "JAYA JAYA INSTITUT — STUDENT PERFORMANCE & DROPOUT EARLY WARNING DASHBOARD",
        color="#FFFFFF",
        fontsize=17,
        fontweight="bold",
        va="center",
    )
    fig.text(
        0.035,
        0.925,
        f"Dataset: 4.424 Mahasiswa  |  Model ML: {meta['model_name']} (Test ROC-AUC: {meta['test_metrics']['ROC_AUC']:.3f}, Recall: {meta['test_metrics']['Recall']*100:.1f}%)  |  Monitoring Retensi & Intervensi Dini",
        color="#CFE2F3",
        fontsize=10.5,
        va="center",
    )

    # Row 0: 4 KPI Cards
    kpis = [
        ("TOTAL MAHASISWA", f"{total_n:,}", f"{n_grad:,} Graduate | {n_enr:,} Enrolled", "#1B4965"),
        ("TINGKAT DROPOUT", f"{overall_dr:.1f}%", f"{n_drop:,} mahasiswa putus kuliah", "#C83E37"),
        ("DROPOUT SPP MENUNGGAK", "86.6%", "vs 24.7% jika SPP lancar (3.5x)", "#C83E37"),
        ("AKTIF HIGH RISK (>=70%)", f"{n_hr:,} Siswa", f"{n_hr/len(enr_df)*100:.1f}% dari {n_enr} mahasiswa aktif", "#E9A825"),
    ]
    for i, (title, val, sub, accent) in enumerate(kpis):
        ax = fig.add_subplot(gs_kpi[0, i])
        ax.set_facecolor("#FFFFFF")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#DCE3EC")
            sp.set_linewidth(1.0)
        ax.add_patch(plt.Rectangle((0, 0), 0.03, 1, transform=ax.transAxes, color=accent))
        ax.text(0.075, 0.77, title, transform=ax.transAxes, fontsize=9.5, fontweight="bold", color="#5C6B7A")
        ax.text(0.075, 0.37, val, transform=ax.transAxes, fontsize=21, fontweight="bold", color="#0F2942")
        ax.text(0.075, 0.12, sub, transform=ax.transAxes, fontsize=9, color="#6C7A89")

    # Row 1 Left (cols 0..5): Financial & Demographic Risk Drivers
    ax1 = fig.add_subplot(gs_mid[0, 0:5])
    ax1.set_facecolor("#FFFFFF")
    rows = []
    for col, lbl in [
        ("Tuition_status", "SPP"),
        ("Debtor_status", "Tunggakan"),
        ("Scholarship_status", "Beasiswa"),
        ("Gender_label", "Gender"),
        ("Attendance_label", "Jadwal"),
    ]:
        g = df.groupby(col)["Is_dropout"].agg(["size", "mean"])
        for k, r in g.iterrows():
            rows.append((f"{lbl}: {k}", r["mean"] * 100, int(r["size"])))
    fdf = pd.DataFrame(rows, columns=["Segmen", "DR", "N"]).sort_values("DR")
    colors1 = ["#C83E37" if v > overall_dr else "#1B4965" for v in fdf["DR"]]
    ax1.barh(fdf["Segmen"], fdf["DR"], color=colors1, height=0.68)
    ax1.axvline(overall_dr, color="#444444", linestyle="--", linewidth=1.1)
    for idx, (_, r) in enumerate(fdf.iterrows()):
        ax1.text(r["DR"] + 1.2, idx, f"{r['DR']:.1f}% (n={r['N']:,})", va="center", fontsize=8.3, fontweight="bold")
    ax1.set_xlim(0, 112)
    ax1.tick_params(axis="y", labelsize=8.8)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_title("1. Faktor Risiko Finansial & Demografi (% Dropout)", fontsize=11.5, fontweight="bold", pad=10, color="#0F2942")
    ax1.grid(axis="x", linestyle="--", alpha=0.45)

    # Row 1 Mid (cols 5..9): Academic Approval Trajectory Sem 1 -> Sem 2
    ax2 = fig.add_subplot(gs_mid[0, 5:9])
    ax2.set_facecolor("#FFFFFF")
    traj = df.groupby("Status")[["sem1_approval_rate", "sem2_approval_rate"]].mean() * 100
    pal = {"Graduate": "#1B4965", "Enrolled": "#E9A825", "Dropout": "#C83E37"}
    for st_name in ["Graduate", "Enrolled", "Dropout"]:
        vals = [traj.loc[st_name, "sem1_approval_rate"], traj.loc[st_name, "sem2_approval_rate"]]
        ax2.plot(["Semester 1", "Semester 2"], vals, marker="o", markersize=9, linewidth=3, color=pal[st_name], label=st_name)
        for j, v in enumerate(vals):
            off = 4.5 if st_name != "Dropout" else -7.5
            ax2.text(j, v + off, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9.5, color=pal[st_name])
    ax2.set_ylim(0, 112)
    ax2.set_xlim(-0.28, 1.28)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_title("2. Lintasan Kelulusan MK Sem 1 → 2", fontsize=11.5, fontweight="bold", pad=10, color="#0F2942")
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="#FFFFFF", framealpha=0.95)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)

    # Row 1 Right (cols 9..12): Active Cohort Risk Tiers (Enrolled)
    ax3 = fig.add_subplot(gs_mid[0, 9:12])
    ax3.set_facecolor("#FFFFFF")
    tier_order = ["High Risk", "Medium Risk", "Low Risk"]
    t_cnt = enr_df["Predicted_risk_tier"].value_counts().reindex(tier_order, fill_value=0)
    opt_pct = int(round(meta["optimal_threshold"] * 100))
    bars3 = ax3.bar([f"High\n(>=70%)", f"Medium\n({opt_pct}-69%)", f"Low\n(<{opt_pct}%)"], t_cnt.values, color=["#C83E37", "#E9A825", "#2A9D8F"], width=0.55)
    for b, v in zip(bars3, t_cnt.values):
        ax3.text(b.get_x() + b.get_width() / 2, v + 8, f"{v}\n({v/len(enr_df)*100:.1f}%)", ha="center", fontweight="bold", fontsize=9)
    ax3.set_ylim(0, max(t_cnt.values) * 1.30)
    ax3.set_title("3. Early Warning 794 Aktif", fontsize=11.5, fontweight="bold", pad=10, color="#0F2942")
    ax3.grid(axis="y", linestyle="--", alpha=0.45)

    # Row 2 Left (cols 0..7): Dropout Rate by Course
    ax4 = fig.add_subplot(gs_bot[0, 0:7])
    ax4.set_facecolor("#FFFFFF")
    crs = df.groupby("Course_name").agg(N=("Is_dropout", "size"), DR=("Is_dropout", "mean")).assign(DR=lambda x: x["DR"] * 100)
    crs = crs.sort_values("DR", ascending=True)
    c_colors = ["#C83E37" if v >= 45 else ("#E9A825" if v >= overall_dr else "#1B4965") for v in crs["DR"]]
    ax4.barh(crs.index, crs["DR"], color=c_colors, height=0.72)
    ax4.axvline(overall_dr, color="#444444", linestyle="--", linewidth=1.1, label=f"Rata-rata ({overall_dr:.1f}%)")
    for idx, (_, r) in enumerate(crs.iterrows()):
        ax4.text(r["DR"] + 0.8, idx, f"{r['DR']:.1f}% (n={int(r['N'])})", va="center", fontsize=8)
    ax4.set_xlim(0, 84)
    ax4.tick_params(axis="y", labelsize=8.3)
    ax4.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax4.set_title("4. Peta Tingkat Dropout Antar Program Studi (Transparansi Sampel n)", fontsize=11.5, fontweight="bold", pad=10, color="#0F2942")
    ax4.legend(loc="lower right", fontsize=8.5)
    ax4.grid(axis="x", linestyle="--", alpha=0.45)

    # Row 2 Right (cols 7..12): Dropout Rate by Age Group
    ax5 = fig.add_subplot(gs_bot[0, 7:12])
    ax5.set_facecolor("#FFFFFF")
    age_order = ["<=19", "20-22", "23-26", "27-35", ">35"]
    age_s = df.groupby("Age_group").agg(N=("Is_dropout", "size"), DR=("Is_dropout", "mean")).reindex(age_order)
    age_s["DR"] *= 100
    a_colors = ["#C83E37" if v > overall_dr else "#1B4965" for v in age_s["DR"]]
    bars5 = ax5.bar(age_s.index, age_s["DR"], color=a_colors, width=0.58)
    ax5.axhline(overall_dr, color="#444444", linestyle="--", linewidth=1.1, label=f"Rata-rata ({overall_dr:.1f}%)")
    for b, (_, r) in zip(bars5, age_s.iterrows()):
        ax5.text(
            b.get_x() + b.get_width() / 2,
            r["DR"] + 1.8,
            f"{r['DR']:.1f}%\n(n={int(r['N'])})",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=8.6,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
        )
    ax5.set_ylim(0, 76)
    ax5.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax5.set_xlabel("Kelompok Usia Saat Mendaftar (Tahun)", fontsize=9.5)
    ax5.set_title("5. Lonjakan Risiko Dropout Berdasarkan Usia Mendaftar", fontsize=11.5, fontweight="bold", pad=10, color="#0F2942")
    ax5.legend(loc="upper left", fontsize=8.5)
    ax5.grid(axis="y", linestyle="--", alpha=0.45)

    fig.text(
        0.035,
        0.015,
        "Sumber: Dataset Students' Performance Jaya Jaya Institut (N = 4.424) | Dihasilkan otomatis dari dashboard/student_performance_dashboard.csv",
        fontsize=8.5,
        color="#6C7A89",
    )

    OUT_IMG.parent.mkdir(exist_ok=True)
    fig.savefig(OUT_IMG, dpi=180)
    plt.close(fig)
    print(f"Dashboard preview saved to {OUT_IMG}")


if __name__ == "__main__":
    main()

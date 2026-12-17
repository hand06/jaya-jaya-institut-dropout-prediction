"""Shared utilities, label mappings, and leak-free feature engineering
for Jaya Jaya Institut Student Dropout Early Warning System.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ==============================================================================
# Official UCI / Dicoding Dataset Label Mappings
# ==============================================================================

COURSE_MAP: dict[int, str] = {
    33: "Biofuel Production Technologies",
    171: "Animation and Multimedia Design",
    8014: "Social Service (Evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication",
    9853: "Basic Education",
    9991: "Management (Evening)",
}

MARITAL_STATUS_MAP: dict[int, str] = {
    1: "Single",
    2: "Married",
    3: "Widower",
    4: "Divorced",
    5: "Facto Union",
    6: "Legally Separated",
}

APPLICATION_MODE_MAP: dict[int, str] = {
    1: "1st Phase - General Contingent",
    2: "Ordinance No. 612/93",
    5: "1st Phase - Special Contingent (Azores)",
    7: "Holders of Other Higher Courses",
    10: "Ordinance No. 854-B/99",
    15: "International Student (Bachelor)",
    16: "1st Phase - Special Contingent (Madeira)",
    17: "2nd Phase - General Contingent",
    18: "3rd Phase - General Contingent",
    26: "Ordinance No. 533-A/99 (Different Plan)",
    27: "Ordinance No. 533-A/99 (Other Institution)",
    39: "Over 23 Years Old",
    42: "Transfer",
    43: "Change of Course",
    44: "Technological Specialization Diploma",
    51: "Change of Institution/Course",
    53: "Short Cycle Diploma Holders",
    57: "Change of Institution/Course (Intl)",
}

PREV_QUAL_MAP: dict[int, str] = {
    1: "Secondary Education",
    2: "Higher Education - Bachelor's",
    3: "Higher Education - Degree",
    4: "Higher Education - Master's",
    5: "Higher Education - Doctorate",
    6: "Frequency of Higher Education",
    9: "12th Year - Not Completed",
    10: "11th Year - Not Completed",
    12: "Other - 11th Year",
    14: "10th Year of Schooling",
    15: "10th Year - Not Completed",
    19: "Basic Education 3rd Cycle",
    38: "Basic Education 2nd Cycle",
    39: "Technological Specialization Course",
    40: "Higher Education - Degree (1st Cycle)",
    42: "Professional Higher Technical Course",
    43: "Higher Education - Master (2nd Cycle)",
}

ATTENDANCE_MAP: dict[int, str] = {1: "Daytime", 0: "Evening"}
GENDER_MAP: dict[int, str] = {1: "Male", 0: "Female"}
YES_NO_MAP: dict[int, str] = {1: "Yes", 0: "No"}

RAW_FEATURE_COLUMNS: list[str] = [
    "Marital_status",
    "Application_mode",
    "Application_order",
    "Course",
    "Daytime_evening_attendance",
    "Previous_qualification",
    "Previous_qualification_grade",
    "Nacionality",
    "Mothers_qualification",
    "Fathers_qualification",
    "Mothers_occupation",
    "Fathers_occupation",
    "Admission_grade",
    "Displaced",
    "Educational_special_needs",
    "Debtor",
    "Tuition_fees_up_to_date",
    "Gender",
    "Scholarship_holder",
    "Age_at_enrollment",
    "International",
    "Curricular_units_1st_sem_credited",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_evaluations",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_1st_sem_without_evaluations",
    "Curricular_units_2nd_sem_credited",
    "Curricular_units_2nd_sem_enrolled",
    "Curricular_units_2nd_sem_evaluations",
    "Curricular_units_2nd_sem_approved",
    "Curricular_units_2nd_sem_grade",
    "Curricular_units_2nd_sem_without_evaluations",
    "Unemployment_rate",
    "Inflation_rate",
    "GDP",
]

NOMINAL_CATEGORICAL_COLS: list[str] = [
    "Marital_status",
    "Application_mode",
    "Course",
    "Previous_qualification",
    "Nacionality",
]


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    """Element-wise division returning 0.0 when denominator is 0."""
    return np.where(den > 0, num / den, 0.0)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless, leak-free domain feature engineering transformer.

    Creates academic trajectory, approval efficiency, curriculum-structure,
    and financial stress features strictly from each student's individual row.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        s1_enr = df["Curricular_units_1st_sem_enrolled"].astype(float)
        s1_app = df["Curricular_units_1st_sem_approved"].astype(float)
        s1_evl = df["Curricular_units_1st_sem_evaluations"].astype(float)
        s1_grd = df["Curricular_units_1st_sem_grade"].astype(float)
        s1_woe = df["Curricular_units_1st_sem_without_evaluations"].astype(float)

        s2_enr = df["Curricular_units_2nd_sem_enrolled"].astype(float)
        s2_app = df["Curricular_units_2nd_sem_approved"].astype(float)
        s2_evl = df["Curricular_units_2nd_sem_evaluations"].astype(float)
        s2_grd = df["Curricular_units_2nd_sem_grade"].astype(float)
        s2_woe = df["Curricular_units_2nd_sem_without_evaluations"].astype(float)

        df["sem1_approval_rate"] = _safe_div(s1_app, s1_enr)
        df["sem2_approval_rate"] = _safe_div(s2_app, s2_enr)
        df["total_enrolled"] = s1_enr + s2_enr
        df["total_approved"] = s1_app + s2_app
        df["total_evaluations"] = s1_evl + s2_evl
        df["total_without_eval"] = s1_woe + s2_woe
        df["overall_approval_rate"] = _safe_div(
            df["total_approved"], df["total_enrolled"]
        )
        df["avg_sem_grade"] = (s1_grd + s2_grd) / 2.0
        df["grade_change"] = s2_grd - s1_grd
        df["approved_change"] = s2_app - s1_app
        df["approval_rate_change"] = (
            df["sem2_approval_rate"] - df["sem1_approval_rate"]
        )
        df["no_curricular_units_flag"] = (df["total_enrolled"] == 0).astype(int)
        df["eval_efficiency_sem1"] = _safe_div(s1_app, s1_evl)
        df["eval_efficiency_sem2"] = _safe_div(s2_app, s2_evl)
        df["financial_risk_score"] = (
            (1 - df["Tuition_fees_up_to_date"].astype(float)) * 2.0
            + df["Debtor"].astype(float)
            - df["Scholarship_holder"].astype(float)
        )
        df["grade_admission_gap"] = (
            df["Admission_grade"].astype(float)
            - df["Previous_qualification_grade"].astype(float)
        )

        return df


def classify_risk_tier(prob: float, threshold: float = 0.40) -> str:
    """Map dropout probability into actionable intervention tiers."""
    if prob >= 0.70:
        return "High Risk"
    if prob >= threshold:
        return "Medium Risk"
    return "Low Risk"


def build_human_readable_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of raw student data enriched with human-readable columns
    suitable for BI dashboards (Looker Studio, Tableau Public, Metabase, Streamlit).
    """
    out = FeatureEngineer().transform(df.copy())
    out["Course_name"] = out["Course"].map(COURSE_MAP).fillna("Other")
    out["Marital_status_label"] = (
        out["Marital_status"].map(MARITAL_STATUS_MAP).fillna("Other")
    )
    out["Application_mode_label"] = (
        out["Application_mode"].map(APPLICATION_MODE_MAP).fillna("Other")
    )
    out["Previous_qualification_label"] = (
        out["Previous_qualification"].map(PREV_QUAL_MAP).fillna("Other")
    )
    out["Attendance_label"] = out["Daytime_evening_attendance"].map(ATTENDANCE_MAP)
    out["Gender_label"] = out["Gender"].map(GENDER_MAP)
    out["Tuition_status"] = out["Tuition_fees_up_to_date"].map(
        {1: "Up to Date", 0: "Overdue"}
    )
    out["Scholarship_status"] = out["Scholarship_holder"].map(
        {1: "Scholarship", 0: "Non-Scholarship"}
    )
    out["Debtor_status"] = out["Debtor"].map({1: "Debtor", 0: "Non-Debtor"})
    out["Displaced_status"] = out["Displaced"].map(YES_NO_MAP)
    out["International_status"] = out["International"].map(YES_NO_MAP)
    out["Age_group"] = pd.cut(
        out["Age_at_enrollment"],
        bins=[0, 19, 22, 26, 35, 100],
        labels=["<=19", "20-22", "23-26", "27-35", ">35"],
    ).astype(str)
    out["Academic_tier_sem2"] = pd.cut(
        out["sem2_approval_rate"],
        bins=[-0.01, 0.0, 0.5, 0.8, 1.01],
        labels=["0% Approved", "1-50% Approved", "51-80% Approved", ">80% Approved"],
    ).astype(str)
    if "Status" in out.columns:
        out["Is_dropout"] = (out["Status"] == "Dropout").astype(int)
    return out

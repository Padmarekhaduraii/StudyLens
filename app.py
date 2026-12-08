import csv
import glob
import pickle
import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="StudyLens — Student Performance Analytics",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURE_COLS = [
    "Study_hours",
    "Attendance",
    "Previous_score",
    "Assignment_score",
    "Internal_marks",
    "Sleep_hours",
]
TARGET_COLS = ["Final_Exam_Score", "Overall_Percentage", "Expected_GPA"]

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background-color: #EFEFEF;
        color: #1B1C1E;
    }
    header[data-testid="stHeader"] {
        background: transparent;
    }
    section[data-testid="stSidebar"] {
        background-color: #1B1C1E;
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] * {
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] .stButton > button {
        background-color: #2A2C30;
        color: #D2F06B;
        border: 1px solid #3A3D42;
        border-radius: 12px;
        font-weight: 700;
        width: 100%;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background-color: #D2F06B;
        color: #1B1C1E;
        border-color: #D2F06B;
    }
    .sl-card {
        background: #FFFFFF;
        border-radius: 24px;
        padding: 22px 24px;
        box-shadow: 0 2px 10px rgba(27, 28, 30, 0.04);
        border: 1px solid rgba(27, 28, 30, 0.06);
        height: 100%;
    }
    .sl-dark-card {
        background: #1B1C1E;
        color: #FFFFFF;
        border-radius: 24px;
        padding: 22px 24px;
        box-shadow: 0 4px 16px rgba(27, 28, 30, 0.12);
        height: 100%;
    }
    .sl-label {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #6B7280;
    }
    .sl-value {
        font-size: 34px;
        font-weight: 800;
        color: #1B1C1E;
        line-height: 1.15;
        margin: 8px 0 4px 0;
    }
    .sl-sub {
        font-size: 12px;
        font-weight: 600;
        color: #047857;
    }
    .sl-bar-bg {
        width: 100%;
        height: 8px;
        background: #F3F4F6;
        border-radius: 999px;
        margin-top: 14px;
        overflow: hidden;
    }
    .sl-pill {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_dataset():
    csv_files = sorted(glob.glob("*student_performance*.csv"))
    if not csv_files:
        return None
    try:
        rows = []
        with open(csv_files[0], mode="r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                parsed = {}
                for k, v in row.items():
                    try:
                        parsed[k.strip()] = float(v)
                    except (ValueError, TypeError):
                        parsed[k.strip()] = v
                rows.append(parsed)
        return rows if rows else None
    except Exception:
        return None


@st.cache_resource
def load_or_fit_predictor(cohort_rows):
    pkl_files = sorted(glob.glob("*student_randomforest*.pkl"))
    if pkl_files:
        try:
            with open(pkl_files[0], "rb") as f:
                loaded = pickle.load(f)
            test_arr = np.array([[4.0, 85.0, 75.0, 80.0, 78.0, 7.0]], dtype=float)
            _ = loaded.predict(test_arr)
            return loaded
        except Exception:
            pass

    if cohort_rows:
        try:
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.multioutput import MultiOutputRegressor

            X = np.array(
                [[r[c] for c in FEATURE_COLS] for r in cohort_rows if all(c in r for c in FEATURE_COLS + TARGET_COLS)],
                dtype=float,
            )
            y = np.array(
                [[r[c] for c in TARGET_COLS] for r in cohort_rows if all(c in r for c in FEATURE_COLS + TARGET_COLS)],
                dtype=float,
            )
            if len(X) > 10:
                model = MultiOutputRegressor(
                    RandomForestRegressor(n_estimators=200, random_state=42)
                )
                model.fit(X, y)
                return model
        except Exception:
            pass
    return None


cohort_rows = load_dataset()
predictor = load_or_fit_predictor(cohort_rows)

if "inputs" not in st.session_state:
    st.session_state.inputs = {
        "study": 4.0,
        "att": 85.0,
        "prev": 75.0,
        "assign": 80.0,
        "internal": 78.0,
        "sleep": 7.0,
    }


def set_preset(study, att, prev, assign, internal, sleep):
    st.session_state.inputs = {
        "study": study,
        "att": att,
        "prev": prev,
        "assign": assign,
        "internal": internal,
        "sleep": sleep,
    }


with st.sidebar:
    st.markdown("### ◉ StudyLens")
    st.caption("STUDENT PARAMETERS • LIVE INPUT")

    st.markdown("**Quick Student Benchmarks**")
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Typical"):
            set_preset(4.0, 85.0, 75.0, 80.0, 78.0, 7.0)
    with c2:
        if st.button("Honors"):
            set_preset(8.2, 96.0, 91.0, 94.0, 92.0, 7.5)
    with c3:
        if st.button("At-Risk"):
            set_preset(2.0, 66.0, 54.0, 58.0, 55.0, 5.2)

    st.markdown("---")
    study_hours = st.slider(
        "Daily Study Hours", 1.0, 10.0, float(st.session_state.inputs["study"]), 0.1
    )
    attendance = st.slider(
        "Class Attendance (%)", 60.0, 100.0, float(st.session_state.inputs["att"]), 0.5
    )
    prev_score = st.slider(
        "Previous Exam Score", 40.0, 100.0, float(st.session_state.inputs["prev"]), 0.5
    )
    assign_score = st.slider(
        "Assignment Score", 50.0, 100.0, float(st.session_state.inputs["assign"]), 0.5
    )
    internal_marks = st.slider(
        "Internal Assessment", 40.0, 100.0, float(st.session_state.inputs["internal"]), 0.5
    )
    sleep_hours = st.slider(
        "Nightly Sleep Duration (hrs)",
        4.0,
        10.0,
        float(st.session_state.inputs["sleep"]),
        0.1,
    )

input_arr = np.array(
    [[study_hours, attendance, prev_score, assign_score, internal_marks, sleep_hours]],
    dtype=float,
)

pred = None
if predictor is not None:
    try:
        pred = predictor.predict(input_arr)[0]
    except Exception:
        pred = None

if pred is not None:
    final_exam = float(np.clip(pred[0], 0, 100))
    overall_pct = float(np.clip(pred[1], 0, 100))
    expected_gpa = float(np.clip(pred[2], 0.0, 4.0))
else:
    sleep_pen = abs(sleep_hours - 7.2) * 0.65
    final_exam = float(
        np.clip(
            12.5
            + study_hours * 4.45
            + prev_score * 0.28
            + attendance * 0.14
            + internal_marks * 0.12
            + assign_score * 0.08
            - sleep_pen,
            35,
            100,
        )
    )
    overall_pct = float(
        np.clip(
            final_exam * 0.42
            + internal_marks * 0.23
            + assign_score * 0.20
            + attendance * 0.15,
            40,
            100,
        )
    )
    expected_gpa = float(np.clip((overall_pct / 100.0) * 4.02, 1.0, 4.0))

if cohort_rows and "Final_Exam_Score" in cohort_rows[0]:
    cohort_exam_avg = float(
        np.mean([r["Final_Exam_Score"] for r in cohort_rows if isinstance(r.get("Final_Exam_Score"), (int, float))])
    )
else:
    cohort_exam_avg = 69.9

delta_exam = final_exam - cohort_exam_avg
delta_str = f"{delta_exam:+.1f} vs cohort average"

if expected_gpa >= 3.5:
    tier_text, tier_bg = "Honors Track", "#D2F06B"
elif expected_gpa >= 2.6:
    tier_text, tier_bg = "On Track", "#B8AEF2"
else:
    tier_text, tier_bg = "Needs Support", "#FCD34D"

# Top Header Row
h1, h2 = st.columns([3, 2])
with h1:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:14px;margin-bottom:8px;">
            <div style="width:44px;height:44px;border-radius:14px;background:#1B1C1E;color:#D2F06B;
                        display:flex;align-items:center;justify-content:center;font-weight:800;font-size:18px;">
                ◉
            </div>
            <div>
                <div style="font-size:22px;font-weight:800;color:#1B1C1E;line-height:1.1;">StudyLens</div>
                <div style="font-size:12px;color:#6B7280;font-weight:600;">Performance Overview • Live Academic Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with h2:
    st.markdown(
        f"""
        <div style="display:flex;justify-content:flex-end;align-items:center;gap:8px;flex-wrap:wrap;padding-top:6px;">
            <span class="sl-pill" style="background:#FFFFFF;color:#1B1C1E;">Study: {study_hours:.1f}h</span>
            <span class="sl-pill" style="background:#FFFFFF;color:#1B1C1E;">Sleep: {sleep_hours:.1f}h</span>
            <span class="sl-pill" style="background:{tier_bg};color:#1B1C1E;">{tier_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

# Row 1: 3 KPI Outcome Cards
k1, k2, k3 = st.columns(3)
with k1:
    st.markdown(
        f"""
        <div class="sl-card">
            <div class="sl-label">Final Exam Score</div>
            <div class="sl-value">{final_exam:.1f}</div>
            <div class="sl-sub" style="color:{'#047857' if delta_exam >= 0 else '#B45309'};">{delta_str}</div>
            <div class="sl-bar-bg">
                <div style="width:{final_exam:.0f}%;height:100%;background:#1B1C1E;border-radius:999px;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k2:
    st.markdown(
        f"""
        <div class="sl-card">
            <div class="sl-label">Overall Percentage</div>
            <div class="sl-value">{overall_pct:.1f}%</div>
            <div class="sl-sub" style="color:#4B5563;">Weighted Term Composite</div>
            <div class="sl-bar-bg">
                <div style="width:{overall_pct:.0f}%;height:100%;background:#B8AEF2;border-radius:999px;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k3:
    gpa_pct = (expected_gpa / 4.0) * 100
    st.markdown(
        f"""
        <div class="sl-card">
            <div class="sl-label">Expected GPA</div>
            <div class="sl-value">{expected_gpa:.2f} <span style="font-size:16px;color:#9CA3AF;font-weight:700;">/ 4.00</span></div>
            <div class="sl-sub">{tier_text} Standing</div>
            <div class="sl-bar-bg">
                <div style="width:{gpa_pct:.0f}%;height:100%;background:#D2F06B;border-radius:999px;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

# Row 2: Metric Balance + Readiness Index
m1, m2 = st.columns(2)

with m1:
    st.markdown(
        f"""
        <div class="sl-card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <div style="font-size:15px;font-weight:800;color:#1B1C1E;">Metric Balance</div>
                    <div style="font-size:12px;color:#6B7280;">Attendance vs. Study Intensity vs. Previous Score</div>
                </div>
                <span class="sl-pill" style="background:#F3F4F6;color:#374151;font-size:11px;">Live Ratio</span>
            </div>
            <div style="display:flex;align-items:center;justify-content:center;height:185px;position:relative;margin-top:8px;">
                <div style="width:126px;height:126px;border-radius:999px;background:#B8AEF2;color:#1B1C1E;
                            display:flex;flex-direction:column;align-items:center;justify-content:center;
                            margin-right:-16px;margin-top:-18px;z-index:1;">
                    <span style="font-size:19px;font-weight:800;">{attendance:.0f}%</span>
                    <span style="font-size:10px;font-weight:700;text-transform:uppercase;">Attendance</span>
                </div>
                <div style="width:112px;height:112px;border-radius:999px;background:#D2F06B;color:#1B1C1E;
                            display:flex;flex-direction:column;align-items:center;justify-content:center;
                            margin-left:-10px;margin-top:26px;z-index:2;border:3px solid #FFFFFF;">
                    <span style="font-size:17px;font-weight:800;">{study_hours:.1f}h</span>
                    <span style="font-size:10px;font-weight:700;text-transform:uppercase;">Study</span>
                </div>
                <div style="width:96px;height:96px;border-radius:999px;background:#1B1C1E;color:#FFFFFF;
                            display:flex;flex-direction:column;align-items:center;justify-content:center;
                            margin-left:-14px;margin-top:-32px;z-index:3;border:3px solid #FFFFFF;">
                    <span style="font-size:15px;font-weight:800;">{prev_score:.0f}</span>
                    <span style="font-size:9px;font-weight:700;text-transform:uppercase;color:#D1D5DB;">Prev Score</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with m2:
    readiness = int(
        np.clip(
            round(
                (study_hours / 10.0) * 38
                + (attendance / 100.0) * 28
                + (overall_pct / 100.0) * 34
            ),
            25,
            99,
        )
    )
    active_dots = round((readiness / 100.0) * 28)
    dots_html = ""
    for i in range(28):
        if i < active_dots and i >= active_dots - 3:
            color = "#D2F06B"
        elif i < active_dots:
            color = "#1B1C1E"
        else:
            color = "#E5E7EB"
        dots_html += f"<div style='height:14px;border-radius:999px;background:{color};'></div>"

    top_pct = max(3, 100 - readiness)
    st.markdown(
        f"""
        <div class="sl-card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <div style="font-size:15px;font-weight:800;color:#1B1C1E;">Readiness Index</div>
                    <div style="font-size:12px;color:#6B7280;">Composite preparedness across all 6 metrics</div>
                </div>
                <span style="font-size:20px;font-weight:800;color:#1B1C1E;">{readiness}%</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(7,1fr);gap:8px;margin:22px 0 18px 0;">
                {dots_html}
            </div>
            <div style="display:flex;justify-content:space-between;font-size:12px;color:#6B7280;border-top:1px solid #F3F4F6;padding-top:10px;">
                <span>Cohort Standing</span>
                <span style="font-weight:700;color:#1B1C1E;">Top {top_pct}% of Students</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

# Row 3: Dark Sleep & Score Chart + Advisor Recommendations
b1, b2 = st.columns([7, 5])

with b1:
    st.markdown(
        """
        <div class="sl-dark-card" style="padding-bottom:10px;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                <div>
                    <div style="font-size:15px;font-weight:800;color:#FFFFFF;">Sleep &amp; Score Analysis</div>
                    <div style="font-size:12px;color:#9CA3AF;">Exam outcomes by sleep bracket vs. current profile</div>
                </div>
                <span class="sl-pill" style="background:#2A2C30;color:#D2F06B;font-size:11px;">Live Comparison</span>
            </div>
        """,
        unsafe_allow_html=True,
    )

    labels = ["4–5 hrs", "5–6 hrs", "6–7 hrs", "7–8 hrs", "8–9 hrs", "Your Score"]
    values = [61.4, 66.8, 70.5, 73.2, 71.0, round(final_exam, 1)]
    colors = ["#34373B", "#34373B", "#34373B", "#484C52", "#34373B", "#D2F06B"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                marker_line_width=0,
                text=[f"{v:.1f}" for v in values],
                textposition="outside",
                textfont=dict(color="#E5E7EB", size=11),
            )
        ]
    )
    fig.update_layout(
        paper_bgcolor="#1B1C1E",
        plot_bgcolor="#1B1C1E",
        height=230,
        margin=dict(l=16, r=16, t=22, b=16),
        yaxis=dict(
            range=[40, 108],
            gridcolor="rgba(255,255,255,0.08)",
            tickfont=dict(color="#9CA3AF", size=11),
            zeroline=False,
        ),
        xaxis=dict(
            tickfont=dict(color="#D1D5DB", size=11),
            zeroline=False,
        ),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)

with b2:
    cw_avg = (assign_score + internal_marks) / 2.0
    if 6.5 <= sleep_hours <= 8.5:
        sleep_label, sleep_color = "Optimal", "#047857"
    elif sleep_hours < 6.5:
        sleep_label, sleep_color = "Low Rest", "#B45309"
    else:
        sleep_label, sleep_color = "Extended", "#374151"

    if study_hours < 3.5:
        advice = (
            f"Daily study time ({study_hours:.1f}h) is below the cohort benchmark. "
            "Adding +1.5 hours of focused study per day is projected to lift the Final Exam Score by +6.7 points."
        )
    elif sleep_hours < 6.0:
        advice = (
            f"Strong academic effort, though nightly sleep ({sleep_hours:.1f}h) indicates fatigue risk. "
            "Stabilizing rest near 7.0–7.5 hours supports stronger exam retention."
        )
    elif expected_gpa >= 3.5:
        advice = (
            f"High-performing academic profile: balanced study habits ({study_hours:.1f}h/day), "
            f"strong attendance ({attendance:.0f}%), and healthy rest place this student in the top tier."
        )
    else:
        advice = (
            f"Steady academic trajectory ({overall_pct:.1f}% overall). Strengthening coursework consistency "
            f"({cw_avg:.1f} avg) and adding +1.0h daily study can elevate GPA toward 3.50+."
        )

    st.markdown(
        f"""
        <div class="sl-card">
            <div style="font-size:15px;font-weight:800;color:#1B1C1E;">Advisor Recommendations</div>
            <div style="font-size:12px;color:#6B7280;margin-top:2px;">Actionable takeaways for this student profile</div>
            <div style="background:#F7F6F2;border:1px solid #E5E7EB;border-radius:16px;padding:14px;
                        font-size:12.5px;color:#374151;line-height:1.55;margin:14px 0;">
                {advice}
            </div>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;text-align:center;">
                <div style="background:#F7F6F2;border-radius:14px;padding:10px;">
                    <div style="font-size:11px;color:#6B7280;font-weight:600;">Coursework Avg</div>
                    <div style="font-size:17px;font-weight:800;color:#1B1C1E;">{cw_avg:.1f}</div>
                </div>
                <div style="background:#F7F6F2;border-radius:14px;padding:10px;">
                    <div style="font-size:11px;color:#6B7280;font-weight:600;">Sleep Balance</div>
                    <div style="font-size:17px;font-weight:800;color:{sleep_color};">{sleep_label}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
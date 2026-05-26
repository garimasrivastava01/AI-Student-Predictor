"""
🎓 AI Student Performance & Placement Prediction System v4.0
- Existing student name → auto-fill details
- New student → properly save to CSV
- Fully dynamic & advanced
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

# ──────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="🎓 AI Student Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────
# CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

.main-header {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    padding: 2.5rem 2rem; border-radius: 20px; color: white;
    text-align: center; margin-bottom: 2rem;
    box-shadow: 0 20px 60px rgba(15,12,41,0.6);
    border: 1px solid rgba(255,255,255,0.08);
}
.main-header h1 { font-size: 2.8rem; font-weight: 800; margin: 0; letter-spacing: -1px; }
.main-header p  { font-size: 1rem; opacity: 0.65; margin: 0.4rem 0 0 0; }
.badge {
    display: inline-block; background: rgba(102,126,234,0.25);
    border: 1px solid rgba(102,126,234,0.5); border-radius: 20px;
    padding: 0.25rem 1.2rem; font-size: 0.75rem; margin-top: 0.8rem;
    letter-spacing: 1px; color: #a0b4ff;
}

.autofill-banner {
    background: linear-gradient(135deg, #11998e22, #38ef7d22);
    border: 2px solid #11998e55; border-radius: 12px;
    padding: 0.8rem 1.2rem; color: #11998e; font-weight: 600;
    margin-bottom: 1rem; font-size: 0.92rem;
}
.new-student-banner {
    background: linear-gradient(135deg, #667eea22, #764ba222);
    border: 2px solid #667eea55; border-radius: 12px;
    padding: 0.8rem 1.2rem; color: #667eea; font-weight: 600;
    margin-bottom: 1rem; font-size: 0.92rem;
}

.result-pass {
    background: linear-gradient(135deg, #11998e, #38ef7d);
    padding: 1.5rem; border-radius: 15px; color: white; text-align: center;
    font-size: 1.6rem; font-weight: 700; margin: 0.5rem 0;
    box-shadow: 0 8px 25px rgba(17,153,142,0.4);
}
.result-fail {
    background: linear-gradient(135deg, #eb3349, #f45c43);
    padding: 1.5rem; border-radius: 15px; color: white; text-align: center;
    font-size: 1.6rem; font-weight: 700; margin: 0.5rem 0;
    box-shadow: 0 8px 25px rgba(235,51,73,0.4);
}
.suggestion-box {
    background: linear-gradient(135deg, #f8f9ff, #eef0ff);
    border-left: 4px solid #667eea;
    padding: 0.85rem 1.2rem; border-radius: 10px; margin: 0.4rem 0;
    color: #333; font-size: 0.92rem;
    box-shadow: 0 2px 8px rgba(102,126,234,0.1);
}
.section-title {
    font-size: 1.2rem; font-weight: 700; color: #1a1a2e;
    border-bottom: 3px solid #667eea; padding-bottom: 0.4rem;
    margin: 1.5rem 0 1rem 0;
}
div[data-testid="metric-container"] {
    background: white; border-radius: 12px; padding: 1rem;
    box-shadow: 0 3px 15px rgba(0,0,0,0.08); border-top: 3px solid #667eea;
}
.stButton > button {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    color: white !important; border: none !important; border-radius: 10px !important;
    padding: 0.7rem 2rem !important; font-weight: 700 !important;
    font-size: 1rem !important; width: 100% !important;
    box-shadow: 0 5px 20px rgba(102,126,234,0.35) !important;
    transition: all 0.3s !important;
}
.stButton > button:hover { transform: translateY(-2px) !important; }
.stTextInput > div > input {
    border-radius: 10px !important; border: 2px solid #e0e7ff !important;
    padding: 0.6rem 1rem !important; font-size: 1rem !important;
}
.stTextInput > div > input:focus { border-color: #667eea !important; box-shadow: 0 0 0 3px rgba(102,126,234,0.15) !important; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Data load (always fresh, no cache on data)
# ──────────────────────────────────────────────
CSV_PATH = "student_data.csv"

def load_df():
    return pd.read_csv(CSV_PATH)

def save_df(dataframe):
    dataframe.to_csv(CSV_PATH, index=False)

# ──────────────────────────────────────────────
# ML Models (cached so they don't retrain every click)
# ──────────────────────────────────────────────
FCOLS = ['attendance','math_marks','science_marks','english_marks',
         'programming_marks','communication_skills','technical_skills',
         'internship','projects','cgpa']

@st.cache_resource
def train_models():
    df = load_df()
    X = df[FCOLS]
    X_tr, X_te, yp_tr, yp_te = train_test_split(X, df['pass_fail'],  test_size=0.2, random_state=42)
    _,    _,    yl_tr, yl_te  = train_test_split(X, df['placement'], test_size=0.2, random_state=42)
    dt = DecisionTreeClassifier(max_depth=5, random_state=42)
    rf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
    dt.fit(X_tr, yp_tr); rf.fit(X_tr, yl_tr)
    return dt, rf, accuracy_score(yp_te, dt.predict(X_te)), accuracy_score(yl_te, rf.predict(X_te))

dt_model, rf_model, pass_acc, place_acc = train_models()


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def predict(d):
    X = pd.DataFrame([d])[FCOLS]
    return int(dt_model.predict(X)[0]), round(rf_model.predict_proba(X)[0][1]*100, 1)

def get_suggestions(d):
    tips = []
    if d['attendance']          < 75: tips.append("📅 Attendance is below 75%. Attending regular classes is the top priority!")
    if d['cgpa']                < 6.0: tips.append("📚 CGPA is below 6.0. Make notes for every subject and revise regularly.")
    if d['programming_marks']   < 60: tips.append("💻 Programming skills are weak. Solve at least 1 problem daily on LeetCode / HackerRank.")
    if d['math_marks']          < 60: tips.append("🔢 Math marks are low. A strong base is required for aptitude tests.")
    if d['english_marks']       < 60: tips.append("📖 Improve your English. Read a newspaper daily and practise writing.")
    if d['communication_skills']< 6:  tips.append("🗣️ Communication skills are weak. Join group discussions and mock interviews.")
    if d['technical_skills']    < 6:  tips.append("🔧 Improve technical skills. Take free courses on Coursera / Udemy.")
    if d['internship']          == 0: tips.append("🏢 No internship completed. Industry exposure is critical for placement — apply now!")
    if not tips:
        tips.append("🌟 Excellent performance! You are fully ready for placement.")
        tips.append("💼 Keep up with mock interviews and competitive coding — aim for top companies!")
    return tips

def show_prediction_results(name, student_data):
    """Reusable function to show full prediction UI"""
    pass_pred, place_prob = predict(student_data)
    tips = get_suggestions(student_data)

    st.markdown(f"### 📊 Result: **{name}**")

    r1, r2 = st.columns(2)
    with r1:
        if pass_pred == 1:
            st.markdown('<div class="result-pass">✅ PASS<br><span style="font-size:1rem;font-weight:400">Student is predicted to pass!</span></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result-fail">❌ FAIL RISK<br><span style="font-size:1rem;font-weight:400">Immediate attention required!</span></div>', unsafe_allow_html=True)
    with r2:
        pc = "135deg,#11998e,#38ef7d" if place_prob>=70 else "135deg,#f0a500,#f8d800" if place_prob>=50 else "135deg,#eb3349,#f45c43"
        pl = "High 🟢" if place_prob>=70 else "Medium 🟡" if place_prob>=50 else "Low 🔴"
        st.markdown(f"""
        <div style="background:linear-gradient({pc});padding:1.5rem;border-radius:15px;
                    color:white;text-align:center;box-shadow:0 8px 25px rgba(0,0,0,0.2)">
            <div style="font-size:0.85rem;opacity:0.85">🏢 Placement Probability</div>
            <div style="font-size:2.5rem;font-weight:800;line-height:1.1">{place_prob}%</div>
            <div style="font-size:0.9rem">{pl} Chances</div>
        </div>""", unsafe_allow_html=True)

    # Charts
    ch1, ch2 = st.columns(2)
    with ch1:
        # Gauge
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.barh(0, 100, height=0.5, color='#f0f0f0', edgecolor='none')
        bc = "#11998e" if place_prob>=70 else "#f0a500" if place_prob>=50 else "#eb3349"
        ax.barh(0, place_prob, height=0.5, color=bc, edgecolor='none')
        ax.axvline(70, color='#667eea', linestyle='--', lw=2, alpha=0.8, label='Target 70%')
        ax.text(min(place_prob+2, 91), 0, f'{place_prob}%', va='center', fontweight='bold', fontsize=13)
        ax.set_xlim(0,100); ax.set_ylim(-0.5,0.5); ax.set_yticks([])
        ax.set_xlabel('Placement Probability (%)'); ax.legend(fontsize=9)
        ax.set_title('Placement Gauge', fontweight='bold'); fig.patch.set_alpha(0)
        plt.tight_layout(); st.pyplot(fig, use_container_width=True)

    with ch2:
        # Radar
        cats   = ['Attend.','Math','Science','English','Prog.','Comm.','Tech.']
        vals_r = [
            student_data['attendance'], student_data['math_marks'],
            student_data['science_marks'], student_data['english_marks'],
            student_data['programming_marks'],
            student_data['communication_skills']*10,
            student_data['technical_skills']*10
        ]
        N = len(cats)
        angles = [n/N*2*np.pi for n in range(N)] + [0]
        vals_n = [v/100 for v in vals_r] + [vals_r[0]/100]
        fig2, ax2 = plt.subplots(figsize=(5,4), subplot_kw=dict(polar=True))
        ax2.fill(angles, vals_n, alpha=0.25, color='#667eea')
        ax2.plot(angles, vals_n, 'o-', lw=2.5, color='#667eea', markersize=6)
        ax2.set_xticks(angles[:-1]); ax2.set_xticklabels(cats, fontsize=9, fontweight='600')
        ax2.set_ylim(0,1); ax2.set_yticklabels([])
        ax2.set_title(f'Skills Radar — {name}', fontweight='bold', pad=20)
        fig2.patch.set_alpha(0); st.pyplot(fig2, use_container_width=True)

    # Subject bar
    fig3, ax3 = plt.subplots(figsize=(8, 3))
    subs = ['Math','Science','English','Programming']
    mks  = [student_data['math_marks'], student_data['science_marks'],
            student_data['english_marks'], student_data['programming_marks']]
    clrs = ['#11998e' if m>=60 else '#eb3349' for m in mks]
    bars = ax3.barh(subs, mks, color=clrs, edgecolor='none', height=0.5)
    ax3.axvline(60, color='gray', linestyle='--', alpha=0.6, label='Pass Line (60)')
    for bar, m in zip(bars, mks):
        ax3.text(bar.get_width()+1, bar.get_y()+bar.get_height()/2,
                 f'{m}', va='center', fontweight='bold', fontsize=11)
    ax3.set_xlim(0,115); ax3.set_xlabel('Marks')
    ax3.set_title(f'Subject-wise Marks — {name}', fontweight='bold')
    ax3.legend(); fig3.patch.set_alpha(0); plt.tight_layout()
    st.pyplot(fig3, use_container_width=True)

    # Suggestions
    st.markdown('<div class="section-title">💡 AI Improvement Suggestions</div>', unsafe_allow_html=True)
    for t in tips:
        st.markdown(f'<div class="suggestion-box">{t}</div>', unsafe_allow_html=True)

    return pass_pred, place_prob


# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
df = load_df()

st.markdown("""
<div class="main-header">
    <h1>🎓 AI Student Predictor</h1>
    <p>Smart performance & placement prediction — auto-fill, save, analyse</p>
    <div class="badge">✨ Decision Tree + Random Forest | v4.0 Advanced</div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1: st.metric("🤖 Pass/Fail Accuracy",   f"{pass_acc*100:.1f}%")
with c2: st.metric("🏢 Placement Accuracy",   f"{place_acc*100:.1f}%")
with c3: st.metric("👥 Total Students",        len(df))
with c4: st.metric("⚠️ At-Risk",               len(df[(df['attendance']<75)|(df['cgpa']<6.0)]))
st.markdown("---")


# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
st.sidebar.markdown("## 📌 Navigation")
page = st.sidebar.radio("", [
    "🔍 Predict / Search Student",
    "➕ Add New Student",
    "🏠 Dashboard",
    "📊 Class Analytics",
    "📋 Student Records",
])
st.sidebar.markdown("---")
st.sidebar.markdown(f"""
**📈 Quick Stats**
- Total: **{len(df)}** students
- Pass Rate: **{df['pass_fail'].mean()*100:.0f}%**
- Avg CGPA: **{df['cgpa'].mean():.2f}**
- Placed: **{df['placement'].mean()*100:.0f}%**
""")


# ══════════════════════════════════════════════════
# PAGE 1 — PREDICT / SEARCH STUDENT (AUTO-FILL)
# ══════════════════════════════════════════════════
if page == "🔍 Predict / Search Student":
    st.markdown('<div class="section-title">🔍 Predict a Student</div>', unsafe_allow_html=True)

    # ── Name input with autocomplete list ──
    all_names = df['name'].tolist()
    student_name = st.text_input(
        "👤 Enter Student Name",
        placeholder="Type a name — existing student details will auto-fill...",
    )

    # ── Check if name matches existing student ──
    existing_match = None
    if student_name.strip():
        # Exact match first
        exact = df[df['name'].str.lower() == student_name.strip().lower()]
        if not exact.empty:
            existing_match = exact.iloc[0]
        else:
            # Partial match
            partial = df[df['name'].str.lower().str.contains(student_name.strip().lower(), na=False)]
            if len(partial) == 1:
                existing_match = partial.iloc[0]
            elif len(partial) > 1:
                st.info(f"🔎 **{len(partial)} students** found with that name — please select one:")
                sel_name = st.selectbox("Select a student:", partial['name'].tolist())
                existing_match = partial[partial['name'] == sel_name].iloc[0]

    # ── Auto-fill or manual sliders ──
    if existing_match is not None:
        st.markdown(f'<div class="autofill-banner">✅ <b>{existing_match["name"]}</b> found! Details have been auto-filled — you can still adjust them.</div>', unsafe_allow_html=True)
        d_att  = int(existing_match['attendance'])
        d_math = int(existing_match['math_marks'])
        d_sci  = int(existing_match['science_marks'])
        d_eng  = int(existing_match['english_marks'])
        d_prog = int(existing_match['programming_marks'])
        d_comm = int(existing_match['communication_skills'])
        d_tech = int(existing_match['technical_skills'])
        d_cgpa = float(existing_match['cgpa'])
        d_proj = int(existing_match['projects'])
        d_intn = int(existing_match['internship'])
    else:
        if student_name.strip():
            st.markdown('<div class="new-student-banner">🆕 New student — please fill in the details manually and predict!</div>', unsafe_allow_html=True)
        d_att  = 75; d_math = 70; d_sci  = 70; d_eng  = 70; d_prog = 70
        d_comm = 7;  d_tech = 7;  d_cgpa = 7.0; d_proj = 1; d_intn = 0

    st.markdown("#### 📋 Student Details")
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("**📚 Academic Marks (0–100)**")
        attendance        = st.slider("📅 Attendance %",       0, 100, d_att)
        math_marks        = st.slider("🔢 Mathematics",        0, 100, d_math)
        science_marks     = st.slider("🔬 Science",            0, 100, d_sci)
        english_marks     = st.slider("📖 English",            0, 100, d_eng)
        programming_marks = st.slider("💻 Programming / CS",   0, 100, d_prog)
        cgpa              = st.slider("📈 CGPA (0.0–10.0)",    0.0, 10.0, d_cgpa, 0.1)

    with col2:
        st.markdown("**🛠️ Skills & Experience**")
        comm       = st.slider("🗣️ Communication (1–10)",    1, 10, d_comm)
        tech       = st.slider("🔧 Technical Skills (1–10)", 1, 10, d_tech)
        projects   = st.number_input("🚀 Number of Projects",     0, 30, d_proj)
        internship = st.radio("🏢 Internship Completed?",
                              ["✅ Yes", "❌ No"],
                              index=0 if d_intn==1 else 1,
                              horizontal=True)

        # Live preview
        avg_m = (math_marks + science_marks + english_marks + programming_marks) / 4
        risk  = "🟢 Low Risk"    if cgpa>=7 and attendance>=75 else \
                "🟡 Medium Risk" if cgpa>=5.5 or attendance>=60 else "🔴 High Risk"
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#667eea,#764ba2);border-radius:15px;
                    padding:1.2rem;color:white;margin-top:1rem">
            <div style="font-size:0.72rem;opacity:0.8;letter-spacing:1px;margin-bottom:0.6rem">📊 LIVE PREVIEW</div>
            <div style="display:flex;justify-content:space-around;text-align:center;flex-wrap:wrap;gap:0.4rem">
                <div><div style="font-size:1.5rem;font-weight:800">{avg_m:.0f}</div><div style="font-size:0.7rem;opacity:0.8">Avg Marks</div></div>
                <div><div style="font-size:1.5rem;font-weight:800">{cgpa}</div><div style="font-size:0.7rem;opacity:0.8">CGPA</div></div>
                <div><div style="font-size:1.5rem;font-weight:800">{attendance}%</div><div style="font-size:0.7rem;opacity:0.8">Attendance</div></div>
                <div><div style="font-size:1rem;font-weight:700;margin-top:0.3rem">{risk}</div><div style="font-size:0.7rem;opacity:0.8">Risk</div></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    student_data = {
        'attendance': attendance, 'math_marks': math_marks,
        'science_marks': science_marks, 'english_marks': english_marks,
        'programming_marks': programming_marks,
        'communication_skills': comm, 'technical_skills': tech,
        'internship': 1 if "Yes" in internship else 0,
        'projects': int(projects), 'cgpa': cgpa,
    }

    st.markdown("---")
    if st.button("🤖 Run AI Prediction!", use_container_width=True):
        name = student_name.strip()
        if not name:
            st.error("⚠️ Please enter the student's name first!")
        else:
            pass_pred, place_prob = show_prediction_results(name, student_data)

            # ── If new student → offer to save ──
            if existing_match is None:
                st.markdown("---")
                st.warning("💾 This is a new student — would you like to save them to the database?")
                col_a, col_b = st.columns(2)
                with col_a:
                    if st.button("💾 Yes, Save to Database"):
                        df_fresh = load_df()
                        new_id   = int(df_fresh['student_id'].max()) + 1
                        new_row  = pd.DataFrame([{
                            'student_id': new_id, 'name': name,
                            **student_data,
                            'pass_fail': pass_pred,
                            'placement': 1 if place_prob >= 70 else 0
                        }])
                        save_df(pd.concat([df_fresh, new_row], ignore_index=True))
                        st.success(f"✅ **{name}** has been saved to the database! Check the Records page.")
                with col_b:
                    st.info("If you skip saving, only the prediction will be shown — the database will not be updated.")


# ══════════════════════════════════════════════════
# PAGE 2 — ADD NEW STUDENT
# ══════════════════════════════════════════════════
elif page == "➕ Add New Student":
    st.markdown('<div class="section-title">➕ Add New Student</div>', unsafe_allow_html=True)
    st.info("📌 Fill in all student details here — AI will predict and **permanently save to CSV**.")

    with st.form("add_student_form", clear_on_submit=True):
        st.markdown("#### 👤 Student Info")
        col0a, col0b = st.columns(2)
        with col0a:
            new_name = st.text_input("Student Full Name *", placeholder="e.g. Rahul Kumar Sharma")
        with col0b:
            new_roll = st.text_input("Roll Number (optional)", placeholder="e.g. CS2024001")

        st.markdown("---")
        st.markdown("#### 📚 Academic Details")
        col1, col2 = st.columns(2)
        with col1:
            n_att  = st.slider("📅 Attendance %",       0, 100, 75)
            n_math = st.slider("🔢 Mathematics",        0, 100, 70)
            n_sci  = st.slider("🔬 Science",            0, 100, 70)
            n_eng  = st.slider("📖 English",            0, 100, 70)
            n_prog = st.slider("💻 Programming / CS",   0, 100, 70)
            n_cgpa = st.slider("📈 CGPA (0.0–10.0)",    0.0, 10.0, 7.0, 0.1)
        with col2:
            n_comm = st.slider("🗣️ Communication (1–10)",    1, 10, 7)
            n_tech = st.slider("🔧 Technical Skills (1–10)", 1, 10, 7)
            n_proj = st.number_input("🚀 Number of Projects",     0, 30, 1)
            n_intn = st.radio("🏢 Internship Completed?", ["Yes ✅","No ❌"], horizontal=True)
            n_sem  = st.selectbox("📅 Current Semester", [1,2,3,4,5,6,7,8])
            n_branch = st.selectbox("🏫 Branch", ["CSE","IT","ECE","ME","CE","EEE","Other"])

        st.markdown("---")
        submitted = st.form_submit_button("🚀 Add Student & Predict", use_container_width=True)

    if submitted:
        if not new_name.strip():
            st.error("⚠️ Student name is required!")
        else:
            # Check duplicate
            df_fresh = load_df()
            if new_name.strip().lower() in df_fresh['name'].str.lower().values:
                st.warning(f"⚠️ **{new_name.strip()}** already exists in the database! Use the 'Predict / Search' page instead.")
            else:
                sd = {
                    'attendance': n_att, 'math_marks': n_math,
                    'science_marks': n_sci, 'english_marks': n_eng,
                    'programming_marks': n_prog,
                    'communication_skills': n_comm, 'technical_skills': n_tech,
                    'internship': 1 if "Yes" in n_intn else 0,
                    'projects': int(n_proj), 'cgpa': n_cgpa,
                }
                p_pred, p_prob = predict(sd)

                # SAVE TO CSV PROPERLY
                new_id  = int(df_fresh['student_id'].max()) + 1
                new_row = pd.DataFrame([{
                    'student_id': new_id,
                    'name':       new_name.strip(),
                    **sd,
                    'pass_fail':  p_pred,
                    'placement':  1 if p_prob >= 70 else 0,
                }])
                updated = pd.concat([df_fresh, new_row], ignore_index=True)
                save_df(updated)

                # Success message
                st.balloons()
                st.success(f"""
                ✅ **{new_name.strip()}** has been successfully saved to the database!
                📊 Student ID: **{new_id}** | Branch: **{n_branch}** | Semester: **{n_sem}**
                """)

                # Show results
                st.markdown("---")
                show_prediction_results(new_name.strip(), sd)

                st.markdown("---")
                st.info(f"👉 **{new_name.strip()}** is now visible in the **Student Records** page. Go check it out!")


# ══════════════════════════════════════════════════
# PAGE 3 — DASHBOARD
# ══════════════════════════════════════════════════
elif page == "🏠 Dashboard":
    st.markdown('<div class="section-title">🏠 Class Dashboard</div>', unsafe_allow_html=True)

    df = load_df()
    total    = len(df)
    passed   = int(df['pass_fail'].sum())
    placed   = int(df['placement'].sum())
    at_risk  = df[(df['attendance']<75) | (df['cgpa']<6.0)]
    avg_cgpa = df['cgpa'].mean()

    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: st.metric("👥 Total Students", total)
    with c2: st.metric("✅ Pass",           passed,      f"{passed/total*100:.0f}%")
    with c3: st.metric("🏢 Placed",         placed,      f"{placed/total*100:.0f}%")
    with c4: st.metric("📈 Avg CGPA",       f"{avg_cgpa:.2f}")
    with c5: st.metric("⚠️ At Risk",        len(at_risk), delta_color="inverse")

    col1, col2, col3 = st.columns(3)
    with col1:
        fig, ax = plt.subplots(figsize=(4,4))
        ax.pie([passed, total-passed],
               labels=[f'Pass ({passed})', f'Fail ({total-passed})'],
               colors=['#11998e','#eb3349'], autopct='%1.1f%%', startangle=90,
               wedgeprops={'edgecolor':'white','linewidth':2})
        ax.set_title('Pass / Fail', fontweight='bold')
        fig.patch.set_alpha(0); st.pyplot(fig, use_container_width=True)

    with col2:
        fig, ax = plt.subplots(figsize=(4,4))
        ax.pie([placed, total-placed],
               labels=[f'Placed ({placed})', f'Not ({total-placed})'],
               colors=['#667eea','#764ba2'], autopct='%1.1f%%', startangle=90,
               wedgeprops={'edgecolor':'white','linewidth':2})
        ax.set_title('Placement', fontweight='bold')
        fig.patch.set_alpha(0); st.pyplot(fig, use_container_width=True)

    with col3:
        fig, ax = plt.subplots(figsize=(4,4))
        ax.hist(df['cgpa'], bins=8, color='#667eea', edgecolor='white', alpha=0.9)
        ax.axvline(avg_cgpa, color='#eb3349', linestyle='--', lw=2, label=f'Mean {avg_cgpa:.2f}')
        ax.set_title('CGPA Distribution', fontweight='bold'); ax.legend()
        fig.patch.set_alpha(0); st.pyplot(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">🏆 Top 5 Students (CGPA)</div>', unsafe_allow_html=True)
        top5 = df.nlargest(5,'cgpa')[['name','cgpa','attendance','placement']].copy()
        top5['placement'] = top5['placement'].map({1:'✅ Placed', 0:'⏳ Pending'})
        st.dataframe(top5.rename(columns={'name':'Name','cgpa':'CGPA',
                     'attendance':'Attend%','placement':'Status'}),
                     hide_index=True, use_container_width=True)
    with col2:
        st.markdown('<div class="section-title">⚠️ At-Risk Students</div>', unsafe_allow_html=True)
        if not at_risk.empty:
            ar = at_risk[['name','attendance','cgpa','pass_fail']].copy()
            ar['pass_fail'] = ar['pass_fail'].map({1:'✅ Pass',0:'❌ Fail'})
            ar.columns = ['Name','Attendance%','CGPA','Result']
            st.dataframe(ar, hide_index=True, use_container_width=True)
        else:
            st.success("🎉 No at-risk students found!")


# ══════════════════════════════════════════════════
# PAGE 4 — CLASS ANALYTICS
# ══════════════════════════════════════════════════
elif page == "📊 Class Analytics":
    st.markdown('<div class="section-title">📊 Class Analytics</div>', unsafe_allow_html=True)
    df = load_df()

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6,4))
        sm = df[['math_marks','science_marks','english_marks','programming_marks']].mean()
        bars = ax.bar(['Math','Science','English','Prog.'], sm.values,
                      color=['#667eea','#764ba2','#11998e','#f0a500'], edgecolor='none', width=0.6)
        ax.set_ylim(0,110); ax.set_title('Subject-wise Average', fontweight='bold')
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+1,
                    f'{b.get_height():.1f}', ha='center', fontsize=10, fontweight='bold')
        fig.patch.set_alpha(0); st.pyplot(fig, use_container_width=True)

    with col2:
        fig, ax = plt.subplots(figsize=(6,4))
        ax.scatter(df['cgpa'], df['attendance'],
                   c=df['placement'].map({1:'#11998e',0:'#eb3349'}),
                   alpha=0.75, s=90, edgecolors='white', linewidth=0.8)
        ax.set_xlabel('CGPA'); ax.set_ylabel('Attendance %')
        ax.set_title('CGPA vs Attendance', fontweight='bold')
        ax.legend(handles=[mpatches.Patch(color='#11998e',label='Placed'),
                            mpatches.Patch(color='#eb3349',label='Not Placed')])
        fig.patch.set_alpha(0); st.pyplot(fig, use_container_width=True)

    fig, ax = plt.subplots(figsize=(10,4))
    corr_cols = ['attendance','cgpa','math_marks','programming_marks',
                 'technical_skills','communication_skills','placement']
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm',
                ax=ax, linewidths=0.5)
    ax.set_title('Feature Correlation Heatmap', fontweight='bold')
    fig.patch.set_alpha(0); st.pyplot(fig, use_container_width=True)


# ══════════════════════════════════════════════════
# PAGE 5 — STUDENT RECORDS
# ══════════════════════════════════════════════════
elif page == "📋 Student Records":
    st.markdown('<div class="section-title">📋 Student Records</div>', unsafe_allow_html=True)
    df = load_df()

    c1,c2,c3,c4 = st.columns(4)
    with c1: f_res   = st.selectbox("Result",    ["All","Pass","Fail"])
    with c2: f_place = st.selectbox("Placement", ["All","Placed","Not Placed"])
    with c3: f_cgpa  = st.slider("Min CGPA",     0.0, 10.0, 0.0, 0.5)
    with c4: search  = st.text_input("🔎 Name Search", placeholder="Search name...")

    filt = df.copy()
    if f_res   == "Pass":       filt = filt[filt['pass_fail'] == 1]
    if f_res   == "Fail":       filt = filt[filt['pass_fail'] == 0]
    if f_place == "Placed":     filt = filt[filt['placement'] == 1]
    if f_place == "Not Placed": filt = filt[filt['placement'] == 0]
    filt = filt[filt['cgpa'] >= f_cgpa]
    if search:
        filt = filt[filt['name'].str.contains(search, case=False, na=False)]

    st.write(f"**{len(filt)} students** found")
    disp = filt[['student_id','name','attendance','cgpa','programming_marks',
                 'communication_skills','technical_skills','internship','projects','pass_fail','placement']].copy()
    disp.columns = ['ID','Name','Attend%','CGPA','Prog.','Comm.','Tech.','Internship','Projects','Result','Placed']
    disp['Result']     = disp['Result'].map({1:'✅ Pass', 0:'❌ Fail'})
    disp['Placed']     = disp['Placed'].map({1:'✅ Yes',  0:'❌ No'})
    disp['Internship'] = disp['Internship'].map({1:'Yes', 0:'No'})
    st.dataframe(disp, use_container_width=True, hide_index=True)
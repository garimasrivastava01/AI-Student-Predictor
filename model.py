"""
AI-Based Student Performance & Placement Prediction System
Model Training Script
"""

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import pickle
import os

# ─────────────────────────────────────────
# 1. Load Data
# ─────────────────────────────────────────
def load_data(filepath="student_data.csv"):
    df = pd.read_csv(filepath)
    return df

# ─────────────────────────────────────────
# 2. Feature Engineering
# ─────────────────────────────────────────
def prepare_features(df):
    feature_cols = [
        'attendance', 'math_marks', 'science_marks',
        'english_marks', 'programming_marks',
        'communication_skills', 'technical_skills',
        'internship', 'projects', 'cgpa'
    ]
    X = df[feature_cols]
    y_pass = df['pass_fail']
    y_place = df['placement']
    return X, y_pass, y_place, feature_cols

# ─────────────────────────────────────────
# 3. Train Models
# ─────────────────────────────────────────
def train_models(X, y_pass, y_place):
    # Split
    X_train, X_test, yp_train, yp_test = train_test_split(X, y_pass, test_size=0.2, random_state=42)
    _, _, yl_train, yl_test = train_test_split(X, y_place, test_size=0.2, random_state=42)

    # Pass/Fail Model – Decision Tree
    dt_pass = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt_pass.fit(X_train, yp_train)
    pass_acc = accuracy_score(yp_test, dt_pass.predict(X_test))

    # Placement Model – Random Forest
    rf_place = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf_place.fit(X_train, yl_train)
    place_acc = accuracy_score(yl_test, rf_place.predict(X_test))

    print(f"✅ Pass/Fail Model Accuracy  : {pass_acc*100:.1f}%")
    print(f"✅ Placement Model Accuracy  : {place_acc*100:.1f}%")

    return dt_pass, rf_place

# ─────────────────────────────────────────
# 4. Save Models
# ─────────────────────────────────────────
def save_models(dt_pass, rf_place):
    with open("pass_fail_model.pkl", "wb") as f:
        pickle.dump(dt_pass, f)
    with open("placement_model.pkl", "wb") as f:
        pickle.dump(rf_place, f)
    print("✅ Models saved successfully!")

# ─────────────────────────────────────────
# 5. Prediction Function
# ─────────────────────────────────────────
def predict_student(student_data: dict):
    """
    student_data: dict with keys matching feature_cols
    Returns: pass_pred, place_prob, suggestions
    """
    feature_cols = [
        'attendance', 'math_marks', 'science_marks',
        'english_marks', 'programming_marks',
        'communication_skills', 'technical_skills',
        'internship', 'projects', 'cgpa'
    ]

    with open("pass_fail_model.pkl", "rb") as f:
        dt_pass = pickle.load(f)
    with open("placement_model.pkl", "rb") as f:
        rf_place = pickle.load(f)

    X = pd.DataFrame([student_data])[feature_cols]

    pass_pred = dt_pass.predict(X)[0]
    place_prob = rf_place.predict_proba(X)[0][1] * 100

    suggestions = generate_suggestions(student_data, pass_pred, place_prob)

    return {
        "pass_fail": "PASS ✅" if pass_pred == 1 else "FAIL ❌",
        "placement_probability": round(place_prob, 1),
        "suggestions": suggestions
    }

# ─────────────────────────────────────────
# 6. Improvement Suggestions
# ─────────────────────────────────────────
def generate_suggestions(data, pass_pred, place_prob):
    suggestions = []

    if data['attendance'] < 75:
        suggestions.append("📅 Attendance is below 75%. Attend regular classes — this is your top priority.")
    if data['cgpa'] < 6.0:
        suggestions.append("📚 CGPA is below 6.0. Focus on academics and revise regularly.")
    if data['programming_marks'] < 60:
        suggestions.append("💻 Improve programming marks. Practise coding daily.")
    if data['communication_skills'] < 6:
        suggestions.append("🗣️ Communication skills are weak. Join group discussions.")
    if data['technical_skills'] < 6:
        suggestions.append("🔧 Improve technical skills. Take online courses (Coursera, Udemy).")
    if data['internship'] == 0:
        suggestions.append("🏢 Complete an internship. Industry experience is essential for placement.")
    if data['projects'] < 2:
        suggestions.append("🚀 Build at least 2–3 projects. Strengthen your GitHub profile.")
    if data['math_marks'] < 60:
        suggestions.append("🔢 Improve math marks. A strong base is needed for aptitude tests.")

    if not suggestions:
        suggestions.append("🌟 Excellent! You are well-prepared for placement. Keep it up!")

    return suggestions

# ─────────────────────────────────────────
# Main
# ─────────────────────────────────────────
if __name__ == "__main__":
    df = load_data("student_data.csv")
    X, y_pass, y_place, feature_cols = prepare_features(df)
    dt_pass, rf_place = train_models(X, y_pass, y_place)
    save_models(dt_pass, rf_place)
    print("\n🎓 System ready! Run: streamlit run app.py")
# 🎓 AI Student Performance & Placement Prediction System

## 📌 Project Overview
This system uses AI/ML to predict student performance and assess placement readiness.

## 🗂️ File Structure
```
project/
│
├── app.py              ← Main Streamlit Web Application
├── model.py            ← ML Model (Decision Tree + Random Forest)
├── student_data.csv    ← Student Database (40 sample students)
├── requirements.txt    ← Required Python Libraries
└── README.md           ← This file
```

## ⚙️ Setup & Installation

### Step 1: Install Python
Download Python 3.8+ from: https://python.org

### Step 2: Install Libraries
```bash
pip install -r requirements.txt
```

### Step 3: Run the App
```bash
streamlit run app.py
```

The browser will open automatically at: http://localhost:8501

---

## 🧠 Machine Learning Models

| Model | Algorithm | Purpose |
|-------|-----------|---------|
| Pass/Fail Predictor | Decision Tree | Predicts whether a student will pass or fail |
| Placement Predictor | Random Forest | Estimates the probability of placement |

## 📊 Features Used (Input Variables)

| Feature | Description |
|---------|-------------|
| attendance | Class attendance % |
| math_marks | Math exam score (0–100) |
| science_marks | Science exam score |
| english_marks | English exam score |
| programming_marks | Programming exam score |
| communication_skills | Rating (1–10) |
| technical_skills | Rating (1–10) |
| internship | 1 = Yes, 0 = No |
| projects | Number of projects |
| cgpa | Cumulative GPA (0–10) |

## 🖥️ App Pages

1. **🏠 Dashboard** — Overall class statistics, at-risk students
2. **🔍 Predict Student** — Individual student prediction
3. **📊 Class Analytics** — Charts & graphs
4. **📋 Student Records** — Filter & export student data
5. **➕ Add New Student** — Add a student and get an instant prediction

## 💡 Improvement Suggestions Logic

The system automatically suggests improvements when:
- Attendance < 75%
- CGPA < 6.0
- Programming marks < 60
- Communication skills < 6/10
- Technical skills < 6/10
- No internship completed
- Fewer than 2 projects

## 🔧 Customization

- Add your actual student data to **student_data.csv**
- Modify threshold values in **model.py**
- To add more features, update the `feature_cols` list

---
Made with ❤️ using Python, Scikit-learn & Streamlit
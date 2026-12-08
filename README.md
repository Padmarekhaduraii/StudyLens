# ◉ StudyLens — Student Performance Analytics

**StudyLens** is an interactive student performance analytics and outcome prediction application built with **Streamlit**, **Plotly**, and **scikit-learn**. It enables educators, advisors, and students to explore how daily study routines, attendance, coursework, and sleep impact academic outcomes in real time.

## ✨ Features

* **Real-Time Outcome Predictions:** Adjust 6 core student metrics to instantly forecast **Final Exam Score**, **Overall Percentage**, and **Expected GPA**.
* **Quick Student Benchmarks:** One-click presets for **Typical**, **Honors**, and **At-Risk** student profiles.
* **Metric Balance Cluster:** Visual comparison of class attendance, daily study effort, and prior baseline score.
* **Readiness Index Matrix:** A 28-node visual preparedness grid with live cohort standing percentiles.
* **Sleep & Score Analysis:** High-contrast comparison chart evaluating nightly sleep brackets against projected exam performance.
* **Advisor Recommendations:** Contextual, plain-language academic guidance tailored to the active student profile.

## 📂 Repository Structure

```text
StudyLens/
├── app.py                             # Main Streamlit dashboard application
├── requirements.txt                   # Python dependencies
├── 02_student_performance.csv         # Student cohort dataset (1,000 records)
├── student_randomforest_model.pkl     # Trained multi-output Random Forest model
└── RF.ipynb                           # Model training and exploratory notebook

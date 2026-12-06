<div align="center">

# ❤️ HeartAI — Heart Disease Prediction System

**A dual-model Machine Learning web application that predicts heart disease risk, compares Random Forest and XGBoost probabilities, and provides personalized health insights.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189AB4?style=for-the-badge)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-1572B6?style=for-the-badge&logo=css3&logoColor=white)

</div>

---

## ✨ Key Features

- **🩺 Structured Health Assessment (`/predict`):** Multi-section form covering **Personal Info** (Gender, Age Category), **Health Status** (General Health, Last Checkup), **Cancer History** (Skin & Other Cancer), and **Lifestyle Factors** (BMI, Exercise, Smoking, Diabetes, Diet).
- **⚖️ Dual-Model Prediction Comparison:** Side-by-side predictions (`At Risk` / `Not At Risk`) and probability breakdown bars from **Random Forest** and **XGBoost**.
- **📊 Visual Risk Analysis:** Interactive charts comparing model confidence alongside key contributing health factors.
- **💡 Personalized Health Tips:** Actionable recommendations grouped into *Keep It Up*, *Prevention*, *Community*, and *Monitoring*.

---

## 📁 Project Structure

```text
Heart-Disease-Predication/
├── static/
│   └── style.css                  # Frontend stylesheet
├── templates/
│   └── index.html                 # Web UI & health assessment template
├── app.py                         # Flask server & prediction routes
├── train_xgboost.py               # XGBoost model training script
├── Improvement of model.ipynb     # Model experimentation & tuning notebook
├── trained_model.pkl              # Serialized Random Forest model
├── xgboost_model.pkl              # Serialized XGBoost model
├── preprocessor.pkl               # Feature preprocessing pipeline
├── feature_columns.pkl            # Saved input feature schema
├── processed_data.csv             # Preprocessed dataset
├── run_app.sh                     # App startup shell script
├── UPGRADE_SUMMARY.md             # Notes on model & app improvements
└── README.md                      # Project documentation
```

---

## 🛠️ Tech Stack & Skills

| Category | Technologies Used |
|---|---|
| **Programming & Markup** | Python, HTML5, CSS3, Shell Script |
| **Web Framework** | Flask |
| **Machine Learning** | Scikit-Learn (Random Forest), XGBoost |
| **Data & Experimentation** | Pandas, NumPy, Jupyter Notebook |
| **Model Serialization** | Pickle (`.pkl` pipelines & schemas) |

---

## 📈 Model Performance

| Model | Artifact | Key Metrics / Role |
|---|---|---|
| **Random Forest Classifier** | `trained_model.pkl` | **95% Accuracy** \| **0.9898 ROC-AUC** |
| **XGBoost Classifier** | `xgboost_model.pkl` | Comparative ensemble probability scoring |

---

## 🚀 Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/aniketwaghmare122/Heart-Disease-Predication.git](https://github.com/aniketwaghmare122/Heart-Disease-Predication.git)
   cd Heart-Disease-Predication
   ```

2. **Install dependencies:**
   ```bash
   pip install flask scikit-learn xgboost pandas numpy
   ```

3. **Launch the Flask server:**
   ```bash
   python app.py
   ```
   *(Or on Linux/Git Bash, run `bash run_app.sh`)*

4. **Open in browser:**  
   Visit `http://127.0.0.1:5000` (or `http://127.0.0.1:5000/predict`).

---

## ⚠️ Disclaimer

This project is built for educational and portfolio demonstration purposes only and is not a substitute for professional medical advice, diagnosis, or treatment.

---

## 👨‍💻 Author

**Aniket Waghmare** — B.Tech in Computer Science & Engineering  
[![GitHub](https://img.shields.io/badge/GitHub-@aniketwaghmare122-181717?style=flat-square&logo=github)](https://github.com/aniketwaghmare122)

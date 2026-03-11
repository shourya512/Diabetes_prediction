# Diabetes Prediction System

A machine learning project that predicts whether a person is diabetic or not based on medical input data, using the PIMA Indians Diabetes Dataset.

---

## About the Project

This was built as a learning project to understand how SVM (Support Vector Machine) classification works on real medical data. The model takes 8 health parameters as input and outputs a binary prediction — diabetic or not.

The dataset used is the well-known PIMA Indians Diabetes Dataset which contains records of 768 female patients of at least 21 years of age.

---

## How it Works

The pipeline is straightforward:

1. Load and explore the dataset
2. Standardize the features using `StandardScaler`
3. Split data into training (80%) and test (20%) sets
4. Train a linear SVM classifier
5. Evaluate accuracy on both sets
6. Take new input → standardize → predict

---

## Input Features

| Feature | Description |
|---|---|
| Pregnancies | Number of times pregnant |
| Glucose | Plasma glucose concentration (mg/dL) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin fold thickness (mm) |
| Insulin | 2-Hour serum insulin (μU/mL) |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree function score |
| Age | Age in years |

---

## Model Performance

| Dataset | Accuracy |
|---|---|
| Training | ~78.7% |
| Test | ~77.3% |

---

## Project Structure

```
├── app.py               # Streamlit web app
├── Diabetes.py          # Core ML script (converted from notebook)
├── Diabetes.ipynb       # Original Jupyter notebook
├── diabetes.csv         # Dataset
├── requirements.txt     # Dependencies
└── README.md
```

---

## Getting Started

**Clone the repo**
```bash
git clone https://github.com/your-username/diabetes-prediction.git
cd diabetes-prediction
```

**Install dependencies**
```bash
pip install -r requirements.txt
```

**Run the core script**
```bash
python Diabetes.py
```

**Launch the Streamlit app**
```bash
streamlit run app.py
```

---

## Live Demo

Deployed on Streamlit Cloud — [Click here to try it](https://your-app-link.streamlit.app)

---

## Dependencies

- Python 3.8+
- scikit-learn
- numpy
- pandas
- streamlit

---

## Dataset

The dataset is originally from the National Institute of Diabetes and Digestive and Kidney Diseases. All patients in this dataset are females of Pima Indian heritage, at least 21 years old.

Source: [Kaggle — PIMA Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)

---

## Limitations

- The model is trained only on female patients of a specific demographic, so predictions may not generalize well across all populations.
- Some zero values in columns like Glucose and Insulin likely represent missing data rather than actual zero readings.
- An accuracy of ~77% means roughly 1 in 4 predictions could be wrong — this tool should never replace a proper medical diagnosis.

---

## Author

Made by **Shourya** — feel free to fork, use, or suggest improvements.

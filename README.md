<div align="center">

<img src="assets/hero.svg" alt="Animated glucose scanner and ECG line" width="100%"/>

# 🩺 Diabetes Prediction System

[![Typing SVG](https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=2DE2A6&center=true&vCenter=true&width=620&lines=8+clinical+measurements+in...;Linear+SVM+inside...;Diabetic+or+Not%3F+Prediction+out!)](https://git.io/typing-svg)

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-numeric-013243?logo=numpy&logoColor=white)
![Colab](https://img.shields.io/badge/Google_Colab-notebook-F9AB00?logo=googlecolab&logoColor=white)
![Test accuracy](https://img.shields.io/badge/Test_accuracy-77.3%25-2DE2A6)

**A binary classifier that predicts whether a patient is 🩸 diabetic or ✅ non-diabetic from 8 medical measurements.**

</div>

---

## 📖 Overview

Diabetes shows up in a patient's numbers long before it is obvious: glucose, BMI, age, family history and more. A model can learn which combinations of those numbers point toward diabetes.

This project trains a **Support Vector Machine (linear kernel)** with scikit-learn on standardized data, then wraps it in a small predictive system: enter one patient's 8 values and it says whether the person is diabetic.

> ⚠️ Educational project only. It is **not** a medical tool and must not be used for real diagnosis.

## 🗂️ Dataset

**Pima Indians Diabetes Database** (National Institute of Diabetes and Digestive and Kidney Diseases).

| Property | Value |
|---|---|
| Samples | 768 (500 non-diabetic, 268 diabetic) |
| Features | 8 numeric medical measurements |
| Target | `Outcome`: `0` = Non-Diabetic, `1` = Diabetic |
| Population | Women aged 21+ of Pima Indian heritage, near Phoenix, Arizona |
| Missing cells / duplicates | None (but see the zero-value caveat below) |

| Feature | Meaning |
|---|---|
| `Pregnancies` | Number of times pregnant |
| `Glucose` | Plasma glucose concentration (2-hour oral glucose tolerance test) |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skin fold thickness (mm) |
| `Insulin` | 2-hour serum insulin (mu U/ml) |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Score of diabetes history in the family |
| `Age` | Age in years |

**Source:** [Pima Indians Diabetes Database on Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database). Original owners: National Institute of Diabetes and Digestive and Kidney Diseases. Donor: Vincent Sigillito, Johns Hopkins University Applied Physics Laboratory. A mirror is available on [OpenML](https://www.openml.org/d/37).

Original study: Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., & Johannes, R.S. (1988). "Using the ADAP learning algorithm to forecast the onset of diabetes mellitus", *Proceedings of the Symposium on Computer Applications and Medical Care*, 261-265.

### 🔍 What the data shows

<p align="center">
  <img src="assets/dataset_insights.svg" alt="Animated bar charts: diabetes rate by glucose and BMI, and feature correlation with outcome" width="100%"/>
</p>

- **Glucose is the strongest signal.** Correlation with `Outcome` is 0.467, and the diabetic rate climbs from 8.6% (glucose under 100) to 68.8% (over 140).
- **BMI matters.** 46.2% of patients with BMI 30+ are diabetic, versus 6.5% with a normal BMI.
- **Age is not a straight line.** The rate rises from 21.6% (ages 21-30) to about 57% (ages 40-60), then falls to 25.9% for 60+, but that group has only 27 patients.
- **Weakest features:** `BloodPressure` (0.065) and `SkinThickness` (0.075).

### ⚠️ Zero-value caveat

Several columns use `0` where a measurement is missing, which is physiologically impossible:

| Column | Zeros | Share of rows |
|---|:---:|:---:|
| `Insulin` | 374 | 48.7% |
| `SkinThickness` | 227 | 29.6% |
| `BloodPressure` | 35 | 4.6% |
| `BMI` | 11 | 1.4% |
| `Glucose` | 5 | 0.7% |

The notebook trains on these values as they are.

## 🔄 Pipeline

```mermaid
flowchart LR
    A[📄 diabetes.csv<br/>768 x 9] --> B[🧹 Split features X<br/>and labels Y]
    B --> C[📏 StandardScaler<br/>mean 0, std 1]
    C --> D[✂️ Train/Test split<br/>80% / 20%, stratified]
    D --> E[🧠 SVM linear kernel<br/>.fit]
    E --> F[📊 Accuracy check]
    F --> G[🔮 Predict new<br/>patient]
    G --> H{{✅ Not Diabetic or 🩸 Diabetic}}
```

1. **Load** the CSV with `pandas`.
2. **Explore** with `head()`, `shape`, `describe()`, `value_counts()` and per-class means via `groupby`.
3. **Separate** features `X` (8 columns) from the label `Y` (`Outcome`).
4. **Standardize** every feature with `StandardScaler`, because an SVM is sensitive to scale (Insulin reaches 846, the pedigree function stays under 2.5).
5. **Split** into 80% train and 20% test, stratified so both classes keep their proportions (`random_state=2`).
6. **Train** `svm.SVC(kernel='linear')`.
7. **Evaluate** with `accuracy_score` on both sets.
8. **Predict** on a single new patient.

## 📈 Results

| Set | Samples | Accuracy |
|---|:---:|:---:|
| Training | 614 | **78.7%** |
| Test | 154 | **77.3%** |

The two scores are close, so the model is not badly overfitting.

> ⚠️ Accuracy alone can mislead here, because 65% of patients are non-diabetic. A model that always answered "not diabetic" would already score about 65%. Check precision and recall too (see ideas below).

## 🔮 Try the predictive system

```python
# (Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age)
input_data = (1, 85, 66, 29, 0, 26.6, 0.351, 31)

arr = np.asarray(input_data).reshape(1, -1)
std_data = scaler.transform(arr)          # same scaling as training
prediction = classifier.predict(std_data)

print('The person is not Diabetic' if prediction[0] == 0 else 'The Person is Diabetic')
```

Example output from the notebook:

```
The person is not Diabetic
```

## 🚀 Getting started

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install numpy pandas scikit-learn jupyter
jupyter notebook Diabetes_Prediction.ipynb
```

1. Download `diabetes.csv` from [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) and place it in the project folder.
2. The notebook reads from `/content/diabetes.csv`, which is the Google Colab path. If you run locally, change it:
   ```python
   diabetes_dataset = pd.read_csv('diabetes.csv')
   ```

Or open it in Colab and upload the CSV to the session files.

## 📁 Project structure

```
.
├── Diabetes_Prediction.ipynb   # full workflow
├── diabetes.csv                # dataset (download from Kaggle, see above)
├── assets/
│   ├── hero.svg                # animated banner
│   └── dataset_insights.svg    # animated charts
└── README.md
```

## 🛠️ Ideas for improvement

- Treat the zeros in `Insulin`, `SkinThickness`, `BloodPressure`, `BMI` and `Glucose` as missing and impute them (median, for example).
- Fit `StandardScaler` on the training set only, or use a `Pipeline`, so no test-set information leaks into scaling.
- Use **cross-validation** instead of a single 80/20 split for a more reliable score.
- Compare with an RBF-kernel SVM, Logistic Regression, k-NN and Random Forest, and tune with `GridSearchCV`.
- Add a confusion matrix, precision, recall and F1. In screening, missing a diabetic patient costs more than a false alarm.
- Remember the data covers only Pima women aged 21+, so results may not carry over to other groups.
- Save the trained model with `joblib` and serve it through a small Streamlit app.

## 🙏 Acknowledgements

Dataset from the National Institute of Diabetes and Digestive and Kidney Diseases, donated by Vincent Sigillito and shared on Kaggle by UCI Machine Learning.

<div align="center">

⭐ If you found this useful, consider starring the repo.

</div>

# AquaCheck — Water Potability Prediction

AquaCheck is an end-to-end Machine Learning portfolio project that predicts whether a water sample is potable (`1`) or not potable (`0`) based on 9 physicochemical water-quality parameters.

## Objectives
- Build a leak-free Scikit-learn preprocessing and classification pipeline.
- Train and compare multiple classification algorithms (**Logistic Regression**, **Decision Tree**, **Random Forest**).
- Evaluate models using Accuracy, Precision, Recall, F1-score, and Confusion Matrices.
- Serve predictions and interactive visualizations in a clean **Streamlit** web application.

## Technologies Used
- **Python 3**
- **Pandas** for data loading and manipulation
- **Scikit-learn** (`Pipeline`, `SimpleImputer`, `StandardScaler`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`)
- **Joblib** for model serialization
- **Matplotlib & Seaborn** for data and evaluation visualizations
- **Streamlit** for the interactive web dashboard

## Dataset
- **Source:** Water Potability Dataset (`data/water_potability.csv`)
- **Samples:** 3,276 water samples
- **Features (9):** `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`
- **Target:** `Potability` (`0` = Not Potable, `1` = Potable)

## Project Structure
```text
AquaCheck/
├── data/
│   └── water_potability.csv
├── notebooks/
│   └── EDA.ipynb
├── model/
│   ├── train.py
│   ├── water_model.joblib
│   ├── metrics.json
│   └── app.py
├── Frontend/
│   ├── app.py
│   ├── code.py
│   └── html_app/
├── requirements.txt
├── README.md
└── .gitignore
```

## ML Workflow & Model Comparison
1. **Preprocessing:** Missing values are handled using median imputation (`SimpleImputer(strategy="median")`) inside each `Pipeline` to prevent data leakage. An 80/20 stratified train-test split (`random_state=42`) is used.
2. **Model Comparison (Test Set):**

| Algorithm | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 60.98% | 0.00% | 0.00% | 0.00% |
| **Decision Tree** | **59.60%** | **48.13%** | **45.31%** | **46.68%** |
| Random Forest | 66.77% | 64.84% | 32.42% | 43.23% |

3. **Model Selection:** **Decision Tree** is selected because it achieves the highest **F1-score (46.68%)**, balancing precision and recall on the imbalanced dataset rather than relying on accuracy alone.

## Setup & Usage

1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

2. **Train and save the best model:**
   ```powershell
   python model/train.py
   ```

3. **Launch the Streamlit application:**
   ```powershell
   python -m streamlit run Frontend/app.py
   ```

## Important Limitations
This is an **educational ML prediction project**, not a certified water-safety testing system. Never present or rely on model predictions as guaranteed drinking-water safety. Actual water safety requires certified laboratory testing and regulatory compliance.

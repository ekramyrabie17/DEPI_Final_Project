# 📊 Telecom Customer Churn Prediction

## 📌 Project Overview

This project focuses on analyzing and predicting customer churn in the telecommunications industry using data analysis and machine learning techniques.

Customer churn occurs when customers stop using a company's services. Understanding the factors that influence customer decisions helps telecom companies identify customers who may leave and improve their retention strategies.

The project explores customer behavior, performs data preprocessing and exploratory data analysis, and applies machine learning techniques to predict customer churn.

## 🎯 Project Objectives

- Understand customer behavior and identify churn patterns.
- Clean and preprocess the dataset to prepare it for analysis.
- Perform Exploratory Data Analysis (EDA) to discover important insights.
- Build machine learning models to predict customer churn.
- Evaluate model performance using appropriate evaluation metrics.
- Support better customer retention decisions through data-driven insights.

## 🛠️ Technologies & Tools

- **Python** – Main programming language.
- **Pandas** – Data manipulation and analysis.
- **NumPy** – Numerical operations.
- **Matplotlib & Seaborn** – Data visualization.
- **Scikit-learn** – Machine learning and model evaluation.
- **MLflow** – Experiment tracking and machine learning model management.
- **Streamlit** – Building interactive web applications for machine learning models.
- **Jupyter Notebook** – Development and experimentation.
- **Git & GitHub** – Version control and project collaboration.

## 🔄 Project Workflow

1. **Data Preprocessing**
   - Data inspection and understanding.
   - Data cleaning and handling inconsistencies.
   - Preparing the dataset for analysis and modeling.

2. **Exploratory Data Analysis (EDA)**
   - Exploring customer characteristics.
   - Analyzing churn distribution.
   - Identifying patterns and relationships between features.

3. **Machine Learning**
   - Preparing data for model training.
   - Training machine learning models.
   - Evaluating model performance.

4. **Reporting & Presentation**
   - Summarizing the project methodology and findings.
   - Presenting the project results and recommendations.

## 🚀 Streamlit Application – Churn Intelligence

The project includes an interactive Streamlit application called **Churn Intelligence**, which allows users to explore customer churn insights, compare machine learning models, identify high-risk customers, and predict churn for individual customers.

### 📊 Application Pages

- **Overview:** Displays KPIs, churn analysis by segment, contract and tenure, and cohort trends.
- **Model Comparison:** Compares the performance of Logistic Regression (LR), K-Nearest Neighbors (KNN), Decision Tree, and Support Vector Machine (SVM).
- **High-Risk Customers:** Identifies high-risk customers using an adjustable threshold slider and provides CSV download functionality.
- **Predict a Customer:** Allows users to enter individual customer information and view a churn prediction with a gauge.

### ▶️ How to Run the Application

**1. Navigate to the application directory:**

```bash
cd Model/churn_app
```

**2. Install the required dependencies:**

```bash
pip install -r requirements.txt
```

**3. Run the Streamlit application:**

```bash
streamlit run app.py
```

### 📁 Application Structure

```text
Model/
│
├── Models.ipynb
│
└── churn_app/
    ├── app.py
    ├── requirements.txt
    │
    ├── data/
    │   ├── telecom_churn_clean.csv
    │   ├── predictions_all_models.csv
    │   └── results_all_models.csv
    │
    └── models/
        ├── logistic_regression.pkl
        ├── knn.pkl
        ├── decision_tree.pkl
        └── svm.pkl
```

**Note:** The `.pkl` model files must be loaded using the same scikit-learn version used during training, as specified in `requirements.txt`.

## 📂 Main Project Structure

```text
DEPI_Final_Project/
│
├── Data Preprocessing/
│   ├── Code_Clean.ipynb
│   └── EDA.ipynb
│
├── Data/
│   └── telecom_churn_clean.csv
│
├── Model/
│   ├── Models.ipynb
│   └── churn_app/
│       ├── app.py
│       ├── requirements.txt
│       ├── data/
│       └── models/
│
├── Report/
│   └── Churn_Project_Report.pdf
│
└── presentation/
    └── Customer_Churn_Intelligence.pptx
```

## 📁 Repository Contents

| Folder | Description |
|---|---|
| Data Preprocessing | Data cleaning and exploratory data analysis notebooks. |
| Data | Cleaned telecom customer dataset. |
| Model | Machine learning model development, evaluation, and Streamlit application. |
| Report | Detailed project report. |
| Presentation | Final project presentation. |

## 👥 Team Members

1. **Ekramy Rabie**
2. Mohamed Khaled
3. Joya Sabry
4. Mariam Atef
5. Mostafa Hamdy

## 🎓 Project Information

**Program:** Digital Egypt Pioneers Initiative (DEPI)

**Project:** Final Project

**Domain:** Data Analysis & Machine Learning

---

*Turning customer data into insights to better understand and predict customer churn.*

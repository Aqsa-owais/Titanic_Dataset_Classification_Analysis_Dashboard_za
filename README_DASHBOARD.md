# Titanic Dataset Classification Dashboard

A professional Streamlit dashboard displaying all the classification analysis from your Colab notebook.

## Features

- **Data Overview**: Dataset exploration with statistics and information
- **Data Cleaning**: Visualization of missing values and cleaning steps
- **EDA**: Comprehensive exploratory data analysis with visualizations
- **Model Training**: SMOTE application and Logistic Regression training
- **Results**: Model performance metrics, confusion matrix, and decision boundary

## Running the Dashboard

### Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

### Run

```bash
streamlit run dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

## Dashboard Sections

1. **Data Overview**: View dataset statistics, preview, and column information
2. **Data Cleaning**: See missing values before/after cleaning
3. **EDA**: Explore survival distributions, correlations, and visualizations
4. **Model Training**: View SMOTE application for class balancing
5. **Results**: See model accuracy, confusion matrix, classification report, and decision boundary

## Model Details

- **Algorithm**: Logistic Regression
- **Preprocessing**: Label Encoding, SMOTE for class balancing
- **Features Used**: Pclass, Sex, Age, SibSp, Parch, Fare, Cabin, Embarked
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score

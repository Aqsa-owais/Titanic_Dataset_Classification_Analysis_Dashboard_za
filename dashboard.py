import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Titanic Dataset Analysis", layout="wide")

st.markdown("""
    <style>
    .main { padding: 2rem; }
    h1 { color: #2C3E50; font-weight: 600; }
    h2 { color: #34495E; font-weight: 500; margin-top: 2rem; }
    h3 { color: #566573; font-weight: 500; }
    .stMetric { background-color: #F8F9FA; padding: 1rem; border-radius: 0.5rem; }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv("Titanic-Dataset.csv")
    return df

@st.cache_data
def prepare_data(df):
    df_processed = df.copy()
    df_processed['Age'] = df_processed['Age'].fillna(df_processed['Age'].median())
    df_processed['Cabin'] = df_processed['Cabin'].fillna("Unknown")
    df_processed['Embarked'] = df_processed['Embarked'].fillna(df_processed['Embarked'].mode()[0])
    df_processed['Age'] = df_processed['Age'].astype(int)

    catFeatures = [col for col in df_processed.columns if col in df_processed.select_dtypes(include=object).columns]
    labelEncode = LabelEncoder()
    for col in catFeatures:
        df_processed[col] = labelEncode.fit_transform(df_processed[col])

    return df_processed

@st.cache_data
def train_model(df_processed):
    y = df_processed['Survived']
    X = df_processed.drop(columns=['PassengerId', 'Name', 'Ticket', 'Survived'])

    sm = SMOTE(random_state=42)
    X_re, y_re = sm.fit_resample(X, y)
    X_train, X_test, y_train, y_test = train_test_split(X_re, y_re, test_size=0.25, random_state=42)

    log_reg = LogisticRegression()
    log_reg.fit(X_train, y_train)

    y_pred = log_reg.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred) * 100
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    return log_reg, X_train, X_test, y_train, y_test, y_pred, accuracy, cm, report, X_re, y_re

df = load_data()

st.title("Titanic Dataset - Classification Analysis Dashboard")
st.markdown("---")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Data Overview", "Data Cleaning", "EDA", "Model Training", "Results"])

with tab1:
    st.header("Data Exploration")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", df.shape[0])
    with col2:
        st.metric("Total Features", df.shape[1])
    with col3:
        st.metric("Duplicates", df.duplicated().sum())

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Dataset Information")
    col1, col2 = st.columns(2)

    with col1:
        st.write("**Numeric Columns:**")
        numeric_cols = df.select_dtypes(include='number').columns.tolist()
        st.write(numeric_cols)

    with col2:
        st.write("**Categorical Columns:**")
        cat_cols = df.select_dtypes(include=['object']).columns.tolist()
        st.write(cat_cols)

    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Column Details")
    st.write(df.columns.tolist())

with tab2:
    st.header("Data Cleaning")

    st.subheader("Missing Values - Before Cleaning")
    missing_before = df.isnull().sum()
    fig, ax = plt.subplots(figsize=(10, 5))
    missing_before[missing_before > 0].plot(kind='bar', color='#E74C3C', ax=ax)
    ax.set_title("Missing Values by Column", fontsize=14, fontweight='bold')
    ax.set_xlabel("Columns", fontsize=12)
    ax.set_ylabel("Missing Count", fontsize=12)
    plt.xticks(rotation=45)
    st.pyplot(fig)

    st.markdown("""
    **Cleaning Steps Applied:**
    - Age: Filled with median value
    - Cabin: Filled with "Unknown"
    - Embarked: Filled with mode value
    - Age: Converted to integer type
    """)

    df_clean = df.copy()
    df_clean['Age'] = df_clean['Age'].fillna(df_clean['Age'].median())
    df_clean['Cabin'] = df_clean['Cabin'].fillna("Unknown")
    df_clean['Embarked'] = df_clean['Embarked'].fillna(df_clean['Embarked'].mode()[0])

    st.subheader("Missing Values - After Cleaning")
    missing_after = df_clean.isnull().sum()
    st.write(missing_after[missing_after > 0] if missing_after.sum() > 0 else "No missing values!")

with tab3:
    st.header("Exploratory Data Analysis")

    st.subheader("Survival Distribution")
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        df['Survived'].value_counts().plot(kind='bar', color=['#FFB3AB', '#D8B7DD'], ax=ax)
        ax.set_title("Survival Counts", fontsize=14, fontweight='bold')
        ax.set_xlabel("Survived", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.set_xticklabels(['Not Survived', 'Survived'], rotation=0)
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = df["Survived"].value_counts()
        ax.pie(counts.values, labels=["Not Survived (0)", "Survived (1)"], autopct='%1.1f%%', colors=['#FFB3AB', '#D8B7DD'])
        ax.set_title("Survival Ratio", fontsize=14, fontweight='bold')
        st.pyplot(fig)

    st.subheader("Correlation Matrix")
    df_encoded = prepare_data(df)
    fig, ax = plt.subplots(figsize=(12, 10))
    correlation_matrix = df_encoded.select_dtypes(include=['number']).corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='Pastel1', ax=ax, fmt='.2f')
    ax.set_title('Correlation Matrix of Titanic Dataset', fontsize=16, fontweight='bold')
    st.pyplot(fig)

    st.subheader("Categorical Analysis")
    categorical_cols = ['Sex', 'Embarked']

    for col in categorical_cols:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.countplot(x=col, data=df, palette="Set2", ax=ax)
        ax.set_title(f'Countplot of {col}', fontsize=14, fontweight='bold')
        st.pyplot(fig)

    st.subheader("Sigmoid Function")
    lim = 6
    t = np.linspace(-lim, lim, 100)
    sig = 1 / (1 + np.exp(-t))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot([-lim, lim], [0, 0], "k-")
    ax.plot([-lim, lim], [0.5, 0.5], "k:")
    ax.plot([-lim, lim], [1, 1], "k:")
    ax.plot([0, 0], [-1.1, 1.1], "k-")
    ax.plot(t, sig, "b-", linewidth=2, label="Sigmoid Function")
    ax.set_xlabel("t", fontsize=12)
    ax.set_ylabel("sigmoid(t)", fontsize=12)
    ax.legend(loc="upper left")
    ax.axis([-lim, lim, -0.1, 1.1])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.grid()
    ax.set_title("Sigmoid Function Curve", fontsize=14, fontweight='bold')
    st.pyplot(fig)

with tab4:
    st.header("Model Training")

    df_processed = prepare_data(df)

    st.subheader("SMOTE - Handling Class Imbalance")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(x='Survived', data=df, palette="Set2", ax=ax)
        ax.set_title('Before Applying SMOTE', fontsize=12, fontweight='bold')
        st.pyplot(fig)

    with col2:
        y = df_processed['Survived']
        X = df_processed.drop(columns=['PassengerId', 'Name', 'Ticket', 'Survived'])
        sm = SMOTE(random_state=42)
        X_re, y_re = sm.fit_resample(X, y)
        y_resampled_df = pd.DataFrame(y_re, columns=['Survived'])

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(x='Survived', data=y_resampled_df, palette="Set2", ax=ax)
        ax.set_title('After Applying SMOTE', fontsize=12, fontweight='bold')
        st.pyplot(fig)

    st.subheader("Model: Logistic Regression")
    st.markdown("""
    **Training Configuration:**
    - Algorithm: Logistic Regression
    - Train-Test Split: 75% - 25%
    - Oversampling: SMOTE
    - Random State: 42
    """)

with tab5:
    st.header("Model Results")

    df_processed = prepare_data(df)
    log_reg, X_train, X_test, y_train, y_test, y_pred, accuracy, cm, report, X_re, y_re = train_model(df_processed)

    st.subheader("Model Performance")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Accuracy", f"{accuracy:.2f}%")
    with col2:
        st.metric("Precision", f"{report['1']['precision']*100:.2f}%")
    with col3:
        st.metric("Recall", f"{report['1']['recall']*100:.2f}%")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, annot_kws={'size': 14}, ax=ax)
        ax.set_xlabel('Predicted Labels', fontsize=12)
        ax.set_ylabel('True Labels', fontsize=12)
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        st.pyplot(fig)

    with col2:
        st.subheader("Classification Report")
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df.style.format("{:.2f}"), use_container_width=True)

    st.subheader("Predictions vs Actual")
    pred_vs_actual = pd.DataFrame({'Actual': y_test.values[:10], 'Predicted': y_pred[:10]})
    st.dataframe(pred_vs_actual, use_container_width=True)

    st.subheader("Decision Boundary (Pclass vs Fare)")
    df_processed = prepare_data(df)
    x = df_processed[["Pclass", "Fare"]].values
    Y = df_processed["Survived"].values
    x_train, x_test, Y_train, Y_test = train_test_split(x, Y, random_state=42)

    model = LogisticRegression(C=2, random_state=42)
    model.fit(x_train, Y_train)

    x0_min, x0_max = x[:, 0].min() - 0.5, x[:, 0].max() + 0.5
    x1_min, x1_max = x[:, 1].min() - 10, x[:, 1].max() + 10

    x0, x1 = np.meshgrid(np.linspace(x0_min, x0_max, 500), np.linspace(x1_min, x1_max, 500))
    X_new = np.c_[x0.ravel(), x1.ravel()]
    y_proba = model.predict_proba(X_new)[:, 1]
    zz = y_proba.reshape(x0.shape)

    left_right = np.array([x0_min, x0_max])
    boundary = -((model.coef_[0, 0] * left_right + model.intercept_[0]) / model.coef_[0, 1])

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.plot(x_train[Y_train == 0, 0], x_train[Y_train == 0, 1], "bs", label="Not Survived")
    ax.plot(x_train[Y_train == 1, 0], x_train[Y_train == 1, 1], "g^", label="Survived")
    contour = ax.contour(x0, x1, zz, cmap=plt.cm.brg)
    ax.clabel(contour, inline=1)
    ax.plot(left_right, boundary, "k--", linewidth=3)
    ax.set_xlabel("Pclass", fontsize=12)
    ax.set_ylabel("Fare", fontsize=12)
    ax.set_title("Titanic Logistic Regression Decision Boundary", fontsize=14, fontweight='bold')
    ax.grid()
    ax.legend()
    st.pyplot(fig)

st.markdown("---")
st.markdown("**Dashboard created using Streamlit | Titanic Dataset Classification Analysis**")

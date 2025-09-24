import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve, mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

# === 1. Data Loading and Preprocessing

@st.cache_data
def load_data():
    df = pd.read_csv("Employee-Attrition.csv")
    return df

def preprocess_data(df):
    # Fill missing values if any
    if df.isnull().sum().any():
        df = df.fillna(0)

    # Label encode categorical features
    label_encoder = preprocessing.LabelEncoder()
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        df[col] = label_encoder.fit_transform(df[col].astype(str))
    return df

# === 2. Feature Engineering

def feature_engineering(df):
    # Tenure category
    def tenure_category(years):
        if years < 2:
            return 0  # New
        elif 2 <= years < 5:
            return 1  # Experienced
        elif 5 <= years < 10:
            return 2  # Veteran
        else:
            return 3  # Long_Term

    df['TenureCategory'] = df['YearsAtCompany'].apply(tenure_category)

    # Normalize PerformanceRating if exists
    if 'PerformanceRating' in df.columns:
        df['PerformanceRatingNorm'] = (df['PerformanceRating'] - df['PerformanceRating'].min()) / (df['PerformanceRating'].max() - df['PerformanceRating'].min())
    else:
        df['PerformanceRatingNorm'] = 0  # default if no column

    # Engagement score from JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance
    engagement_feats = ['JobSatisfaction', 'EnvironmentSatisfaction', 'WorkLifeBalance']
    for feat in engagement_feats:
        if feat not in df.columns:
            df[feat] = 0
    df['EngagementScore'] = df[engagement_feats].mean(axis=1)

    return df

# === 3. Model Training and Prediction Functions

# Attrition Model (Classification)
@st.cache_resource
def train_attrition_model(df, features):
    target = 'Attrition'
    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.25, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:,1]

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)

    return model, X_test, y_test, y_pred_proba, accuracy, auc

# Performance Rating Model (Regression)
@st.cache_resource
def train_performance_model(df, features):
    target = 'PerformanceRating'
    if target not in df.columns:
        st.error("PerformanceRating column not found.")
        return None, None, None, None, None, None
    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # rmse = mean_squared_error(y_test, y_pred, squared=False)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    return model, X_test, y_test, y_pred, rmse, r2

# Promotion Likelihood Model (Regression)
@st.cache_resource
def train_promotion_model(df, features):
    target = 'YearsSinceLastPromotion'
    if target not in df.columns:
        st.error("YearsSinceLastPromotion column not found.")
        return None, None, None, None, None, None
    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # rmse = mean_squared_error(y_test, y_pred, squared=False)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    return model, X_test, y_test, y_pred, rmse, r2

# === 4. Streamlit App ===

def main():
    st.title("Employee Analytics Dashboard")
    st.write("""
    This dashboard supports 3 predictive analytics tasks:
    1) Employee Attrition Prediction
    2) Performance Rating Prediction
    3) Employee Promotion Likelihood Prediction
    """)

    # Load and preprocess data
    df = load_data()
    st.subheader("Raw Data Sample")
    st.dataframe(df.head(10))

    df = preprocess_data(df)
    df = feature_engineering(df)
    st.subheader("Data After Feature Engineering Sample")
    st.dataframe(df.head(10))

    task = st.selectbox("Select Prediction Task", 
                        ["Employee Attrition", "Performance Rating", "Promotion Likelihood"])

    if task == "Employee Attrition":
        st.header("Predicting Employee Attrition")
        # Select features for attrition (can customize)
        default_features = ['Age', 'Department', 'MonthlyIncome', 'JobSatisfaction', 'YearsAtCompany', 
                            'MaritalStatus', 'OverTime', 'TenureCategory', 'EngagementScore']
        features = st.multiselect("Select Features for Attrition Model", options=df.columns.tolist(), default=default_features)

        if st.button("Train Attrition Model"):
            model, X_test, y_test, y_pred_proba, accuracy, auc = train_attrition_model(df, features)
            st.success(f"Model Trained! Accuracy: {accuracy*100:.2f}%, AUC: {auc*100:.2f}%")

            # Feature importance plot
            feat_importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
            st.subheader("Key Drivers of Attrition")
            fig, ax = plt.subplots(figsize=(10,6))
            sns.barplot(x=feat_importances[:10], y=feat_importances.index[:10], palette='viridis', ax=ax)
            st.pyplot(fig)

            # ROC Curve
            st.subheader("ROC Curve")
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            fig2, ax2 = plt.subplots(figsize=(8,5))
            ax2.plot(fpr, tpr, label=f'AUC = {auc:.2f}')
            ax2.plot([0,1], [0,1], linestyle='--', color='gray')
            ax2.set_xlabel("False Positive Rate")
            ax2.set_ylabel("True Positive Rate")
            ax2.legend()
            st.pyplot(fig2)

            # At-risk employees
            risk_threshold = st.slider("Set Attrition Risk Threshold", 0.0, 1.0, 0.5)
            df['Attrition_Prob'] = model.predict_proba(df[features])[:,1]
            at_risk = df[df['Attrition_Prob'] >= risk_threshold].sort_values(by='Attrition_Prob', ascending=False)
            st.subheader(f"At-Risk Employees (Probability >= {risk_threshold})")
            cols_show = ['Attrition_Prob', 'JobSatisfaction', 'MonthlyIncome', 'YearsAtCompany', 'EngagementScore', 'TenureCategory']
            cols_show = [c for c in cols_show if c in at_risk.columns]
            st.dataframe(at_risk[cols_show].head(20))

    elif task == "Performance Rating":
        st.header("Predicting Performance Rating")
        default_features = ['Education', 'JobInvolvement', 'JobLevel', 'MonthlyIncome', 
                            'YearsAtCompany', 'YearsInCurrentRole', 'EngagementScore']
        features = st.multiselect("Select Features for Performance Model", options=df.columns.tolist(), default=default_features)

        if st.button("Train Performance Model"):
            model, X_test, y_test, y_pred, rmse, r2 = train_performance_model(df, features)
            if model is None:
                return

            st.success(f"Model Trained! RMSE: {rmse:.2f}, R²: {r2:.2f}")

            # Feature importance
            feat_importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
            st.subheader("Key Drivers of Performance Rating")
            fig, ax = plt.subplots(figsize=(10,6))
            sns.barplot(x=feat_importances[:10], y=feat_importances.index[:10], palette='plasma', ax=ax)
            st.pyplot(fig)

            # Actual vs Predicted plot
            st.subheader("Actual vs Predicted Performance Ratings")
            fig2, ax2 = plt.subplots(figsize=(8,6))
            ax2.scatter(y_test, y_pred, alpha=0.5)
            ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
            ax2.set_xlabel("Actual Performance Rating")
            ax2.set_ylabel("Predicted Performance Rating")
            st.pyplot(fig2)

    elif task == "Promotion Likelihood":
        st.header("Predicting Employee Promotion Likelihood")
        default_features = ['JobLevel', 'TotalWorkingYears', 'YearsInCurrentRole', 'PerformanceRating', 'Education']
        features = st.multiselect("Select Features for Promotion Model", options=df.columns.tolist(), default=default_features)

        if st.button("Train Promotion Model"):
            model, X_test, y_test, y_pred, rmse, r2 = train_promotion_model(df, features)
            if model is None:
                return

            st.success(f"Model Trained! RMSE: {rmse:.2f}, R²: {r2:.2f}")

            # Feature importance
            feat_importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
            st.subheader("Key Drivers of Promotion Likelihood")
            fig, ax = plt.subplots(figsize=(10,6))
            sns.barplot(x=feat_importances[:10], y=feat_importances.index[:10], palette='magma', ax=ax)
            st.pyplot(fig)

            # Actual vs Predicted plot
            st.subheader("Actual vs Predicted Years Since Last Promotion")
            fig2, ax2 = plt.subplots(figsize=(8,6))
            ax2.scatter(y_test, y_pred, alpha=0.5)
            ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
            ax2.set_xlabel("Actual Years Since Last Promotion")
            ax2.set_ylabel("Predicted Years Since Last Promotion")
            st.pyplot(fig2)

if __name__ == "__main__":
    main()

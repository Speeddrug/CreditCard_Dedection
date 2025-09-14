# app.py

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# -----------------------------
# Suppress warnings
# -----------------------------
warnings.filterwarnings("ignore")  # Ignore convergence & feature warnings

# -----------------------------
# Dark theme CSS
# -----------------------------
st.markdown("""
    <style>
    .stApp {background-color: #0E1117; color: #F0F0F0;}
    div.stButton > button {background-color: #4CAF50; color: white; height: 3em; width: 12em; border-radius: 10px; border: none;}
    .stSlider > label {color: #F0F0F0; font-weight: bold;}
    .stSelectbox > label {color: #F0F0F0; font-weight: bold;}
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# Load dataset
# -----------------------------
data = pd.read_csv('creditcard.csv')
legit = data[data.Class == 0]
fraud = data[data.Class == 1]

# Undersample legit to balance dataset
legit_sample = legit.sample(n=len(fraud), random_state=2)
data = pd.concat([legit_sample, fraud], axis=0)

X = data.drop(columns='Class', axis=1)
y = data['Class']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=2
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# Train Models
# -----------------------------
# Logistic Regression
lr_model = LogisticRegression(random_state=2)
lr_model.fit(X_train_scaled, y_train)

# SVM
svm_model = SVC(kernel='linear', random_state=2)
svm_model.fit(X_train_scaled, y_train)

# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=2)
rf_model.fit(X_train_scaled, y_train)

# Autoencoder
autoencoder = MLPRegressor(hidden_layer_sizes=(14,7,14), max_iter=500, random_state=2)
X_train_legit = X_train_scaled[y_train == 0]
autoencoder.fit(X_train_legit, X_train_legit)
reconstruction_error = np.mean(np.square(X_train_legit - autoencoder.predict(X_train_legit)), axis=1)
threshold = np.mean(reconstruction_error) + 2 * np.std(reconstruction_error)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("💳 Credit Card Fraud Detection")
st.write("Adjust the sliders to input transaction features:")

# -----------------------------
# Pre-fill sliders with a sample legitimate transaction
# -----------------------------
sample_legit = X_train[y_train==0].iloc[0]
feature_names = X.columns.tolist()
input_data = []

with st.expander("Transaction Features (Sliders)"):
    for feature in feature_names:
        min_val = float(X[feature].min())
        max_val = float(X[feature].max())
        mean_val = float(X[feature].mean())
        # pre-fill slider with sample legitimate transaction
        val = st.slider(f"{feature}", min_value=min_val, max_value=max_val,
                        value=float(sample_legit[feature]), step=(max_val-min_val)/1000 if max_val!=min_val else 1)
        input_data.append(val)

# Model selection
model_choice = st.selectbox("Select Model", ["Logistic Regression", "SVM", "Random Forest", "Autoencoder"])

# Prediction button
if st.button("Predict Transaction"):
    try:
        input_array = np.array(input_data).reshape(1,-1)
        input_scaled = scaler.transform(input_array)

        # Individual model predictions
        lr_pred = lr_model.predict(input_scaled)[0]
        svm_pred = svm_model.predict(input_scaled)[0]
        rf_pred = rf_model.predict(input_scaled)[0]
        ae_pred = 1 if np.mean(np.square(input_scaled - autoencoder.predict(input_scaled))) > threshold else 0

        # Majority vote
        preds = [lr_pred, svm_pred, rf_pred, ae_pred]
        legit_votes = preds.count(0)
        overall_pred = "✅ Legitimate Transaction" if legit_votes >= 2 else "⚠️ Fraudulent Transaction"

        # Show overall result
        st.subheader("🧮 Overall Prediction:")
        st.write(f"Based on majority vote of 4 models: **{overall_pred}**")

        # Show individual results
        st.subheader("Model Predictions:")
        st.write(f"Logistic Regression: {'✅ Legitimate' if lr_pred==0 else '⚠️ Fraudulent'}")
        st.write(f"SVM: {'✅ Legitimate' if svm_pred==0 else '⚠️ Fraudulent'}")
        st.write(f"Random Forest: {'✅ Legitimate' if rf_pred==0 else '⚠️ Fraudulent'}")
        st.write(f"Autoencoder: {'✅ Legitimate' if ae_pred==0 else '⚠️ Fraudulent'}")

        # Autoencoder reconstruction visualization
        st.subheader("Autoencoder Reconstruction Error")
        mse = np.mean(np.square(input_scaled - autoencoder.predict(input_scaled)))
        st.write(f"Transaction MSE: {mse:.4f}")
        plt.figure(figsize=(8,4))
        sns.histplot(reconstruction_error, bins=20, color='blue', kde=True)
        plt.axvline(mse, color='red', linestyle='--', label="Current Transaction")
        plt.axvline(threshold, color='green', linestyle='--', label="Threshold")
        plt.xlabel("Reconstruction Error")
        plt.ylabel("Frequency")
        plt.title("Reconstruction Error Distribution")
        plt.legend()
        st.pyplot(plt)

    except Exception as e:
        st.error(f"Error: {e}")

# -----------------------------
# Optional: Show Test Accuracies
# -----------------------------
if st.checkbox("Show Test Data Accuracies"):
    st.write("Logistic Regression:", accuracy_score(y_test, lr_model.predict(X_test_scaled)))
    st.write("SVM:", accuracy_score(y_test, svm_model.predict(X_test_scaled)))
    st.write("Random Forest:", accuracy_score(y_test, rf_model.predict(X_test_scaled)))
    # Autoencoder test accuracy
    X_test_ae_pred = autoencoder.predict(X_test_scaled)
    mse_test = np.mean(np.square(X_test_scaled - X_test_ae_pred), axis=1)
    y_test_ae_pred = [1 if e>threshold else 0 for e in mse_test]
    st.write("Autoencoder:", accuracy_score(y_test, y_test_ae_pred))

# -----------------------------
# Optional: Random Forest Feature Importance
# -----------------------------
if st.checkbox("Show Random Forest Feature Importance"):
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    plt.figure(figsize=(12,5))
    plt.title("Random Forest Feature Importance")
    plt.bar(range(X.shape[1]), importances[indices], color="skyblue", align="center")
    plt.xticks(range(X.shape[1]), [feature_names[i] for i in indices], rotation=90)
    st.pyplot(plt)

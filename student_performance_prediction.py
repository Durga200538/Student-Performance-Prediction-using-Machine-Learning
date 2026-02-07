"""
Student Performance Prediction using Machine Learning
=====================================================

This project predicts whether a student will PASS or FAIL
based on academic, social, and behavioral attributes.

Author : Your Name
Dataset: UCI Student Performance Dataset
"""

# -----------------------------
# Import Required Libraries
# -----------------------------
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# -----------------------------
# Global Variables
# -----------------------------
DATA_URL = "https://raw.githubusercontent.com/KunjalJethwani/StudentPerformance/master/student-mat.csv"
MODEL_PATH = "student_performance_model.pkl"


# -----------------------------
# Load Dataset
# -----------------------------
def load_data():
    print("Loading dataset...")
    df = pd.read_csv(DATA_URL, sep=';')
    print("Dataset loaded successfully")
    print("Shape of dataset:", df.shape)
    return df


# -----------------------------
# Data Understanding
# -----------------------------
def explore_data(df):
    print("\nDataset Information:")
    print(df.info())
    print("\nStatistical Summary:")
    print(df.describe())


# -----------------------------
# Create Target Variable
# -----------------------------
def create_target(df):
    print("\nCreating target variable (pass_fail)...")
    df['pass_fail'] = df['G3'].apply(lambda x: 1 if x >= 10 else 0)
    return df


# -----------------------------
# Data Cleaning
# -----------------------------
def clean_data(df):
    print("\nRemoving grade columns to prevent data leakage...")
    df.drop(['G1', 'G2', 'G3'], axis=1, inplace=True)
    return df


# -----------------------------
# Encode Categorical Columns
# -----------------------------
def encode_features(df):
    print("\nEncoding categorical features...")
    encoder = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = encoder.fit_transform(df[col])
    return df


# -----------------------------
# Split Dataset
# -----------------------------
def split_data(df):
    print("\nSplitting dataset into features and target...")
    X = df.drop('pass_fail', axis=1)
    y = df['pass_fail']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training samples:", X_train.shape[0])
    print("Testing samples :", X_test.shape[0])
    return X_train, X_test, y_train, y_test, X


# -----------------------------
# Train Logistic Regression
# -----------------------------
def train_logistic_regression(X_train, y_train):
    print("\nTraining Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    print("Logistic Regression training completed")
    return model


# -----------------------------
# Evaluate Model
# -----------------------------
def evaluate_model(model, X_test, y_test, model_name):
    print(f"\nEvaluating {model_name}...")
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    print(f"{model_name} Accuracy: {accuracy:.2f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    cm = confusion_matrix(y_test, predictions)
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    return accuracy


# -----------------------------
# Train Decision Tree
# -----------------------------
def train_decision_tree(X_train, y_train):
    print("\nTraining Decision Tree model...")
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    print("Decision Tree training completed")
    return model


# -----------------------------
# Save Model
# -----------------------------
def save_model(model):
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved successfully at {MODEL_PATH}")


# -----------------------------
# Predict Sample Student
# -----------------------------
def predict_sample(model, X):
    print("\nPredicting result for a sample student...")
    sample = X.iloc[0:1]
    result = model.predict(sample)

    if result[0] == 1:
        print("Prediction Result: PASS")
    else:
        print("Prediction Result: FAIL")


# -----------------------------
# Main Function
# -----------------------------
def main():
    df = load_data()
    explore_data(df)
    df = create_target(df)
    df = clean_data(df)
    df = encode_features(df)

    X_train, X_test, y_train, y_test, X = split_data(df)

    # Logistic Regression
    lr_model = train_logistic_regression(X_train, y_train)
    lr_accuracy = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")

    # Decision Tree
    dt_model = train_decision_tree(X_train, y_train)
    dt_accuracy = evaluate_model(dt_model, X_test, y_test, "Decision Tree")

    # Save best model
    if lr_accuracy >= dt_accuracy:
        print("\nSaving Logistic Regression as final model")
        save_model(lr_model)
        predict_sample(lr_model, X)
    else:
        print("\nSaving Decision Tree as final model")
        save_model(dt_model)
        predict_sample(dt_model, X)


# -----------------------------
# Entry Point
# -----------------------------
if __name__ == "__main__":
    main()

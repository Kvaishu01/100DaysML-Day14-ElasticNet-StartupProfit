# 🚀 ElasticNet Regression – Startup Profit Prediction (Streamlit App)

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_squared_error, r2_score
from io import StringIO

st.title("📊 ElasticNet Regression – Startup Profit Prediction")

# Embedded dataset (can be expanded)
csv_data = """R&D Spend,Administration,Marketing Spend,State,Profit
165349.2,136897.8,471784.1,New York,192261.83
162597.7,151377.59,443898.53,California,191792.06
153441.51,101145.55,407934.54,Florida,191050.39
144372.41,118671.85,383199.62,New York,182901.99
142107.34,91391.77,366168.42,Florida,166187.94
131876.9,99814.71,362861.36,California,156991.12
"""

# Load dataset
data = pd.read_csv(StringIO(csv_data))

st.subheader("📂 Startup Dataset (Sample)")
st.dataframe(data)

# Features & target
X = data.drop("Profit", axis=1)
y = data["Profit"]

# Encode categorical variables
X = pd.get_dummies(X, drop_first=True)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ElasticNet model
elastic_model = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42)
elastic_model.fit(X_train, y_train)

# Predictions
y_pred = elastic_model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("📌 Results")
st.write(f"🔹 **Mean Squared Error:** {mse:.2f}")
st.write(f"🔹 **R² Score:** {r2:.2f}")

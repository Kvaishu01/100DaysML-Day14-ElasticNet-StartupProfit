# 🚀 Day 14 – ElasticNet Regression: Startup Profit Prediction

## 📌 Problem Statement
Startups often invest in **R&D, Administration, and Marketing** to maximize profits.  
We use **ElasticNet Regression** (a hybrid of Lasso + Ridge) to predict startup profit.  

- **L1 (Lasso)** → Helps in feature selection.  
- **L2 (Ridge)** → Prevents overfitting by shrinking coefficients.  
- **ElasticNet** → Combines both strengths.  

---

## 📂 Dataset
We use the **50 Startups dataset**:
- **Features:** R&D Spend, Administration, Marketing Spend, State  
- **Target:** Profit  

---

## 🛠️ Tech Stack
- Python 🐍  
- Pandas, NumPy  
- scikit-learn  

---

## 📜 Steps
1. Load dataset  
2. Encode categorical variable (**State**)  
3. Train-Test Split (80:20)  
4. Train **ElasticNet Regression Model**  
5. Evaluate using **MSE** and **R² Score**  

---

## 📊 Results
Example Output:

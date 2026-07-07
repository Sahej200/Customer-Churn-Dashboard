📊 Customer Churn & Business Intelligence Dashboard

An interactive Streamlit dashboard that analyzes customer churn, segments customers by risk using a custom weighted scoring model, predicts churn probability with a trained machine learning model, and quantifies the revenue impact of retention strategies through a live what-if simulator.

🔗 Live Demo: [https://customer-churn-dashboard-sahej.streamlit.app/]


🎯 Overview

Customer churn is one of the most expensive problems for subscription-based businesses. This project turns a raw customer dataset into an end-to-end business intelligence tool — covering data cleaning, exploratory analysis, a rule-based risk scoring engine, a trained ML classifier, and a revenue-impact simulator, all wrapped in a live interactive dashboard.

The goal was to build something that goes beyond static charts and actually supports a decision — which customers should the retention team call first, and how much revenue is at stake if we do nothing.


✨ Features


📌 Overview Tab — KPI cards (total customers, churn rate, revenue at risk) and churn breakdown by contract type
🎯 Risk Segmentation Tab — customers bucketed into High/Medium/Low risk using a custom weighted scoring model, plus a prioritized action list of high-risk customers
🤖 ML Model Tab — a trained Logistic Regression classifier predicting churn probability per customer, with accuracy/AUC metrics and feature importance to show which factors actually drive churn
💰 Revenue Impact Tab — an interactive what-if slider that projects revenue saved under different retention-improvement scenarios
🔍 Sidebar Filters — filter the entire dashboard live by contract type, tenure bucket, and internet service
📄 PDF Export — one-click download of a summary report (KPIs, risk breakdown, top at-risk customers, model performance)



🛠️ Tech Stack


Python — core language
Streamlit — dashboard framework and UI
Pandas — data cleaning and transformation
Plotly Express — interactive charts
Scikit-learn — Logistic Regression churn prediction model
FPDF2 — PDF report generation



📂 Dataset

Telco Customer Churn dataset (IBM sample dataset via Kaggle) — ~7,000 customer records with demographics, account details, subscribed services, and churn status.


🧠 Methodology

1. Data Cleaning


Fixed blank/incorrectly-typed TotalCharges values
Standardized "No internet/phone service" labels to a consistent "No"
Engineered a TenureBucket feature (0-12, 13-24, 25-48, 49+ months)


2. Rule-Based Risk Scoring

A transparent, explainable weighted scoring model (not a black box) flags customers based on:


Contract type (month-to-month = highest risk)
Tenure (newer customers = higher risk)
Absence of tech support
Payment method (electronic check = higher risk)
Monthly charges relative to average


Customers are bucketed into High / Medium / Low Risk, giving the retention team a clear, explainable priority list.

3. Machine Learning Model

A Logistic Regression model was trained on an 80/20 train-test split to predict churn probability, achieving:


Accuracy: ~81.7%
AUC Score: ~0.862


Feature importance from the model's coefficients was used to validate the manually engineered risk score — contract type and tenure emerged as the strongest churn predictors in both approaches, cross-confirming the underlying business logic.

4. Revenue Impact Simulation

An interactive what-if slider models the revenue saved if churn is reduced by a given percentage, translating the analysis into a business/finance-relevant number rather than just a model metric.


🚀 Running Locally

bash# Clone the repo
git clone https://github.com/yourusername/customer-churn-bi-dashboard.git
cd customer-churn-bi-dashboard

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py

The app will open automatically at http://localhost:8501.


📈 Key Insights


Month-to-month contract customers churn at a significantly higher rate than one- or two-year contract customers
Customers without tech support and those paying via electronic check show elevated churn risk
The model's feature importance independently validated the manually engineered risk-scoring logic, reinforcing confidence in both approaches



🔮 Future Improvements


Add a more powerful model (XGBoost/Random Forest) and compare performance against Logistic Regression
Persist filtered views and model runs to a database instead of recomputing on every session
Add authentication for a retention-team-facing internal deployment
A/B test retention strategies and feed real outcomes back into the risk model



👤 Author

Sahej — B.Tech CSE (Full Stack), Bennett University
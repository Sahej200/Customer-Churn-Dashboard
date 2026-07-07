import streamlit as st
import pandas as pd
import plotly.express as px
import datetime
from fpdf import FPDF
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, roc_auc_score

st.set_page_config(page_title="Customer Churn Dashboard", layout="wide")
st.title("Customer Churn & Business Intelligence Dashboard")

tab1, tab2, tab3, tab4 = st.tabs(
    [" Overview", " Risk Segmentation", " ML Model", " Revenue Impact"]
)

# ============================================================
# DATA LOADING & CLEANING
# ============================================================
df = pd.read_csv("Telco-Customer-Churn.csv")

df['TotalCharges'] = df['TotalCharges'].replace(" ", pd.NA)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'])
df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'])

df['SeniorCitizen'] = df['SeniorCitizen'].map({0: "No", 1: "Yes"})

service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                 'TechSupport', 'StreamingTV', 'StreamingMovies']
for col in service_cols:
    df[col] = df[col].replace("No internet service", "No")
df['MultipleLines'] = df['MultipleLines'].replace("No phone service", "No")


def tenure_bucket(t):
    if t <= 12:
        return "0-12 months"
    elif t <= 24:
        return "13-24 months"
    elif t <= 48:
        return "25-48 months"
    else:
        return "49+ months"


df['TenureBucket'] = df['tenure'].apply(tenure_bucket)

# ============================================================
# SIDEBAR FILTERS
# ============================================================
st.sidebar.header("🔍 Filters")

contract_filter = st.sidebar.multiselect(
    "Contract Type", options=df['Contract'].unique(), default=df['Contract'].unique()
)
tenure_filter = st.sidebar.multiselect(
    "Tenure Bucket", options=df['TenureBucket'].unique(), default=df['TenureBucket'].unique()
)
internet_filter = st.sidebar.multiselect(
    "Internet Service", options=df['InternetService'].unique(), default=df['InternetService'].unique()
)

df = df[
    (df['Contract'].isin(contract_filter)) &
    (df['TenureBucket'].isin(tenure_filter)) &
    (df['InternetService'].isin(internet_filter))
]

st.sidebar.markdown("---")
st.sidebar.write(f"Showing **{len(df)}** of original customers based on filters.")

# ============================================================
# RISK SCORE
# ============================================================
def calculate_risk_score(row):
    score = 0
    if row['Contract'] == "Month-to-month":
        score += 30
    elif row['Contract'] == "One year":
        score += 10

    if row['tenure'] < 12:
        score += 25
    elif row['tenure'] < 24:
        score += 10

    if row['TechSupport'] == "No":
        score += 15

    if row['PaymentMethod'] == "Electronic check":
        score += 15

    if row['MonthlyCharges'] > df['MonthlyCharges'].mean():
        score += 15

    return score


df['ChurnRiskScore'] = df.apply(calculate_risk_score, axis=1)


def risk_category(score):
    if score >= 60:
        return "High Risk"
    elif score >= 30:
        return "Medium Risk"
    else:
        return "Low Risk"


df['RiskCategory'] = df['ChurnRiskScore'].apply(risk_category)

# ============================================================
# ML MODEL
# ============================================================
ml_df = df.copy()

label_encoders = {}
categorical_cols = ml_df.select_dtypes(include='object').columns.tolist()
categorical_cols.remove('customerID')

for col in categorical_cols:
    le = LabelEncoder()
    ml_df[col] = le.fit_transform(ml_df[col])
    label_encoders[col] = le

X = ml_df.drop(columns=['customerID', 'Churn', 'ChurnRiskScore', 'RiskCategory'])
y = ml_df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
auc_score = roc_auc_score(y_test, y_pred_proba)

df['ChurnProbability'] = model.predict_proba(X)[:, 1]

# ============================================================
# SHARED METRICS (used across tabs AND the PDF report)
# ============================================================
total_customers = len(df)
churned_customers = len(df[df['Churn'] == "Yes"])
churn_rate = (churned_customers / total_customers * 100) if total_customers > 0 else 0
revenue_at_risk = df[df['Churn'] == "Yes"]['MonthlyCharges'].sum()

risk_counts = df['RiskCategory'].value_counts().reset_index()
risk_counts.columns = ['RiskCategory', 'Count']

high_risk_df = df[df['RiskCategory'] == "High Risk"][
    ['customerID', 'Contract', 'tenure', 'MonthlyCharges', 'TechSupport', 'PaymentMethod', 'ChurnRiskScore']
].sort_values('ChurnRiskScore', ascending=False)

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.coef_[0]
}).sort_values('Importance', key=abs, ascending=False).head(10)

# ============================================================
# TAB 1 — OVERVIEW
# ============================================================
with tab1:
    st.subheader("Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", total_customers)
    col2.metric("Churned Customers", churned_customers)
    col3.metric("Churn Rate", f"{churn_rate:.1f}%")
    col4.metric("Revenue at Risk (Monthly)", f"${revenue_at_risk:,.0f}")

    st.markdown("---")
    st.subheader("Churn by Contract Type")
    contract_churn = df.groupby(['Contract', 'Churn']).size().reset_index(name='Count')
    fig1 = px.bar(
        contract_churn, x='Contract', y='Count', color='Churn', barmode='group',
        title="Customer Count by Contract Type and Churn Status"
    )
    st.plotly_chart(fig1, use_container_width=True)

    st.markdown("---")
    st.subheader("Cleaned Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

# ============================================================
# TAB 2 — RISK SEGMENTATION
# ============================================================
with tab2:
    st.subheader("Customer Risk Segmentation")
    fig2 = px.pie(
        risk_counts, names='RiskCategory', values='Count', title="Customers by Risk Category",
        color='RiskCategory',
        color_discrete_map={"High Risk": "red", "Medium Risk": "orange", "Low Risk": "green"}
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("🚨 High Risk Customers (Priority for Retention Team)")
    st.write(f"Found **{len(high_risk_df)}** high-risk customers out of {total_customers} total.")
    st.dataframe(high_risk_df, use_container_width=True)

# ============================================================
# TAB 3 — ML MODEL
# ============================================================
with tab3:
    st.subheader("🤖 ML Churn Prediction Model")
    col1, col2 = st.columns(2)
    col1.metric("Model Accuracy", f"{accuracy*100:.1f}%")
    col2.metric("AUC Score", f"{auc_score:.3f}")

    st.write("**What these numbers mean:**")
    st.write(f"- The model correctly predicts churn vs no-churn for **{accuracy*100:.1f}%** of customers it has never seen before.")
    st.write(f"- AUC score of **{auc_score:.3f}** (closer to 1.0 = better) measures how well the model ranks risky customers above safe ones.")

    st.write("Sample predictions (probability of churn per customer):")
    st.dataframe(
        df[['customerID', 'Contract', 'tenure', 'MonthlyCharges', 'ChurnProbability']]
        .sort_values('ChurnProbability', ascending=False)
        .head(10),
        use_container_width=True
    )

    st.markdown("---")
    st.subheader("📈 What Drives Churn? (Model Feature Importance)")
    fig3 = px.bar(
        importance_df, x='Importance', y='Feature', orientation='h',
        title="Top 10 Factors Influencing Churn (Positive = increases churn risk)",
        color='Importance', color_continuous_scale=['green', 'grey', 'red']
    )
    st.plotly_chart(fig3, use_container_width=True)
    st.caption("Positive bars push customers toward churning. Negative bars push them toward staying.")

# ============================================================
# TAB 4 — REVENUE IMPACT
# ============================================================
with tab4:
    st.subheader("💰 Revenue Impact: What-If Retention Scenario")
    retention_improvement = st.slider(
        "If we reduce churn by this percentage, how much revenue is saved?",
        min_value=0, max_value=50, value=10, step=1, format="%d%%"
    )

    improvement_rate = retention_improvement / 100
    customers_retained = churned_customers * improvement_rate
    avg_revenue_per_churned_customer = (
        revenue_at_risk / churned_customers if churned_customers > 0 else 0
    )
    revenue_saved = customers_retained * avg_revenue_per_churned_customer
    new_churn_rate = churn_rate * (1 - improvement_rate)

    col1, col2, col3 = st.columns(3)
    col1.metric("Customers Retained", f"{customers_retained:.0f}")
    col2.metric("Projected Revenue Saved (Monthly)", f"${revenue_saved:,.0f}")
    col3.metric("New Projected Churn Rate", f"{new_churn_rate:.1f}%")

# ============================================================
# PDF REPORT GENERATION
# ============================================================
def generate_pdf_report():
    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Customer Churn & BI Dashboard - Report", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "Key Metrics", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, f"Total Customers: {total_customers}", ln=True)
    pdf.cell(0, 8, f"Churned Customers: {churned_customers}", ln=True)
    pdf.cell(0, 8, f"Churn Rate: {churn_rate:.1f}%", ln=True)
    pdf.cell(0, 8, f"Revenue at Risk (Monthly): ${revenue_at_risk:,.0f}", ln=True)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "Risk Segmentation", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for _, row in risk_counts.iterrows():
        pdf.cell(0, 8, f"{row['RiskCategory']}: {row['Count']} customers", ln=True)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "Top 10 High Risk Customers", ln=True)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(38, 8, "Customer ID", border=1)
    pdf.cell(35, 8, "Contract", border=1)
    pdf.cell(20, 8, "Tenure", border=1)
    pdf.cell(30, 8, "Monthly $", border=1)
    pdf.cell(25, 8, "Risk Score", border=1, ln=True)
    pdf.set_font("Helvetica", "", 9)
    for _, row in high_risk_df.head(10).iterrows():
        pdf.cell(38, 8, str(row['customerID']), border=1)
        pdf.cell(35, 8, str(row['Contract']), border=1)
        pdf.cell(20, 8, str(row['tenure']), border=1)
        pdf.cell(30, 8, f"${row['MonthlyCharges']:.2f}", border=1)
        pdf.cell(25, 8, str(row['ChurnRiskScore']), border=1, ln=True)
    pdf.ln(5)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "ML Model Performance", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, f"Accuracy: {accuracy*100:.1f}%", ln=True)
    pdf.cell(0, 8, f"AUC Score: {auc_score:.3f}", ln=True)
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 8, "Top churn drivers (by model weight):", ln=True)
    pdf.set_font("Helvetica", "", 9)
    for _, row in importance_df.head(5).iterrows():
        direction = "increases risk" if row['Importance'] > 0 else "decreases risk"
        pdf.cell(0, 7, f"- {row['Feature']} ({direction})", ln=True)

    return bytes(pdf.output())


st.sidebar.markdown("---")
st.sidebar.subheader("📄 Export Report")
pdf_bytes = generate_pdf_report()
st.sidebar.download_button(
    label="⬇ Download PDF Report",
    data=pdf_bytes,
    file_name="churn_dashboard_report.pdf",
    mime="application/pdf"
)
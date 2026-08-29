import streamlit as st
import pandas as pd
st.set_page_config(
    page_title="Loan Analytics Dashboard",
    page_icon="💰",
    layout="wide"
)
st.title("💰 Loan Analytics & Prediction Dashboard")
st.write("Analyze loan data, customer patterns, and loan status using interactive analytics.")
st.title("Loan Analytics Dashboard")
st.title("AI Business Analytics Assistant")
st.subheader("📊 Key Metrics")
file = st.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)
if file:
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)

    st.write("Your Data")
    st.dataframe(df)

    st.write("Total Rows:", len(df))
    st.write("Total Columns:", len(df.columns))
    st.write("Check Missing Data")
    missing_data = df.isnull().sum()
    missing_data = missing_data[missing_data > 0]

    if len(missing_data) > 0:
        st.bar_chart(missing_data)
    else:
        st.write("No missing data")
        st.write("Data Summary")
    st.subheader("📊 Key Metrics")

    total_loans = len(df)
    avg_rate = df["INT_RATE"].mean()
    fully_paid = (df["LOAN_STATUS"] == "Fully Paid").sum()
    charged_off = (df["LOAN_STATUS"] == "Charged Off").sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("💰 Total Loans", total_loans)
    col2.metric("📈 Avg Interest Rate", f"{avg_rate:.2f}%")
    col3.metric("✅ Fully Paid", fully_paid)
    col4.metric("❌ Charged Off", charged_off)
    summary = df.describe()

    st.write(summary)
    st.write("LOAN_STATUS")

    status = df["LOAN_STATUS"].value_counts()

    st.bar_chart(status)
    st.write("Home Ownership")

    data = df["HOME_OWNERSHIP"].value_counts()

    st.bar_chart(data)
st.write("Employment Length")

data = df["EMP_LENGTH"].value_counts()

st.bar_chart(data)
st.write("Employee Title")

data = df["EMP_TITLE"].value_counts().head(10)

st.bar_chart(data)
st.write("Last Payment Date")

data = df["LAST_PAYMENT_DATE"].value_counts().head(10)

st.bar_chart(data)
st.write("Last Credit Pull Date")

data = df["LAST_CREDIT_PULL_DATE"].value_counts().head(10)

st.bar_chart(data)
st.write("Loan Grade")

data = df["GRADE"].value_counts()

st.bar_chart(data)
st.write("Address State")

data = df["ADDRESS_STATE"].value_counts().head(10)

st.bar_chart(data)
st.write("Loan Purpose")

data = df["PURPOSE"].value_counts().head(10)

st.bar_chart(data)
st.write("Verification Status")

data = df["VERIFICATION_STATUS"].value_counts()

st.bar_chart(data)
st.write("Average Loan Amount")

average_loan = df["LOAN_AMOUNT"].mean()
st.write(average_loan)
st.write("Average Interest Rate")

average_rate = df["INT_RATE"].mean()

st.write(average_rate)
st.write("Total Loan Records")

total_loans = len(df)

st.write(total_loans)
st.write("Total Loan Amount")

total_amount = df["LOAN_AMOUNT"].sum()

st.write(total_amount)
st.write("Loan Status Percentage")

data = df["LOAN_STATUS"].value_counts(normalize=True) * 100

st.bar_chart(data)
col1, col2, col3 = st.columns(3)

col1.metric("Total Loans", len(df))

col2.metric("Total Loan Amount", df["LOAN_AMOUNT"].sum())

col3.metric("Average Interest Rate", round(df["INT_RATE"].mean(), 2))
st.sidebar.title("Filters")
status = st.sidebar.selectbox(
    "Select Loan Status",
    ["All"] + list(df["LOAN_STATUS"].dropna().unique())
)

home = st.sidebar.selectbox(
    "Select Home Ownership",
    ["All"] + list(df["HOME_OWNERSHIP"].dropna().unique())
)

grade = st.sidebar.selectbox(
    "Select Grade",
    ["All"] + list(df["GRADE"].dropna().unique())
)

filtered_df = df.copy()

if status != "All":
    filtered_df = filtered_df[filtered_df["LOAN_STATUS"] == status]

if home != "All":
    filtered_df = filtered_df[filtered_df["HOME_OWNERSHIP"] == home]

if grade != "All":
    filtered_df = filtered_df[filtered_df["GRADE"] == grade]

st.write("Filtered Loans:", len(filtered_df))
st.write("Filtered Loan Status")

data = filtered_df["LOAN_STATUS"].value_counts()

st.bar_chart(data)
st.write("Loan Status for AI Model")
st.write(df["LOAN_STATUS"].value_counts())
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
df["EMP_LENGTH"] = df["EMP_LENGTH"].str.extract("(\d+)").astype(float)
X = df[["LOAN_AMOUNT", "INT_RATE", "EMP_LENGTH", "HOME_OWNERSHIP", "GRADE"]]

y = df["LOAN_STATUS"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
categorical = ["HOME_OWNERSHIP", "GRADE"]
numeric = ["LOAN_AMOUNT", "INT_RATE", "EMP_LENGTH"]

preprocessor = ColumnTransformer([
    ("numbers", SimpleImputer(strategy="median"), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

st.subheader("Loan Prediction Model")
st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
cm = confusion_matrix(y_test, y_pred)

st.subheader("📊 Confusion Matrix")
st.write(cm)
report = classification_report(y_test, y_pred)

st.subheader(" Classification Report")
st.text(report)
st.subheader("📊 Key Metrics")

total_loans = len(filtered_df)
avg_rate = filtered_df["INT_RATE"].mean()

col1, col2, col3 = st.columns(3)

col1.metric("Total Loans", total_loans)
col2.metric("Average Interest Rate", f"{avg_rate:.2f}%")
col3.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
st.subheader("📈 Loan Status")

status_count = filtered_df["LOAN_STATUS"].value_counts()

st.bar_chart(status_count)
st.subheader("📊 Loans by Grade")

grade_count = df["GRADE"].value_counts()

st.bar_chart(grade_count)
st.subheader("📈 Interest Rate Analysis")

st.line_chart(df["INT_RATE"])
st.subheader("💰 Loan Amount Analysis")
st.bar_chart(filtered_df["LOAN_AMOUNT"].value_counts().head(10))
st.subheader("🎯 Loan Purpose Analysis")

purpose_count = filtered_df["PURPOSE"].value_counts()

st.bar_chart(purpose_count)
st.subheader("🏠 Home Ownership Analysis")

home_count = filtered_df["HOME_OWNERSHIP"].value_counts()

st.bar_chart(home_count)
st.subheader("👷 Employment Length Analysis")

emp_count = filtered_df["EMP_LENGTH"].value_counts()

st.bar_chart(emp_count)
st.subheader("📊 Loan Grade Analysis")

grade_count = filtered_df["GRADE"].value_counts()

st.bar_chart(grade_count)
st.subheader("💸 Loan Amount by Loan Status")

status_amount = filtered_df.groupby("LOAN_STATUS")["LOAN_AMOUNT"].mean()
st.bar_chart(status_amount)
st.subheader("📈 Interest Rate by Loan Status")

status_rate = filtered_df.groupby("LOAN_STATUS")["INT_RATE"].mean()

st.bar_chart(status_rate)
st.subheader(" Loan Prediction")

amount = st.number_input("Loan Amount", min_value=0.0)
rate = st.number_input("Interest Rate", min_value=0.0)
years = st.number_input("Employment Years", min_value=0.0)

ownership = st.selectbox(
    "Home Ownership",
    df["HOME_OWNERSHIP"].dropna().unique()
)

grade = st.selectbox(
    "Loan Grade",
    df["GRADE"].dropna().unique()
)
if st.button("Predict"):
    loan = pd.DataFrame({
        "LOAN_AMOUNT": [amount],
        "INT_RATE": [rate],
        "EMP_LENGTH": [years],
        "HOME_OWNERSHIP": [ownership],
        "GRADE": [grade]
    })

    result = model.predict(loan)

    st.success(f"Loan Status: {result[0]}")
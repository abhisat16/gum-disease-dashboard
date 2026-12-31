from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Smoking and Gum Disease", layout="wide")

EDUCATION = ["Below grade 9", "Grade 9-11", "High school", "Some college", "College graduate"]
TARGET = "gum_disease_percent"


@st.cache_data
def load_data():
    df = pd.read_csv(Path(__file__).parent / "Periodontal_df.csv")
    df = df.rename(columns={
        "female": "is_female", "age": "age_years", "black": "is_black",
        "educf": "education_level", "income": "income_to_poverty_ratio",
        "cigsperday": "cigarettes_per_day", "pcteither": TARGET, "z": "is_smoker"
    })
    edu = df["education_level"].astype(str).str.strip()
    edu[edu.str.contains(r"Nov|Sep|\d{4}", case=False)] = "9-11"
    df["education_level"] = edu.replace({
        "<9": "Below grade 9", "9-11": "Grade 9-11", "HS/GED": "High school",
        "SomeCol": "Some college", "College": "College graduate"
    })
    df["Smoking"] = df["is_smoker"].map({0: "Non-smoker", 1: "Smoker"})
    df["Sex"] = df["is_female"].map({0: "Male", 1: "Female"})
    return df


def make_inputs(df):
    X = df[["is_female", "age_years", "is_black", "income_to_poverty_ratio",
            "cigarettes_per_day"]].astype(float)
    for level in EDUCATION:
        if level != "High school":
            X[level] = (df["education_level"] == level).astype(float)
    return X


@st.cache_resource
def train_model(df):
    X, y = make_inputs(df), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)
    ols = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HC3")
    ci = ols.conf_int()
    effects = pd.DataFrame({"Effect": ols.params, "Low 95%": ci[0],
                            "High 95%": ci[1], "p-value": ols.pvalues}).drop("const")
    return model, y_test, pred, effects


df = load_data()
model, y_test, pred, effects = train_model(df)

st.title("Smoking and Gum Disease Dashboard")
st.caption("882 adults from the US NHANES survey. Linear regression.")

st.sidebar.header("Filters")
st.sidebar.caption("These change the Overview tab only.")
age = st.sidebar.slider("Age", 30, 80, (30, 80))
sex = st.sidebar.multiselect("Sex", ["Male", "Female"], ["Male", "Female"])
education = st.sidebar.multiselect("Education", EDUCATION, EDUCATION)
view = df[df["age_years"].between(*age) & df["Sex"].isin(sex)
          & df["education_level"].isin(education)]

tab1, tab2, tab3 = st.tabs(["Overview", "Model", "Predict"])

with tab1:
    if view.empty:
        st.warning("No people match these filters.")
    else:
        means = view.groupby("Smoking")[TARGET].mean()
        c1, c2, c3 = st.columns(3)
        c1.metric("People", len(view))
        c2.metric("Smokers: sites with disease",
                  f"{means['Smoker']:.1f}%" if "Smoker" in means else "No data")
        c3.metric("Non-smokers: sites with disease",
                  f"{means['Non-smoker']:.1f}%" if "Non-smoker" in means else "No data")

        left, right = st.columns(2)
        with left:
            st.subheader("Average gum disease by smoking")
            st.bar_chart(means, y_label="% of sites")
            st.subheader("Age and gum disease")
            st.scatter_chart(view, x="age_years", y=TARGET, color="Smoking",
                             x_label="Age (years)", y_label="% of sites")
        with right:
            st.subheader("Average gum disease by education")
            st.bar_chart(view.groupby("education_level")[TARGET].mean(),
                         horizontal=True, x_label="% of sites", y_label="")
            st.subheader("Spread of gum disease")
            fig, ax = plt.subplots(figsize=(6, 3.6))
            ax.hist(view[TARGET], bins=30)
            ax.set(xlabel="% of sites with gum disease", ylabel="People")
            st.pyplot(fig)
            plt.close(fig)

with tab2:
    c1, c2, c3 = st.columns(3)
    c1.metric("Test R²", f"{r2_score(y_test, pred):.2f}")
    c2.metric("Average error (points)", f"{mean_absolute_error(y_test, pred):.1f}")
    c3.metric("Effect of 1 extra cigarette a day",
              f"+{effects.loc['cigarettes_per_day', 'Effect']:.2f} points")

    left, right = st.columns(2)
    with left:
        st.subheader("Effect of each factor")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.errorbar(effects["Effect"], range(len(effects)),
                    xerr=[effects["Effect"] - effects["Low 95%"],
                          effects["High 95%"] - effects["Effect"]], fmt="o", capsize=4)
        ax.axvline(0, color="red", linestyle="--")
        ax.set_yticks(range(len(effects)), effects.index)
        ax.set_xlabel("Change in gum disease (points), with 95% CI")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.subheader("Actual against predicted")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.scatter(y_test, pred, alpha=0.6)
        ax.plot([0, 100], [0, 100], color="red")
        ax.set(xlabel="Actual %", ylabel="Predicted %")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    st.dataframe(effects.round(3))
    st.caption("Education is compared with high school.")

with tab3:
    c1, c2 = st.columns(2)
    p_age = c1.slider("Age (years)", 30, 80, 50)
    p_cigs = c1.slider("Cigarettes per day", 0, 80, 10)
    p_income = c1.slider("Income (times the poverty line)", 0.0, 5.0, 2.0, 0.1)
    p_sex = c2.selectbox("Sex", ["Male", "Female"])
    p_race = c2.selectbox("Race (as recorded in the data)", ["Other", "Black"])
    p_edu = c2.selectbox("Education", EDUCATION, index=2)

    person = pd.DataFrame([{
        "is_female": int(p_sex == "Female"), "age_years": p_age,
        "is_black": int(p_race == "Black"), "income_to_poverty_ratio": p_income,
        "cigarettes_per_day": p_cigs, "education_level": p_edu
    }])
    no_smoking = person.assign(cigarettes_per_day=0)
    result = float(model.predict(make_inputs(person))[0])
    result = min(max(result, 0), 100)
    base = min(max(float(model.predict(make_inputs(no_smoking))[0]), 0), 100)

    a, b = st.columns(2)
    a.metric("Predicted sites with gum disease", f"{result:.1f}%")
    b.metric("Same person, not smoking", f"{base:.1f}%")
    st.info("For learning only, not for diagnosis. Predictions are off by about "
            "16 points on average, and this shows a link, not a cause.")

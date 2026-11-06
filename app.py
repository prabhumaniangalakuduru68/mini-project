
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Public-Health Survey Dashboard",
    layout="wide"
)

# 1. SYNTHETIC DATA SOURCE
BASE = {
    "Andhra Pradesh": [0.26, 0.14, 0.52, 0.78],
    "Tamil Nadu": [0.27, 0.16, 0.48, 0.72],
    "Kerala": [0.33, 0.20, 0.35, 0.45],
    "Maharashtra": [0.24, 0.11, 0.50, 0.35],
    "Uttar Pradesh": [0.19, 0.07, 0.62, 0.18],
    "Bihar": [0.17, 0.06, 0.66, 0.20],
    "West Bengal": [0.25, 0.10, 0.58, 0.38],
    "Karnataka": [0.25, 0.12, 0.46, 0.50],
}

YEARS = [2016, 2019, 2021, 2023]

IND = {
    "hypertension": "Hypertension",
    "diabetes": "Diabetes",
    "anaemia": "Anaemia",
    "obese": "Obesity (BMI >= 30)",
    "insured": "Health-insurance coverage",
}


@st.cache_data
def generate(n=6000, seed=42):
    rng = np.random.default_rng(seed)

    states = rng.choice(list(BASE.keys()), n)
    rural = rng.random(n) < 0.65
    sex = np.where(rng.random(n) < 0.5, "Female", "Male")
    age = np.round(
        18 + rng.random(n) ** 1.3 * 65
    ).astype(int)

    yi = rng.integers(0, len(YEARS), n)
    base = np.array([BASE[state] for state in states])

    age_factor = 1 + (age - 40) / 55
    time_factor = 1 + yi * 0.05
    area_factor = np.where(rural, 0.9, 1.12)

    def flag(probability):
        probability = np.clip(probability, 0, 0.95)
        return (
            rng.random(n) < probability
        ).astype(int)

    df = pd.DataFrame({
        "id": [f"R{i}" for i in range(n)],
        "state": states,
        "area": np.where(rural, "Rural", "Urban"),
        "sex": sex,
        "age": age,
        "year": np.array(YEARS)[yi],
        "bmi": np.round(
            19 + rng.random(n) * 9
            + (age > 35) * 2
            + (~rural) * 1.5,
            1
        ),
        "sbp": np.round(
            105 + age * 0.5 + rng.random(n) * 25
        ),
        "hypertension": flag(
            base[:, 0] * age_factor * time_factor
        ),
        "diabetes": flag(
            base[:, 1] * age_factor * area_factor * time_factor
        ),
        "anaemia": flag(
            base[:, 2] * np.where(
                sex == "Female", 1.25, 0.7
            )
        ),
        "insured": flag(
            base[:, 3] * (
                1 + yi * 0.12
                * np.where(rural, 1.1, 0.9)
            )
        ),
        "dist": np.round(
            rng.random(n) * np.where(rural, 25, 6), 1
        ),
    })

    # Add duplicate records and missing/invalid values
    duplicates = df.sample(150, random_state=1)
    df = pd.concat([df, duplicates], ignore_index=True)

    missing_bmi = df.sample(180, random_state=2).index
    df.loc[missing_bmi, "bmi"] = np.nan

    missing_sex = df.sample(90, random_state=3).index
    df.loc[missing_sex, "sex"] = np.nan

    invalid_age = df.sample(30, random_state=4).index
    df.loc[invalid_age, "age"] = 250

    return df


# 2. DATA CLEANING
def clean(raw):
    log = [f"Raw records loaded: {len(raw)}"]
    df = raw.copy()

    required = [
        "state", "area", "sex", "age", "year",
        "bmi", "sbp", "dist", "hypertension",
        "diabetes", "anaemia", "insured"
    ]

    missing_columns = [
        col for col in required if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "CSV file is missing these columns: "
            + ", ".join(missing_columns)
        )

    if "id" not in df.columns:
        df.insert(
            0, "id",
            [f"R{i}" for i in range(len(df))]
        )

    numeric_cols = [
        "age", "year", "bmi", "sbp", "dist",
        "hypertension", "diabetes", "anaemia", "insured"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    for col in ["state", "area", "sex"]:
        df[col] = (
            df[col]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .replace({"": "Unknown", "nan": "Unknown"})
        )

    before = len(df)
    df = df.drop_duplicates(subset="id")
    log.append(
        f"Duplicate records removed: {before - len(df)}"
    )

    before = len(df)
    df = df[
        df["age"].between(18, 110)
        & df["year"].notna()
        & df["year"].isin(YEARS)
    ].copy()

    log.append(
        "Invalid records removed: "
        f"{before - len(df)}"
    )

    if df.empty:
        raise ValueError(
            "No valid records remain after cleaning. "
            "Please check your CSV data."
        )

    for col in ["bmi", "sbp", "dist"]:
        missing_count = int(df[col].isna().sum())

        if df[col].notna().any():
            median_value = df[col].median()
        else:
            median_value = {
                "bmi": 25.0,
                "sbp": 120.0,
                "dist": 0.0
            }[col]

        df[col] = df[col].fillna(median_value)

        log.append(
            f"Missing {col}: {missing_count}; "
            f"filled with median/default ({median_value})"
        )

    for col in [
        "hypertension", "diabetes", "anaemia", "insured"
    ]:
        df[col] = (
            df[col]
            .fillna(0)
            .clip(0, 1)
            .astype(int)
        )

    df["agegrp"] = pd.cut(
        df["age"],
        bins=[17, 29, 44, 59, 110],
        labels=["18-29", "30-44", "45-59", "60+"]
    ).astype(str)

    df["obese"] = (df["bmi"] >= 30).astype(int)
    df["year"] = df["year"].astype(int)

    log.append(
        f"Final analysis records: {len(df)}"
    )

    return df, log


# 3. LOAD DATA
st.title("Public-Health Survey Dashboard")
st.caption(
    "Interactive exploration of survey microdata "
    "(prototype using synthetic data by default)"
)

uploaded_file = st.sidebar.file_uploader(
    "Upload survey CSV (optional)",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        raw = pd.read_csv(uploaded_file)
    else:
        raw = generate()

    data, log = clean(raw)

except Exception as error:
    st.error(f"Unable to load or clean data: {error}")
    st.stop()


# 4. FILTERS
st.sidebar.header("Filters")

indicator = st.sidebar.selectbox(
    "Indicator",
    list(IND.keys()),
    format_func=lambda key: IND[key]
)


def options(column):
    return sorted(data[column].dropna().unique().tolist())


selected_states = st.sidebar.multiselect(
    "State", options("state")
)

selected_areas = st.sidebar.multiselect(
    "Area", options("area")
)

selected_sexes = st.sidebar.multiselect(
    "Sex", options("sex")
)

selected_ages = st.sidebar.multiselect(
    "Age group", options("agegrp")
)

selected_years = st.sidebar.multiselect(
    "Survey year", options("year")
)


def apply_filters(frame, skip_year=False):
    result = frame.copy()

    filters = [
        ("state", selected_states),
        ("area", selected_areas),
        ("sex", selected_sexes),
        ("agegrp", selected_ages),
        (
            "year",
            [] if skip_year else selected_years
        ),
    ]

    for column, selection in filters:
        if selection:
            result = result[
                result[column].isin(selection)
            ]

    return result


filtered = apply_filters(data)
trend_data = apply_filters(data, skip_year=True)

indicator_name = IND[indicator]

if filtered.empty:
    st.warning(
        "No records match the selected filters. "
        "Please change your filters."
    )
    st.stop()


# 5. KEY PERFORMANCE INDICATORS
st.subheader("Key Health Indicators")

kpi_columns = st.columns(len(IND) + 1)

kpi_columns[0].metric(
    "Records", f"{len(filtered):,}"
)

for column, key in zip(kpi_columns[1:], IND.keys()):
    column.metric(
        IND[key],
        f"{filtered[key].mean() * 100:.1f}%"
    )


# 6. CHARTS
def rate(frame, group_by):
    return (
        frame.groupby(group_by, observed=True)[indicator]
        .mean()
        .mul(100)
        .round(1)
        .reset_index(name="rate")
    )


st.subheader("Health Indicator Analysis")

chart1, chart2 = st.columns(2)

by_state = rate(filtered, "state").sort_values(
    "rate", ascending=False
)

chart1.plotly_chart(
    px.bar(
        by_state,
        x="state",
        y="rate",
        title=f"{indicator_name} by state (%)",
        labels={"rate": "Prevalence (%)", "state": "State"}
    ),
    use_container_width=True
)

trend = rate(trend_data, "year").sort_values("year")

chart2.plotly_chart(
    px.line(
        trend,
        x="year",
        y="rate",
        markers=True,
        title=f"{indicator_name} trend across survey rounds (%)",
        labels={"rate": "Prevalence (%)", "year": "Survey year"}
    ).update_xaxes(type="category"),
    use_container_width=True
)

chart3, chart4 = st.columns(2)

age_sex = rate(filtered, ["agegrp", "sex"])

chart3.plotly_chart(
    px.bar(
        age_sex,
        x="agegrp",
        y="rate",
        color="sex",
        barmode="group",
        category_orders={
            "agegrp": ["18-29", "30-44", "45-59", "60+"]
        },
        title=f"{indicator_name} by age group and sex (%)",
        labels={"rate": "Prevalence (%)", "agegrp": "Age group"}
    ),
    use_container_width=True
)

area_state = rate(filtered, ["state", "area"])

chart4.plotly_chart(
    px.bar(
        area_state,
        x="state",
        y="rate",
        color="area",
        barmode="group",
        title=f"Urban vs rural: {indicator_name} (%)",
        labels={"rate": "Prevalence (%)", "state": "State"}
    ),
    use_container_width=True
)


# 7. REGIONAL COMPARISON TABLE
st.subheader("Regional Comparison Table")

table = (
    filtered.groupby("state")
    .agg(
        Records=("id", "count"),
        Hypertension=("hypertension", "mean"),
        Diabetes=("diabetes", "mean"),
        Anaemia=("anaemia", "mean"),
        Obesity=("obese", "mean"),
        Insured=("insured", "mean"),
        Mean_BMI=("bmi", "mean")
    )
    .reset_index()
)

percentage_columns = [
    "Hypertension", "Diabetes", "Anaemia",
    "Obesity", "Insured"
]

for column in percentage_columns:
    table[column] = (table[column] * 100).round(1)

table["Mean_BMI"] = table["Mean_BMI"].round(1)

st.dataframe(
    table.sort_values(
        "Hypertension", ascending=False
    ),
    use_container_width=True,
    hide_index=True
)


# 8. DOWNLOAD FILTERED DATA
st.download_button(
    label="Export filtered CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name="filtered_survey.csv",
    mime="text/csv"
)


# 9. PREPROCESSING REPORT
with st.expander("Data-preprocessing report"):
    st.text("\n".join(log))

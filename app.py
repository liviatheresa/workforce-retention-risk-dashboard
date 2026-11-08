import pandas as pd
import streamlit as st

from src import config
from src.exceptions import DataValidationError, ModelError
from src.models import load_model
from src.predict import score_employees

RISK_ORDER = ["Low", "Medium", "High"]
RISK_COLORS = {"Low": "#2e9e5b", "Medium": "#e6a100", "High": "#d64545"}

st.set_page_config(
    page_title="Workforce Retention Risk",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.10);
        border: 1px solid rgba(128, 128, 128, 0.30);
        border-radius: 12px;
        padding: 14px 18px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return load_model()


def read_csv_source(source) -> pd.DataFrame:
    if hasattr(source, "seek"):
        source.seek(0)
    try:
        df = pd.read_csv(source)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DataValidationError("The file could not be read as a CSV.") from error
    if df.empty:
        raise DataValidationError("The file has no data rows.")
    return df


def hotspot_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    table = df.groupby(column).agg(
        Employees=("RiskProbability", "size"),
        AverageRisk=("RiskProbability", "mean"),
        HighRisk=("RiskLevel", lambda s: int((s == "High").sum())),
    )
    table["AverageRisk"] = table["AverageRisk"].round(3)
    return table.sort_values("AverageRisk", ascending=False)


def colour_level(value: str) -> str:
    colour = RISK_COLORS.get(value, "#888888")
    return f"background-color: {colour}; color: white; font-weight: 600"


def show_employee_table(df: pd.DataFrame) -> None:
    styled = df.style.map(colour_level, subset=["RiskLevel"])
    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        column_config={
            "RiskProbability": st.column_config.ProgressColumn(
                "Risk estimate", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "TopRiskDrivers": st.column_config.TextColumn("Main risk drivers"),
        },
    )


def show_hotspot(df: pd.DataFrame, column: str, title: str) -> None:
    table = hotspot_table(df, column)
    st.markdown(f"**{title}**")
    left, right = st.columns([3, 2])
    left.bar_chart(table["AverageRisk"], color="#d64545")
    right.dataframe(
        table,
        use_container_width=True,
        column_config={
            "AverageRisk": st.column_config.ProgressColumn(
                "Average risk", min_value=0.0, max_value=1.0, format="%.2f"
            )
        },
    )


st.title("📊 Workforce Retention Risk Dashboard")
st.caption(
    "Find where attrition risk is concentrated and which employees may benefit "
    "from a supportive retention conversation."
)
st.warning(
    "Risk scores are statistical estimates from patterns in past data, not "
    "predictions about any individual. Use them to start supportive "
    "conversations, never for promotion, pay or dismissal decisions."
)

try:
    model = get_model()
except ModelError as error:
    st.error(str(error))
    st.stop()

st.sidebar.header("1. Choose data")
uploaded = st.sidebar.file_uploader("Upload employee CSV", type="csv")
use_demo = st.sidebar.checkbox("Use demo file (294 employees)")

if uploaded is not None:
    source = uploaded
elif use_demo:
    if not config.DEMO_FILE.exists():
        st.error("Demo file not found. Run: python -m src.main")
        st.stop()
    source = config.DEMO_FILE
else:
    st.info("Upload an employee CSV in the sidebar, or tick 'Use demo file' to begin.")
    with st.expander("How to use this dashboard", expanded=True):
        st.markdown(
            "1. Upload a CSV of employees, or use the demo file.\n"
            "2. Filter by department, job role or overtime.\n"
            "3. Move the risk slider to decide how many employees to flag.\n"
            "4. Explore hotspots and download the flagged list."
        )
    st.stop()

try:
    raw = read_csv_source(source)
    scored = score_employees(raw, model)
except DataValidationError as error:
    st.error(f"Could not process this file: {error}")
    st.stop()

dropped = len(raw) - len(scored)
if dropped > 0:
    st.info(f"{dropped} rows were removed (duplicates or missing values).")

st.sidebar.header("2. Filter")
departments = st.sidebar.multiselect(
    "Department",
    sorted(scored["Department"].unique()),
    default=sorted(scored["Department"].unique()),
)
roles = st.sidebar.multiselect(
    "Job role",
    sorted(scored["JobRole"].unique()),
    default=sorted(scored["JobRole"].unique()),
)
overtime = st.sidebar.multiselect(
    "Overtime",
    sorted(scored["OverTime"].unique()),
    default=sorted(scored["OverTime"].unique()),
)

st.sidebar.header("3. Set flag threshold")
threshold = st.sidebar.slider(
    "Flag employees at or above this risk", 0.05, 0.95, 0.50, 0.05
)
st.sidebar.caption(
    "Lower values flag more employees: more leavers caught, more false alarms."
)

filtered = scored[
    scored["Department"].isin(departments)
    & scored["JobRole"].isin(roles)
    & scored["OverTime"].isin(overtime)
]

if filtered.empty:
    st.warning("No employees match the current filters.")
    st.stop()

flagged = filtered[filtered["RiskProbability"] >= threshold]
high_count = int((filtered["RiskLevel"] == "High").sum())

col1, col2, col3, col4 = st.columns(4)
col1.metric("Employees", len(filtered))
col2.metric("High risk", high_count)
col3.metric("Average risk", f"{filtered['RiskProbability'].mean():.1%}")
col4.metric(f"Flagged at {threshold:.0%}", len(flagged))

overview_tab, hotspots_tab, employees_tab, about_tab = st.tabs(
    ["📈 Overview", "🔥 Hotspots", "👥 At-risk employees", "ℹ️ About this tool"]
)

with overview_tab:
    st.subheader("Risk segments")
    counts = filtered["RiskLevel"].value_counts().reindex(RISK_ORDER, fill_value=0)
    segment_df = pd.DataFrame(
        {
            "Segment": RISK_ORDER,
            "Employees": counts.values,
            "Colour": [RISK_COLORS[level] for level in RISK_ORDER],
        }
    )
    left, right = st.columns([3, 2])
    left.bar_chart(segment_df, x="Segment", y="Employees", color="Colour")
    with right:
        for level in RISK_ORDER:
            share = counts[level] / len(filtered)
            st.markdown(f"**{level}**: {counts[level]} employees ({share:.0%})")
            st.progress(float(share))
    st.caption(
        f"Low: under {config.MEDIUM_RISK_THRESHOLD:.0%}. "
        f"Medium: {config.MEDIUM_RISK_THRESHOLD:.0%} to {config.HIGH_RISK_THRESHOLD:.0%}. "
        f"High: {config.HIGH_RISK_THRESHOLD:.0%} or more."
    )

with hotspots_tab:
    st.subheader("Where is risk concentrated?")
    show_hotspot(filtered, "JobRole", "Average risk by job role")
    show_hotspot(filtered, "Department", "Average risk by department")
    show_hotspot(filtered, "OverTime", "Average risk by overtime")

with employees_tab:
    st.subheader("Employees flagged for a retention conversation")
    st.caption(
        f"{len(flagged)} of {len(filtered)} employees are at or above {threshold:.0%}. "
        "Sorted by estimated risk."
    )
    if flagged.empty:
        st.info("No employees at or above this threshold. Lower the slider to flag more.")
    else:
        show_employee_table(flagged)
        st.download_button(
            "⬇️ Download flagged employees (CSV)",
            flagged.to_csv(index=False).encode("utf-8"),
            "flagged_employees.csv",
            "text/csv",
        )

with about_tab:
    st.subheader("How to read these results")
    st.markdown(
        "- **Data:** the IBM HR Analytics dataset, which is synthetic and "
        "published for teaching. This is a working prototype showing how the "
        "tool would run on a company's own data, not a finding about real "
        "workforce behaviour.\n"
        "- **Model:** logistic regression. On held-out test data it ranks "
        "employees well (ROC AUC about 0.80), but at a 50% cut-off it finds "
        "about a third of actual leavers (recall 0.34, precision 0.64).\n"
        "- **Main risk drivers:** features whose value for that employee pushes "
        "the estimate above the average, for example overtime, frequent travel, "
        "or low satisfaction. They describe the model, not the cause of anyone "
        "leaving.\n"
        "- **Association, not causation:** patterns in the data do not prove "
        "that changing one factor will change an outcome.\n"
        "- **Appropriate use:** prioritising supportive conversations. "
        "Not appropriate for promotion, pay or dismissal decisions."
    )
    if config.MODEL_COMPARISON_FILE.exists():
        st.subheader("Model comparison (held-out test set)")
        st.dataframe(
            pd.read_csv(config.MODEL_COMPARISON_FILE, index_col=0),
            use_container_width=True,
        )
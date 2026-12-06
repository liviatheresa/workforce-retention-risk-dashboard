import csv
import hmac
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src import config, ui
from src.exceptions import DataValidationError, ModelError
from src.file_io import read_table, to_excel_bytes
from src.insights import (
    add_cost_columns,
    group_summary,
    suggested_actions,
    suppress_small_groups,
)
from src.models import load_model
from src.predict import get_employee_record, identifier_column, score_employees

RISK_ORDER = ui.RISK_ORDER
STATUS_OPTIONS = ["Not started", "Conversation held", "Plan agreed", "Stayed", "Left"]

APP_DIR = Path(__file__).parent
AUDIT_FILE = APP_DIR / "logs" / "audit.csv"
ACTION_FILE = APP_DIR / "data" / "action_log.csv"

st.set_page_config(page_title="Anchor", page_icon="⚓", layout="wide")
ui.inject_theme()


# ---------- access control and audit (prototype level) ----------

def get_role() -> str:
    """HR sees everything; Manager sees aggregate views only.

    Set ANCHOR_HR_PASSCODE and/or ANCHOR_MANAGER_PASSCODE as environment variables.
    If neither is set, the app runs open as HR and says so.
    """
    hr_code = os.environ.get("ANCHOR_HR_PASSCODE", "")
    manager_code = os.environ.get("ANCHOR_MANAGER_PASSCODE", "")
    if not hr_code and not manager_code:
        st.sidebar.warning("No passcode set. Running open as HR (prototype only).")
        return "HR"
    entered = st.sidebar.text_input("Passcode", type="password")
    if hr_code and hmac.compare_digest(entered, hr_code):
        return "HR"
    if manager_code and hmac.compare_digest(entered, manager_code):
        return "Manager"
    st.info("Enter your passcode in the sidebar to continue.")
    st.stop()


def append_csv_row(path: Path, header: list[str], row: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if is_new:
            writer.writerow(header)
        writer.writerow(row)


def audit(role: str, action: str, detail: str) -> None:
    append_csv_row(
        AUDIT_FILE,
        ["timestamp", "role", "action", "detail"],
        [datetime.now().isoformat(timespec="seconds"), role, action, detail],
    )


# ---------- data helpers ----------

@st.cache_resource
def get_model():
    return load_model()


def colour_level(value: str) -> str:
    background = ui.RISK_COLORS.get(value, "#888888")
    colour = ui.RISK_TEXT.get(value, "#FFFFFF")
    return f"background-color: {background}; color: {colour}; font-weight: 600"


def money(value: float, symbol: str) -> str:
    return f"{symbol}{value:,.0f}"


def export_columns(df: pd.DataFrame, id_column: str) -> pd.DataFrame:
    """Only the columns HR needs to act. Pay and protected attributes are never exported."""
    wanted = [
        id_column, "Department", "JobRole", "OverTime", "RiskProbability",
        "RiskLevel", "KeyTalent", "ExpectedLoss", "ActionThemes", "TopRiskDrivers",
    ]
    return df[[c for c in wanted if c in df.columns]]


def show_employee_table(df: pd.DataFrame, id_column: str) -> None:
    styled = export_columns(df, id_column).style.map(colour_level, subset=["RiskLevel"])
    st.dataframe(
        styled,
        width="stretch",
        hide_index=True,
        column_config={
            "RiskProbability": st.column_config.ProgressColumn(
                "Risk estimate", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "KeyTalent": st.column_config.CheckboxColumn("Key talent"),
            "ExpectedLoss": st.column_config.NumberColumn("Expected loss", format="%.0f"),
            "ActionThemes": st.column_config.TextColumn("Suggested focus"),
            "TopRiskDrivers": st.column_config.TextColumn("Main risk drivers"),
        },
    )


def show_hotspot(df: pd.DataFrame, column: str, title: str, min_size: int, threshold: float) -> None:
    table, hidden = suppress_small_groups(group_summary(df, column, threshold), min_size)
    st.markdown(f"#### {title}")
    if table.empty:
        st.info(f"Every group has fewer than {min_size} employees, so none are shown.")
        return
    st.altair_chart(
        ui.hotspot_chart(
            table, float(df["RiskProbability"].mean()),
            config.MEDIUM_RISK_THRESHOLD, config.HIGH_RISK_THRESHOLD,
        ),
        width="stretch",
        theme=None,
    )
    with st.expander("View as table"):
        st.dataframe(
            table,
            width="stretch",
            column_config={
                "AverageRisk": st.column_config.ProgressColumn(
                    "Average risk", min_value=0.0, max_value=1.0, format="%.2f"
                ),
                "FlaggedShare": st.column_config.NumberColumn("Flagged share", format="percent"),
            },
        )
    if hidden:
        st.caption(f"{hidden} group(s) with fewer than {min_size} employees are hidden for privacy.")


# ---------- header ----------

ui.header(
    "Anchor",
    "Find where attrition risk is concentrated and who may benefit from a supportive retention conversation.",
)
ui.notice(
    "Scores are statistical estimates from patterns in past data, not predictions about any "
    "individual. Use them to start supportive conversations, never for promotion, pay or "
    "dismissal decisions."
)

role = get_role()
is_hr = role == "HR"
st.sidebar.caption(f"Signed in as {role}")

try:
    model = get_model()
except ModelError as error:
    st.error(str(error))
    st.stop()

# ---------- data selection ----------

with st.sidebar.expander("Data", expanded=True):
    uploaded = st.file_uploader("Employee file (CSV or Excel)", type=["csv", "xlsx"])
    use_demo = st.checkbox("Use demo file (294 employees)", key="use_demo")
    previous_file = st.file_uploader("Previous snapshot (optional, for trends)", type=["csv", "xlsx"])

if uploaded is not None:
    source = uploaded
elif use_demo:
    if not config.DEMO_FILE.exists():
        st.error("Demo file not found. Run: python -m src.main")
        st.stop()
    source = config.DEMO_FILE
else:
    ui.welcome()
    st.button(
        "Try the demo file",
        type="primary",
        on_click=lambda: st.session_state.update(use_demo=True),
    )
    ui.footer(
        "Anchor is a prototype built on the synthetic IBM HR Analytics dataset. It is not suitable "
        "for real employee data without proper access control and a lawful basis for processing."
    )
    st.stop()

try:
    raw = read_table(source)
    scored = score_employees(raw, model)
except DataValidationError as error:
    st.error(f"Could not process this file: {error}")
    st.stop()

dropped = len(raw) - len(scored)
if dropped > 0:
    st.info(f"{dropped} rows were removed (duplicates or missing values).")

# ---------- sidebar controls ----------

with st.sidebar.expander("Filters"):
    departments = st.multiselect(
        "Department", sorted(scored["Department"].unique()), default=sorted(scored["Department"].unique())
    )
    roles = st.multiselect(
        "Job role", sorted(scored["JobRole"].unique()), default=sorted(scored["JobRole"].unique())
    )
    overtime = st.multiselect(
        "Overtime", sorted(scored["OverTime"].unique()), default=sorted(scored["OverTime"].unique())
    )
    key_talent_only = False
    if "PerformanceRating" in scored.columns:
        key_talent_only = st.checkbox("High performers only (regretted-loss view)")

with st.sidebar.expander("Flagging", expanded=True):
    threshold = st.slider("Flag employees at or above this risk", 0.05, 0.95, 0.30, 0.05)
    st.caption(
        "Default 30%: a missed leaver usually costs more than an extra conversation. "
        "Lower values flag more people: more leavers caught, more false alarms."
    )

with st.sidebar.expander("Cost assumptions"):
    currency = st.text_input("Currency symbol", value="$", max_chars=4)
    cost_multiplier = st.slider(
        "Replacement cost (% of annual pay)", 10, 200, 50, 5,
        help="Hiring, onboarding and lost productivity. Published ranges vary widely; set your own.",
    ) / 100
    fallback_pay = st.number_input(
        "Annual pay if MonthlyIncome is missing", min_value=0, value=50_000, step=5_000
    )
    key_talent_weight = st.slider(
        "Priority weight for high performers", 1.0, 3.0, 1.5, 0.1,
        help="Losing a high performer is treated as more costly when ranking.",
    )

with st.sidebar.expander("Privacy"):
    min_group = st.slider("Hide groups smaller than", 1, 20, 5)

costed = add_cost_columns(scored, cost_multiplier, float(fallback_pay), key_talent_weight)

filtered = costed[
    costed["Department"].isin(departments)
    & costed["JobRole"].isin(roles)
    & costed["OverTime"].isin(overtime)
]
if key_talent_only and "KeyTalent" in filtered.columns:
    filtered = filtered[filtered["KeyTalent"]]

if filtered.empty:
    st.warning("No employees match the current filters.")
    st.stop()

flagged = filtered[filtered["RiskProbability"] >= threshold]
high_count = int((filtered["RiskLevel"] == "High").sum())

ui.kpi_strip(
    [
        ("Employees", f"{len(filtered):,}", "after filters", ui.HARBOUR),
        ("High risk", f"{high_count}", f"{high_count / len(filtered):.0%} of employees", ui.RISK_COLORS["High"]),
        ("Average risk", f"{filtered['RiskProbability'].mean():.1%}", "estimated chance of leaving", ui.RISK_COLORS["Medium"]),
        (f"Flagged at {threshold:.0%}", f"{len(flagged)}", "at or above your threshold", ui.HARBOUR),
        ("Expected attrition cost", money(filtered["ExpectedLoss"].sum(), currency), "based on your cost assumptions", ui.RISK_COLORS["Low"]),
    ]
)

tab_names = ["Overview", "Hotspots", "Action playbook"]
if is_hr:
    tab_names += ["At-risk employees", "Employee lookup", "Follow-up log", "Fairness view"]
tabs = dict(zip(tab_names, st.tabs(tab_names)))
id_column = identifier_column(scored)

# ---------- overview ----------

with tabs["Overview"]:
    st.subheader("Risk mix")
    counts = filtered["RiskLevel"].value_counts().reindex(RISK_ORDER, fill_value=0)
    st.altair_chart(ui.risk_mix_chart(counts), width="stretch", theme=None)
    st.caption(
        f"Low: under {config.MEDIUM_RISK_THRESHOLD:.0%}. "
        f"Medium: {config.MEDIUM_RISK_THRESHOLD:.0%} to {config.HIGH_RISK_THRESHOLD:.0%}. "
        f"High: {config.HIGH_RISK_THRESHOLD:.0%} or more."
    )

    st.subheader("What could attrition cost?")
    flagged_cost = flagged["ExpectedLoss"].sum()
    high_cost = filtered.loc[filtered["RiskLevel"] == "High", "ReplacementCost"].sum()
    ui.kpi_strip(
        [
            ("Expected cost, everyone shown", money(filtered["ExpectedLoss"].sum(), currency), "risk x replacement cost"),
            (f"Expected cost, flagged at {threshold:.0%}", money(flagged_cost, currency), f"{len(flagged)} employees"),
            ("If every High-risk employee left", money(high_cost, currency), f"{high_count} employees"),
        ]
    )
    st.caption(
        f"Replacement cost is set to {cost_multiplier:.0%} of annual pay. Change it under "
        "Cost assumptions in the sidebar. This is a planning estimate, not a forecast."
    )

    if previous_file is not None:
        st.subheader("Change since the previous snapshot")
        try:
            previous = score_employees(read_table(previous_file), model)
            now = filtered.groupby("Department")["RiskProbability"].mean().rename("Now")
            before = previous.groupby("Department")["RiskProbability"].mean().rename("Before")
            trend = pd.concat([before, now], axis=1).dropna()
            trend["Change"] = trend["Now"] - trend["Before"]
            st.dataframe(
                trend.round(3),
                width="stretch",
                column_config={"Change": st.column_config.NumberColumn("Change", format="%+.3f")},
            )
            st.caption("Average estimated risk per department. A positive change means risk went up.")
        except DataValidationError as error:
            st.warning(f"The previous snapshot could not be used: {error}")

# ---------- hotspots ----------

with tabs["Hotspots"]:
    st.subheader("Where is risk concentrated?")
    st.caption(
        "Averages of the model's estimates, not observed attrition rates. "
        "The dashed line marks the average for the employees shown."
    )
    show_hotspot(filtered, "JobRole", "Job role", min_group, threshold)
    show_hotspot(filtered, "Department", "Department", min_group, threshold)
    show_hotspot(filtered, "OverTime", "Overtime", min_group, threshold)
    for extra, title in (("BusinessTravel", "Business travel"), ("YearsSinceLastPromotion", "Years since last promotion")):
        if extra in filtered.columns:
            show_hotspot(filtered, extra, title, min_group, threshold)

# ---------- action playbook ----------

with tabs["Action playbook"]:
    st.subheader("What should we do about the main risk drivers?")
    st.caption("How often each theme appears among flagged employees, with a suggested response.")
    theme_counts: dict[str, dict] = {}
    for drivers in flagged.get("TopRiskDrivers", pd.Series(dtype=str)):
        for theme, action in suggested_actions(drivers):
            entry = theme_counts.setdefault(theme, {"Employees": 0, "Suggested action": action})
            entry["Employees"] += 1
    if not theme_counts:
        st.info("No flagged employees have recognised risk drivers at this threshold.")
    else:
        playbook_df = pd.DataFrame(theme_counts).T.sort_values("Employees", ascending=False)
        playbook_df, hidden_themes = suppress_small_groups(playbook_df, min_group)
        st.dataframe(playbook_df, width="stretch")
        if hidden_themes:
            st.caption(f"Themes affecting fewer than {min_group} employees are hidden for privacy.")
    st.caption(
        "Suggestions are conversation starters matched to model drivers, which describe "
        "associations in past data, not proven causes."
    )

# ---------- HR-only tabs ----------

if is_hr:
    with tabs["At-risk employees"]:
        st.subheader("Employees flagged for a retention conversation")
        sort_choice = st.radio(
            "Sort by",
            ["Priority (cost, high performers first)", "Risk estimate", "Expected loss"],
            horizontal=True,
        )
        sort_column = {
            "Priority (cost, high performers first)": "PriorityScore",
            "Risk estimate": "RiskProbability",
            "Expected loss": "ExpectedLoss",
        }[sort_choice]
        st.caption(f"{len(flagged)} of {len(filtered)} employees are at or above {threshold:.0%}.")
        if flagged.empty:
            st.info("No employees are at or above this threshold. Lower the slider to flag more.")
        else:
            ranked = flagged.sort_values(sort_column, ascending=False)
            show_employee_table(ranked, id_column)
            export = export_columns(ranked, id_column)
            csv_col, excel_col, _ = st.columns([1, 1, 2])
            if csv_col.download_button(
                "Download as CSV",
                export.to_csv(index=False).encode("utf-8"),
                "flagged_employees.csv",
                "text/csv",
            ):
                audit(role, "download_flagged_csv", f"{len(ranked)} rows")
            if excel_col.download_button(
                "Download as Excel",
                to_excel_bytes(export),
                "flagged_employees.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ):
                audit(role, "download_flagged_excel", f"{len(ranked)} rows")

    with tabs["Employee lookup"]:
        st.subheader("Look up one employee")
        st.caption("Each lookup is recorded in logs/audit.csv.")
        entered = st.text_input(f"Enter {id_column}", key="lookup_input")
        if not entered.strip():
            st.info(f"Type an {id_column} above to see that employee's estimate.")
        else:
            try:
                number = int(entered.strip())
                record = get_employee_record(scored, number)
            except ValueError:
                st.warning(
                    f"No employee with {id_column} '{entered}' was found in this file. "
                    "Enter a whole number that appears in the file."
                )
            else:
                audit(role, "lookup", f"{id_column}={number}")
                row = costed[costed[id_column] == number].iloc[0]
                left, right = st.columns([1, 2], gap="large")
                with left:
                    ui.risk_profile(
                        record["RiskProbability"],
                        record["RiskLevel"],
                        f"Higher than {int(record['RiskPercentile'] * 100)}% of employees. "
                        f"Company average is {record['CompanyAverageRisk']:.1%}.",
                    )
                with right:
                    st.markdown(
                        f"**Department:** {record['Department']}  \n"
                        f"**Job role:** {record['JobRole']}  \n"
                        f"**Overtime:** {record['OverTime']}  \n"
                        f"**Expected loss if the estimate is right:** {money(row['ExpectedLoss'], currency)}"
                        + ("  \n**Key talent:** yes" if row["KeyTalent"] else "")
                    )
                    drivers = [d.strip() for d in str(record["TopRiskDrivers"] or "").split(",") if d.strip()]
                    st.markdown("**Main risk drivers**")
                    if drivers:
                        st.markdown(ui.chips_html([ui.humanize_driver(d) for d in drivers]), unsafe_allow_html=True)
                    else:
                        st.caption("None above average.")
                    actions = suggested_actions(record["TopRiskDrivers"])
                    if actions:
                        st.markdown("**Suggested conversation topics**")
                        for theme, action in actions:
                            st.markdown(f"- **{theme}:** {action}")
                st.caption(
                    "This is a statistical estimate based on patterns in past data, not a "
                    "prediction about this person. Use it to start a supportive "
                    "conversation, never to make decisions about them."
                )

    with tabs["Follow-up log"]:
        st.subheader("Track retention conversations")
        st.caption(
            "Without follow-up there is no way to know whether the tool helps. "
            "Entries are saved to data/action_log.csv. Do not store sensitive personal details in notes."
        )
        with st.form("action_form", clear_on_submit=True):
            who = st.text_input(f"{id_column}")
            status = st.selectbox("Status", STATUS_OPTIONS)
            note = st.text_input("Short note (no sensitive details)", max_chars=140)
            if st.form_submit_button("Save entry", type="primary"):
                if who.strip().isdigit():
                    append_csv_row(
                        ACTION_FILE,
                        ["timestamp", id_column, "status", "note", "logged_by"],
                        [datetime.now().isoformat(timespec="seconds"), who.strip(), status, note, role],
                    )
                    audit(role, "follow_up", f"{id_column}={who.strip()} status={status}")
                    st.success("Saved.")
                else:
                    st.warning("Enter a whole-number employee ID.")
        if ACTION_FILE.exists():
            log_df = pd.read_csv(ACTION_FILE)
            st.dataframe(log_df.sort_values("timestamp", ascending=False), width="stretch", hide_index=True)
            latest = log_df.sort_values("timestamp").groupby(id_column).tail(1)
            st.markdown("**Latest status counts**")
            st.bar_chart(latest["status"].value_counts(), color=ui.HARBOUR)
        else:
            st.info("No entries yet.")

    with tabs["Fairness view"]:
        st.subheader("Do scores differ across groups?")
        st.caption(
            "A first look, not a full fairness audit. Differences can reflect real patterns "
            "in the data or bias in the model. Age, gender and marital status are not model "
            "inputs, but related columns can act as proxies for them."
        )
        views = []
        if "Gender" in filtered.columns:
            views.append(("Gender", filtered["Gender"]))
        if "MaritalStatus" in filtered.columns:
            views.append(("MaritalStatus", filtered["MaritalStatus"]))
        if "Age" in filtered.columns:
            views.append(("AgeBand", pd.cut(filtered["Age"], [0, 29, 39, 49, 120],
                                           labels=["Under 30", "30-39", "40-49", "50+"])))
        if not views:
            st.info("This file has no Gender, MaritalStatus or Age columns.")
        for name, series in views:
            temp = filtered.assign(**{name: series})
            table, hidden = suppress_small_groups(group_summary(temp, name, threshold), min_group)
            st.markdown(f"#### By {name}")
            st.dataframe(
                table,
                width="stretch",
                column_config={
                    "AverageRisk": st.column_config.ProgressColumn(
                        "Average risk", min_value=0.0, max_value=1.0, format="%.2f"
                    ),
                    "FlaggedShare": st.column_config.NumberColumn("Flagged share", format="percent"),
                },
            )
            if len(table) > 1:
                low, high = table["FlaggedShare"].min(), table["FlaggedShare"].max()
                if high > 0 and low / high < 0.8:
                    st.warning(
                        f"Flag rates differ notably across {name} groups "
                        f"(the lowest is {low / high:.0%} of the highest). Investigate before relying on the model."
                    )

ui.footer(
    "Anchor is a prototype built on the synthetic IBM HR Analytics dataset. It is not suitable "
    "for real employee data without proper access control and a lawful basis for processing."
)

"""Look and feel for the dashboard: theme CSS, small HTML components and charts.

No data logic lives here. Anything that comes from an uploaded file is escaped
before it is placed in HTML.
"""
from __future__ import annotations

import re
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

INK = "#0E1B3D"        # deep navy for text
HARBOUR = "#1E4BD8"    # cobalt, the main brand colour
TIDE = "#E7EEFF"       # pale blue tint for banners and the sidebar
RULE = "#CBD6F2"
MUTED = "#4A5A7A"

RISK_ORDER = ["Low", "Medium", "High"]
RISK_COLORS = {"Low": "#12B76A", "Medium": "#F5A524", "High": "#DC2626"}
# Text colour on each risk colour, chosen to keep contrast above 4.5:1
RISK_TEXT = {"Low": INK, "Medium": INK, "High": "#FFFFFF"}

BODY_FONT = "'Public Sans', 'Segoe UI', system-ui, -apple-system, sans-serif"
HEADING_FONT = "'Newsreader', Georgia, 'Times New Roman', serif"

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Public+Sans:wght@400;500;600&display=swap');

html, body, .stApp, [data-testid="stSidebar"] { font-family: __BODY__; }
h1, h2, h3, h4 { font-family: __HEAD__ !important; color: __INK__; letter-spacing: -0.01em; font-weight: 600; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px; }
[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }

[data-testid="stSidebar"] { border-right: 1px solid __RULE__; }
[data-testid="stSidebar"] [data-testid="stExpander"] details {
    background: #FFFFFF; border: 1px solid __RULE__; border-radius: 6px;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary { font-weight: 600; }

button[data-baseweb="tab"] { font-weight: 500; }
button[data-baseweb="tab"][aria-selected="true"] { color: __HARBOUR__; }

.anchor-title {
    background: __HARBOUR__; border-radius: 8px; padding: 1.6rem 2rem 1.7rem 2rem;
    border-bottom: 5px solid __LOW__;
}
.anchor-title h1 { font-size: 2.6rem; margin: 0; padding: 0; line-height: 1.1; color: #FFFFFF !important; }
.anchor-title p { color: #DCE6FF; margin: .45rem 0 0 0; font-size: 1.05rem; max-width: 62ch; }

.anchor-notice {
    margin: 1.1rem 0 1.4rem 0; padding: .65rem 1rem; background: __TIDE__;
    border-left: 3px solid __HARBOUR__; border-radius: 0 6px 6px 0;
    font-size: .92rem; color: __INK__; max-width: 90ch;
}

.anchor-kpis {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 1px; background: __RULE__; border: 1px solid __RULE__; border-radius: 6px;
    overflow: hidden; margin: .3rem 0 1.4rem 0;
}
.anchor-kpi { background: #FFFFFF; padding: 1rem 1.2rem; border-top: 4px solid var(--accent, __HARBOUR__); }
.anchor-kpi .label { font-size: .85rem; color: __MUTED__; }
.anchor-kpi .value { font-family: __HEAD__; font-size: 2.15rem; line-height: 1.15; color: __INK__; font-weight: 600; }
.anchor-kpi .hint { font-size: .8rem; color: __MUTED__; margin-top: .15rem; }

.anchor-badge { display: inline-block; padding: 2px 11px; border-radius: 999px; font-size: .82rem; font-weight: 600; }
.anchor-chip {
    display: inline-block; padding: 3px 9px; margin: 0 6px 6px 0; background: #FFFFFF;
    border: 1px solid __RULE__; border-radius: 4px; font-size: .85rem; color: __INK__;
}

.anchor-profile .big { font-family: __HEAD__; font-size: 3.4rem; line-height: 1; color: __INK__; font-weight: 600; }
.anchor-profile .sub { color: __MUTED__; font-size: .9rem; margin-top: .4rem; }

.anchor-steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 1.6rem; margin: 1.2rem 0 1.6rem 0; }
.anchor-step { border-top: 4px solid __HARBOUR__; padding-top: .7rem; }
.anchor-step .n { font-family: __HEAD__; font-size: 1.6rem; color: __HARBOUR__; line-height: 1; }
.anchor-step .t { font-weight: 600; margin: .35rem 0 .2rem 0; }
.anchor-step .d { color: __MUTED__; font-size: .93rem; }

.anchor-footer { color: __MUTED__; font-size: .82rem; margin-top: 2.5rem; padding-top: .9rem; border-top: 1px solid __RULE__; max-width: 90ch; }
</style>
"""


def inject_theme() -> None:
    css = (
        _CSS.replace("__BODY__", BODY_FONT)
        .replace("__HEAD__", HEADING_FONT)
        .replace("__INK__", INK)
        .replace("__HARBOUR__", HARBOUR)
        .replace("__TIDE__", TIDE)
        .replace("__RULE__", RULE)
        .replace("__MUTED__", MUTED)
        .replace("__LOW__", RISK_COLORS["Low"])
    )
    st.markdown(css, unsafe_allow_html=True)


# ---------- small HTML components ----------

def header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="anchor-title"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def notice(text: str) -> None:
    st.markdown(f'<div class="anchor-notice">{escape(text)}</div>', unsafe_allow_html=True)


def kpi_html(items: list[tuple]) -> str:
    """Each item is (label, value, hint) or (label, value, hint, accent_colour)."""
    cells = []
    for item in items:
        label, value, hint = item[:3]
        accent = item[3] if len(item) > 3 else HARBOUR
        style = f' style="--accent:{escape(accent)}"'
        hint_html = f'<div class="hint">{escape(hint)}</div>' if hint else ""
        cells.append(
            f'<div class="anchor-kpi"{style}><div class="label">{escape(label)}</div>'
            f'<div class="value">{escape(value)}</div>{hint_html}</div>'
        )
    return f'<div class="anchor-kpis">{"".join(cells)}</div>'


def kpi_strip(items: list[tuple]) -> None:
    """A single connected strip of (label, value, hint) figures."""
    st.markdown(kpi_html(items), unsafe_allow_html=True)


def badge_html(level: str) -> str:
    background = RISK_COLORS.get(level, "#888888")
    colour = RISK_TEXT.get(level, "#FFFFFF")
    return (
        f'<span class="anchor-badge" style="background:{background};color:{colour}">'
        f"{escape(str(level))}</span>"
    )


def humanize_driver(name: str) -> str:
    """'JobRole_Laboratory Technician' -> 'Job role: Laboratory Technician'."""
    def words(text: str) -> str:
        spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text).capitalize()
        return spaced.replace("Over time", "Overtime")

    head, separator, tail = name.partition("_")
    if separator:
        return f"{words(head)}: {tail.replace('_', ' ')}"
    return words(name)


def chips_html(values: list[str]) -> str:
    return "".join(f'<span class="anchor-chip">{escape(str(v))}</span>' for v in values)


def risk_profile(probability: float, level: str, caption: str) -> None:
    st.markdown(
        f'<div class="anchor-profile"><div class="big">{probability:.0%}</div>'
        f'<div style="margin-top:.5rem">{badge_html(level)}</div>'
        f'<div class="sub">{escape(caption)}</div></div>',
        unsafe_allow_html=True,
    )


def welcome() -> None:
    steps = [
        ("1", "Add your data", "Upload a CSV with the same columns as the IBM HR dataset, or use the demo file."),
        ("2", "Set who to flag", "Choose a risk threshold and your own cost assumptions in the sidebar."),
        ("3", "Plan conversations", "Review hotspots, the flagged list and suggested topics for each employee."),
    ]
    cells = "".join(
        f'<div class="anchor-step"><div class="n">{n}</div><div class="t">{escape(t)}</div>'
        f'<div class="d">{escape(d)}</div></div>'
        for n, t, d in steps
    )
    st.markdown(f'<div class="anchor-steps">{cells}</div>', unsafe_allow_html=True)


def footer(text: str) -> None:
    st.markdown(f'<div class="anchor-footer">{escape(text)}</div>', unsafe_allow_html=True)


# ---------- charts ----------

CHART_FONT = "Public Sans, Segoe UI, system-ui, -apple-system, Helvetica, Arial, sans-serif"


def _style(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    return (
        chart.configure_view(stroke=None)
        .configure_axis(
            labelFont=CHART_FONT, titleFont=CHART_FONT, labelColor=MUTED,
            titleColor=MUTED, domainColor=RULE, tickColor=RULE, gridColor="#E8EEF2",
        )
        .configure_legend(labelFont=CHART_FONT, labelColor=INK, symbolType="square")
        .configure_text(font=CHART_FONT)
    )


def risk_mix_chart(counts: pd.Series) -> alt.TopLevelMixin:
    """One horizontal bar split into Low, Medium and High with the counts inside."""
    values = [int(counts.get(level, 0)) for level in RISK_ORDER]
    total = max(sum(values), 1)
    data = pd.DataFrame({"Segment": RISK_ORDER, "Employees": values, "Order": [0, 1, 2]})
    data["Mid"] = data["Employees"].cumsum() - data["Employees"] / 2
    domain = alt.Scale(domain=[0, total], nice=False)
    colour = alt.Color(
        "Segment:N",
        scale=alt.Scale(domain=RISK_ORDER, range=[RISK_COLORS[level] for level in RISK_ORDER]),
        legend=alt.Legend(orient="bottom", title=None, direction="horizontal"),
    )
    bars = alt.Chart(data).mark_bar(height=36).encode(
        x=alt.X("Employees:Q", stack="zero", axis=None, scale=domain),
        color=colour,
        order=alt.Order("Order:Q"),
        tooltip=["Segment:N", "Employees:Q"],
    )
    labels = (
        alt.Chart(data[data["Employees"] > 0])
        .mark_text(fontWeight="bold", fontSize=13)
        .encode(
            x=alt.X("Mid:Q", axis=None, scale=domain),
            text=alt.Text("Employees:Q"),
            color=alt.condition(alt.datum.Segment == "High", alt.value("#FFFFFF"), alt.value(INK)),
        )
    )
    return _style((bars + labels).properties(height=75))


def hotspot_chart(
    table: pd.DataFrame,
    company_average: float,
    medium: float = 0.20,
    high: float = 0.50,
) -> alt.TopLevelMixin:
    """Horizontal bars of average risk per group, with a dashed company-average line."""
    data = table.rename_axis("Group").reset_index()
    upper = max(0.6, float(data["AverageRisk"].max()) * 1.15)
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=2, size=18).encode(
        y=alt.Y("Group:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240)),
        x=alt.X(
            "AverageRisk:Q", title="Average estimated risk",
            axis=alt.Axis(format="%", tickCount=6), scale=alt.Scale(domain=[0, upper], nice=False),
        ),
        color=alt.Color(
            "AverageRisk:Q", legend=None,
            scale=alt.Scale(
                type="threshold",
                domain=[medium, high],
                range=[RISK_COLORS["Low"], RISK_COLORS["Medium"], RISK_COLORS["High"]],
            ),
        ),
        tooltip=[
            alt.Tooltip("Group:N"),
            alt.Tooltip("Employees:Q"),
            alt.Tooltip("AverageRisk:Q", format=".1%", title="Average risk"),
            alt.Tooltip("FlaggedShare:Q", format=".0%", title="Flagged share"),
        ],
    )
    values = bars.mark_text(align="left", dx=5, fontSize=12).encode(
        text=alt.Text("AverageRisk:Q", format=".0%"), color=alt.value(INK)
    )
    reference = pd.DataFrame(
        {"x": [company_average], "label": [f"Average {company_average:.0%}"]}
    )
    rule = alt.Chart(reference).mark_rule(color=INK, strokeDash=[5, 4]).encode(x="x:Q")
    rule_label = (
        alt.Chart(reference)
        .mark_text(align="left", baseline="bottom", dx=4, dy=-2, fontSize=11, color=MUTED)
        .encode(x="x:Q", y=alt.value(0), text="label:N")
    )
    height = max(110, 30 * len(data) + 40)
    return _style((bars + values + rule + rule_label).properties(height=height))

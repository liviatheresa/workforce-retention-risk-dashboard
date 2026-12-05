import pandas as pd

from src import ui


def test_humanize_driver_formats_encoded_and_numeric_names():
    assert ui.humanize_driver("OverTime_Yes") == "Overtime: Yes"
    assert ui.humanize_driver("JobRole_Laboratory Technician") == "Job role: Laboratory Technician"
    assert ui.humanize_driver("TotalWorkingYears") == "Total working years"


def test_html_components_escape_uploaded_text():
    html = ui.kpi_html([("<b>Label</b>", "1", "x<script>")])
    assert "<script>" not in html and "&lt;b&gt;" in html
    assert "<script>" not in ui.chips_html(["<script>alert(1)</script>"])
    assert "<script>" not in ui.badge_html("<script>")


def _luminance(hex_colour: str) -> float:
    channels = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(a: str, b: str) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_risk_badges_keep_readable_contrast():
    for level in ui.RISK_ORDER:
        assert _contrast(ui.RISK_COLORS[level], ui.RISK_TEXT[level]) >= 4.5, level


def test_kpi_accent_is_optional_and_escaped():
    assert "--accent:#1E4BD8" in ui.kpi_html([("a", "1", "")])
    assert "--accent:#DC2626" in ui.kpi_html([("a", "1", "", "#DC2626")])
    assert "<script>" not in ui.kpi_html([("a", "1", "", "<script>")])


def test_charts_build_valid_specs():
    counts = pd.Series({"Low": 10, "Medium": 4, "High": 2})
    assert ui.risk_mix_chart(counts).to_dict()
    table = pd.DataFrame(
        {"Employees": [5, 8], "AverageRisk": [0.3, 0.1], "FlaggedShare": [0.4, 0.0]},
        index=pd.Index(["A", "B"], name="JobRole"),
    )
    assert ui.hotspot_chart(table, 0.2).to_dict()


def test_risk_mix_handles_no_employees():
    assert ui.risk_mix_chart(pd.Series({"Low": 0, "Medium": 0, "High": 0})).to_dict()

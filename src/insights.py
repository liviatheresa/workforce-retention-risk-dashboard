"""HR-facing insight helpers: cost of attrition, suggested actions, privacy suppression.

Pure pandas functions with no Streamlit or model code, so they are easy to test.
All cost figures are assumption-driven estimates, not facts about any company.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# keyword found in a risk-driver name (lower case) -> (theme, suggested action)
PLAYBOOK: dict[str, tuple[str, str]] = {
    "overtime": ("Workload", "Review workload and overtime hours and agree a realistic plan with the manager."),
    "businesstravel": ("Travel", "Check whether the travel frequency is necessary; offer rotation or remote options."),
    "yearssincelastpromotion": ("Career growth", "Hold a career conversation about the promotion path and a development plan."),
    "yearsincurrentrole": ("Career growth", "Discuss a role change, stretch project or lateral move."),
    "yearsatcompany": ("Retention stage", "Run a stay interview; check onboarding and early-tenure support."),
    "totalworkingyears": ("Career growth", "Discuss long-term career goals and development options."),
    "monthlyincome": ("Pay", "Compare pay with the role's band and the market; consider a pay review."),
    "percentsalaryhike": ("Pay", "Review the last increase against peers in the same role."),
    "stockoptionlevel": ("Pay", "Review the total rewards package, including equity or benefits."),
    "jobsatisfaction": ("Job fit", "Ask what would make the role more satisfying; explore task changes."),
    "environmentsatisfaction": ("Work environment", "Look into team and workplace conditions with the employee."),
    "worklifebalance": ("Work-life balance", "Discuss flexibility, leave and scheduling options."),
    "relationshipsatisfaction": ("Team relations", "Check team dynamics and the manager relationship."),
    "yearswithcurrmanager": ("Manager relationship", "Hold a skip-level or manager check-in."),
    "jobinvolvement": ("Engagement", "Explore ownership, recognition and project involvement."),
    "distancefromhome": ("Commute", "Offer hybrid or remote days, or a location option."),
    "trainingtimeslastyear": ("Development", "Offer training and learning opportunities."),
    "joblevel": ("Career growth", "Discuss the next level and what is needed to reach it."),
    "jobrole": ("Role", "Review the role design and growth options for this job family."),
    "department": ("Team", "Review team-level conditions with the department head."),
}


def suggested_actions(drivers: str | None, max_items: int = 3) -> list[tuple[str, str]]:
    """Map a 'TopRiskDrivers' text to up to max_items (theme, action) pairs."""
    if not isinstance(drivers, str) or not drivers.strip():
        return []
    text = drivers.lower().replace("_", "").replace(" ", "")
    seen: set[str] = set()
    found: list[tuple[str, str]] = []
    for keyword, (theme, action) in PLAYBOOK.items():
        if keyword in text and theme not in seen:
            seen.add(theme)
            found.append((theme, action))
        if len(found) == max_items:
            break
    return found


def action_themes(drivers: str | None) -> str:
    return "; ".join(theme for theme, _ in suggested_actions(drivers))


def add_cost_columns(
    scored: pd.DataFrame,
    cost_multiplier: float = 0.5,
    fallback_annual_pay: float = 50_000.0,
    key_talent_weight: float = 1.5,
    key_talent_rating: int = 4,
) -> pd.DataFrame:
    """Add ReplacementCost, ExpectedLoss, KeyTalent and PriorityScore columns.

    ReplacementCost = annual pay x cost_multiplier (a user assumption).
    ExpectedLoss    = risk probability x ReplacementCost.
    PriorityScore   = ExpectedLoss, raised for high performers (regretted loss).
    """
    if cost_multiplier < 0:
        raise ValueError("cost_multiplier must not be negative")
    out = scored.copy()
    if "MonthlyIncome" in out.columns:
        annual = pd.to_numeric(out["MonthlyIncome"], errors="coerce") * 12
        annual = annual.fillna(fallback_annual_pay)
    else:
        annual = pd.Series(fallback_annual_pay, index=out.index, dtype=float)
    out["ReplacementCost"] = annual * cost_multiplier
    out["ExpectedLoss"] = out["RiskProbability"] * out["ReplacementCost"]
    if "PerformanceRating" in out.columns:
        rating = pd.to_numeric(out["PerformanceRating"], errors="coerce")
        out["KeyTalent"] = rating >= key_talent_rating
    else:
        out["KeyTalent"] = False
    weight = np.where(out["KeyTalent"], key_talent_weight, 1.0)
    out["PriorityScore"] = out["ExpectedLoss"] * weight
    out["ActionThemes"] = out["TopRiskDrivers"].map(action_themes) if "TopRiskDrivers" in out.columns else ""
    return out


def suppress_small_groups(table: pd.DataFrame, min_size: int = 5, size_column: str = "Employees"):
    """Drop groups smaller than min_size so small teams cannot be singled out.

    Returns (visible_table, number_of_hidden_groups).
    """
    keep = table[size_column] >= min_size
    return table[keep], int((~keep).sum())


def group_summary(df: pd.DataFrame, column: str, threshold: float) -> pd.DataFrame:
    """Employees, average risk and share flagged at the threshold, per group."""
    grouped = df.groupby(column, observed=True)
    table = grouped.agg(
        Employees=("RiskProbability", "size"),
        AverageRisk=("RiskProbability", "mean"),
        FlaggedShare=("RiskProbability", lambda s: float((s >= threshold).mean())),
    )
    return table.round(3).sort_values("AverageRisk", ascending=False)

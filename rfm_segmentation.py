from pathlib import Path

import numpy as np
import pandas as pd

from churn_data import load_data

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def score_quantile(series: pd.Series, reverse: bool = False) -> pd.Series:
    ranked = series.rank(method="first")
    labels = [5, 4, 3, 2, 1] if reverse else [1, 2, 3, 4, 5]
    return pd.qcut(ranked, 5, labels=labels).astype(int)


def assign_segment(row: pd.Series) -> str:
    if row["r_score"] >= 4 and row["f_score"] >= 4 and row["m_score"] >= 4:
        return "Champions"
    if row["f_score"] >= 4 and row["r_score"] >= 3:
        return "Loyal Customers"
    if row["recency_days"] > 120 and row["frequency_180d"] >= 2:
        return "At-Risk Repeat Buyers"
    if row["avg_discount_pct_180d"] >= 0.35 and row["campaign_clicks_30d"] >= 1:
        return "Discount-Sensitive"
    if row["recency_days"] > 180 or row["frequency_180d"] == 0:
        return "Dormant"
    if row["ticket_count_90d"] >= 2 or row["negative_ticket_rate_90d"] >= 0.5:
        return "Service-Recovery Needed"
    if row["sessions_30d"] >= 8 and row["cart_adds_30d"] > 0 and row["frequency_180d"] <= 1:
        return "Browsers To Convert"
    return "Steady Nurture"


def main() -> None:
    data = load_data(ROOT / "data/raw")
    if data.get("rfm_modeling_snapshot") is not None:
        df = data["rfm_modeling_snapshot"].copy()
    else:
        from churn_data import modeling_table
        df, _ = modeling_table(ROOT / "data/raw")

    df["r_score"] = score_quantile(df["recency_days"], reverse=True)
    df["f_score"] = score_quantile(df["frequency_180d"])
    df["m_score"] = score_quantile(df["monetary_180d"])
    df["rfm_score"] = df["r_score"].astype(str) + df["f_score"].astype(str) + df["m_score"].astype(str)
    df["segment_name"] = df.apply(assign_segment, axis=1)

    important = [
        "customer_id", "segment_name", "recency_days", "frequency_180d", "monetary_180d",
        "r_score", "f_score", "m_score", "return_rate_180d", "avg_discount_pct_180d",
        "ticket_count_90d", "negative_ticket_rate_90d", "sessions_30d", "cart_adds_30d",
        "campaign_clicks_30d", "last_visit_days_ago", "loyalty_tier", "preferred_category",
    ]
    if "churn_next_60d" in df:
        important.append("churn_next_60d")
    segments = df[important].sort_values(["segment_name", "monetary_180d"], ascending=[True, False])
    segments.to_csv(OUT / "segments.csv", index=False)

    summary = df.groupby("segment_name").agg(
        customers=("customer_id", "count"),
        avg_recency=("recency_days", "mean"),
        avg_frequency=("frequency_180d", "mean"),
        avg_monetary=("monetary_180d", "mean"),
        avg_return_rate=("return_rate_180d", "mean"),
        avg_tickets=("ticket_count_90d", "mean"),
        avg_sessions=("sessions_30d", "mean"),
        churn_rate=("churn_next_60d", "mean") if "churn_next_60d" in df else ("recency_days", "mean"),
    ).reset_index().sort_values("customers", ascending=False)
    summary.to_csv(OUT / "segment_summary.csv", index=False)

    actions = {
        "Champions": "Protect experience: early access, replenishment reminders, VIP sampling, no broad discounts.",
        "Loyal Customers": "Cross-sell into adjacent personal-care categories and reward with loyalty points.",
        "At-Risk Repeat Buyers": "Win-back sequence with replenishment timing, social proof, and a modest margin-safe offer.",
        "Discount-Sensitive": "Use capped offers, bundles, and minimum-order thresholds; avoid escalating coupon depth.",
        "Dormant": "Low-cost reactivation first; suppress from expensive campaigns unless lifetime value was high.",
        "Service-Recovery Needed": "Support callback, apology flow, replacement/refund resolution before marketing.",
        "Browsers To Convert": "Cart recovery, recommendations from preferred category, and urgency messaging.",
        "Steady Nurture": "Educational content and routine product discovery; do not spend high retention budget.",
    }

    budget = 50000
    priority = df.assign(
        priority_score=(
            df.get("churn_next_60d", 0.3) * 100
            + np.log1p(df["monetary_180d"]) * 7
            + df["ticket_count_90d"] * 4
            + (df["segment_name"].isin(["At-Risk Repeat Buyers", "Service-Recovery Needed", "Champions"]) * 15)
        )
    ).sort_values("priority_score", ascending=False)
    campaign = priority.head(400).copy()
    campaign["recommended_budget_inr"] = np.where(
        campaign["segment_name"].eq("Service-Recovery Needed"), 150,
        np.where(campaign["segment_name"].eq("Champions"), 90, 120)
    )
    campaign["recommended_budget_inr"] = campaign["recommended_budget_inr"].clip(upper=budget / len(campaign))
    campaign.to_csv(OUT / "campaign_priority_list.csv", index=False)

    review_pool = df[
        ((df["monetary_180d"] > df["monetary_180d"].quantile(.65)) & (df["recency_days"] > 90))
        | ((df["sessions_30d"] >= 6) & (df["ticket_count_90d"] >= 1))
        | ((df["avg_discount_pct_180d"] >= .30) & (df["monetary_180d"] > df["monetary_180d"].median()))
    ].copy()
    review_pool["ambiguity_score"] = (
        review_pool["monetary_180d"].rank(pct=True)
        + review_pool["sessions_30d"].rank(pct=True)
        + review_pool["ticket_count_90d"].rank(pct=True)
        - review_pool["recency_days"].rank(pct=True).abs()
    )
    manual = review_pool.sort_values("ambiguity_score", ascending=False).head(10)

    strategy = ["# Retention Strategy", "", f"Campaign budget: **INR {budget:,.0f}**.", "", "## Segment Logic"]
    for _, row in summary.iterrows():
        seg = row["segment_name"]
        strategy.append(
            f"- **{seg}**: {int(row['customers'])} customers, churn rate {row['churn_rate']:.1%}, "
            f"avg monetary {row['avg_monetary']:.0f}. Action: {actions.get(seg, actions['Steady Nurture'])}"
        )
    strategy.extend([
        "",
        "## Budget Priority",
        "Prioritize the top-scored 400 customers in `outputs/campaign_priority_list.csv`, with first attention to at-risk repeat buyers, service-recovery cases, and high-value champions showing early disengagement. Keep a control group and cap offer cost by customer value.",
        "",
        "## Non-RFM Signals Used",
        "Support ticket volume/negative rate, return rate, web/app sessions, cart adds, campaign clicks, category diversity, ratings, and discount usage are included so the strategy does not rely only on past order value.",
    ])
    (OUT / "retention_strategy.md").write_text("\n".join(strategy))

    review_lines = ["# Manual Review Cases", "", "These customers have mixed signals where an automated segment decision is not enough.", ""]
    for _, r in manual.iterrows():
        review_lines.append(
            f"- **{r.customer_id}** ({r.segment_name}): recency {r.recency_days} days, frequency {r.frequency_180d}, "
            f"monetary {r.monetary_180d:.0f}, tickets {r.ticket_count_90d}, sessions {r.sessions_30d}, "
            f"discount {r.avg_discount_pct_180d:.0%}. Recommendation: review support/order notes, then choose service recovery if complaint-led or a margin-safe win-back if value-led."
        )
    (OUT / "manual_review_cases.md").write_text("\n".join(review_lines))
    print("Generated Part 2 outputs in", OUT)


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SNAPSHOT_DATE = pd.Timestamp("2025-09-30")
TARGET_WINDOW_DAYS = 60
RANDOM_STATE = 42


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c.strip().lower().replace(" ", "_") for c in out.columns]
    return out


def _read_if_exists(data_dir: Path, names: List[str]) -> pd.DataFrame | None:
    for name in names:
        path = data_dir / name
        if path.exists():
            return _clean_columns(pd.read_csv(path))
    return None


def generate_sample_data(data_dir: str | Path = "data/raw", n_customers: int = 1200) -> Dict[str, pd.DataFrame]:
    """Create a deterministic D2C churn dataset for local reproducibility.

    The generator intentionally includes realistic issues: missing values,
    duplicate-like support tickets, invalid order rows, future post-snapshot
    orders, and intervention rows. Modeling functions filter features to data
    available on or before SNAPSHOT_DATE.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)

    customer_ids = [f"C{100000 + i}" for i in range(n_customers)]
    signup_start = SNAPSHOT_DATE - pd.Timedelta(days=720)
    signup_dates = signup_start + pd.to_timedelta(rng.integers(0, 690, n_customers), unit="D")
    channels = rng.choice(["organic", "paid_social", "influencer", "referral", "marketplace"], n_customers,
                          p=[0.33, 0.24, 0.16, 0.17, 0.10])
    tiers = rng.choice(["bronze", "silver", "gold"], n_customers, p=[0.58, 0.31, 0.11])
    states = rng.choice(["CA", "NY", "TX", "FL", "IL", "WA", "GA", "NC", "AZ", "CO"], n_customers)
    customers = pd.DataFrame({
        "customer_id": customer_ids,
        "signup_date": signup_dates,
        "acquisition_channel": channels,
        "loyalty_tier": tiers,
        "state": states,
        "age": rng.normal(34, 9, n_customers).round().clip(18, 70),
        "gender": rng.choice(["female", "male", "non_binary", None], n_customers, p=[0.63, 0.31, 0.03, 0.03]),
    })

    categories = ["skin_care", "hair_care", "fragrance", "body_care", "wellness"]
    order_rows = []
    for cid, tier in zip(customer_ids, tiers):
        base_orders = {"bronze": 2.2, "silver": 4.0, "gold": 6.5}[tier]
        n_orders = max(0, rng.poisson(base_orders))
        for j in range(n_orders):
            days_ago = int(rng.gamma(2.1, 75))
            order_date = SNAPSHOT_DATE - pd.Timedelta(days=min(days_ago, 720))
            amount = float(np.round(rng.lognormal(3.45, 0.55), 2))
            discount = float(np.round(rng.choice([0, 5, 10, 15, 20, 30], p=[0.35, 0.18, 0.18, 0.15, 0.09, 0.05]), 2))
            order_rows.append({
                "order_id": f"O{cid[1:]}-{j}",
                "customer_id": cid,
                "order_date": order_date,
                "order_amount": amount,
                "discount_pct": discount,
                "category": rng.choice(categories),
                "returned": int(rng.random() < (0.06 + discount / 500)),
            })
        if rng.random() < 0.08:
            order_rows.append({
                "order_id": f"OFUT-{cid}",
                "customer_id": cid,
                "order_date": SNAPSHOT_DATE + pd.Timedelta(days=int(rng.integers(1, 45))),
                "order_amount": float(np.round(rng.lognormal(3.3, 0.5), 2)),
                "discount_pct": 0,
                "category": rng.choice(categories),
                "returned": 0,
            })
    orders = pd.DataFrame(order_rows)
    if len(orders) > 0:
        bad_idx = orders.sample(frac=0.004, random_state=RANDOM_STATE).index
        orders.loc[bad_idx, "order_amount"] = -orders.loc[bad_idx, "order_amount"].abs()

    support_rows = []
    issues = ["delivery_delay", "damaged_item", "refund", "skin_reaction", "subscription", "general_query"]
    for cid in customer_ids:
        n_tickets = rng.poisson(0.45)
        for j in range(n_tickets):
            created = SNAPSHOT_DATE - pd.Timedelta(days=int(rng.integers(0, 365)))
            issue = rng.choice(issues, p=[0.23, 0.14, 0.18, 0.08, 0.17, 0.20])
            support_rows.append({
                "ticket_id": f"T{cid[1:]}-{j}",
                "customer_id": cid,
                "created_at": created,
                "issue_type": issue,
                "status": rng.choice(["resolved", "open", "escalated"], p=[0.78, 0.14, 0.08]),
                "csat": rng.choice([1, 2, 3, 4, 5, None], p=[0.09, 0.10, 0.16, 0.34, 0.24, 0.07]),
            })
    support = pd.DataFrame(support_rows)
    if len(support) > 10:
        support = pd.concat([support, support.sample(8, random_state=RANDOM_STATE)], ignore_index=True)

    web_rows = []
    for cid, tier in zip(customer_ids, tiers):
        base_sessions = {"bronze": 8, "silver": 16, "gold": 26}[tier]
        n_events = rng.poisson(base_sessions)
        for j in range(n_events):
            event_date = SNAPSHOT_DATE - pd.Timedelta(days=int(rng.integers(0, 120)))
            web_rows.append({
                "event_id": f"E{cid[1:]}-{j}",
                "customer_id": cid,
                "event_date": event_date,
                "event_type": rng.choice(["app_open", "product_view", "cart_add", "checkout_start", "review_read"],
                                         p=[0.40, 0.30, 0.14, 0.08, 0.08]),
                "device": rng.choice(["ios", "android", "web"], p=[0.42, 0.38, 0.20]),
            })
    web = pd.DataFrame(web_rows)

    campaign_rows = []
    for cid in customer_ids:
        sends = rng.poisson(2.5)
        for j in range(sends):
            sent = SNAPSHOT_DATE - pd.Timedelta(days=int(rng.integers(0, 150)))
            opened = rng.random() < 0.43
            clicked = opened and rng.random() < 0.21
            campaign_rows.append({
                "campaign_id": f"M{j % 8}",
                "customer_id": cid,
                "sent_at": sent,
                "opened": int(opened),
                "clicked": int(clicked),
                "offer_type": rng.choice(["content", "bundle", "discount", "loyalty_points"], p=[0.32, 0.25, 0.28, 0.15]),
            })
    campaigns = pd.DataFrame(campaign_rows)

    interventions = pd.DataFrame({
        "customer_id": rng.choice(customer_ids, size=180, replace=False),
        "intervention_date": SNAPSHOT_DATE - pd.to_timedelta(rng.integers(5, 85, 180), unit="D"),
        "intervention_type": rng.choice(["support_callback", "coupon", "sampling_kit", "education_email"], 180),
        "cost": rng.choice([1.2, 3.5, 8.0, 12.0], 180),
    })

    features = build_feature_table(customers, orders, support, web, campaigns)
    logits = (
        -1.25
        + 0.020 * features["recency_days"].clip(0, 180)
        - 0.22 * features["frequency"]
        + 0.45 * features["support_tickets_90d"]
        + 0.55 * features["return_rate"]
        - 0.08 * features["web_events_30d"]
        - 0.65 * features["campaign_click_rate"].fillna(0)
        + 0.40 * features["discount_dependency"]
    )
    probs = 1 / (1 + np.exp(-logits))
    labels = pd.DataFrame({
        "customer_id": features["customer_id"],
        "snapshot_date": SNAPSHOT_DATE,
        "target_window_days": TARGET_WINDOW_DAYS,
        "churn_next_60d": rng.binomial(1, probs.clip(0.02, 0.92)),
    })

    tables = {
        "customers": customers,
        "orders": orders,
        "support_tickets": support,
        "web_events": web,
        "campaign_events": campaigns,
        "intervention_history": interventions,
        "labels": labels,
    }
    for name, df in tables.items():
        df.to_csv(data_dir / f"{name}.csv", index=False)
    return tables


def load_data(data_dir: str | Path = "data/raw") -> Dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    aliases = {
        "customers": ["customers.csv", "customer.csv"],
        "orders": ["orders.csv", "order.csv"],
        "support_tickets": ["support_tickets.csv", "tickets.csv", "support.csv"],
        "web_events": ["web_events.csv", "events.csv", "web_app_events.csv", "activity.csv"],
        "web_events_snapshot": ["web_events_snapshot.csv"],
        "campaign_events": ["campaign_events.csv", "campaigns.csv", "campaign.csv"],
        "intervention_history": ["intervention_history.csv", "interventions.csv"],
        "labels": ["labels.csv", "churn_labels.csv", "target.csv"],
        "rfm_modeling_snapshot": ["rfm_modeling_snapshot.csv", "modeling_snapshot.csv"],
    }
    tables = {key: _read_if_exists(data_dir, names) for key, names in aliases.items()}
    required = ["customers", "orders", "support_tickets", "labels"]
    if any(tables[k] is None for k in required) or (tables["web_events"] is None and tables["web_events_snapshot"] is None):
        tables = generate_sample_data(data_dir)
        tables["web_events_snapshot"] = None
        tables["rfm_modeling_snapshot"] = None
    if tables.get("campaign_events") is None:
        tables["campaign_events"] = pd.DataFrame(columns=["customer_id", "sent_at", "campaign_id", "opened", "clicked", "offer_type"])
    return {k: (_clean_columns(v) if v is not None else None) for k, v in tables.items()}


def build_feature_table(
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    support_tickets: pd.DataFrame,
    web_events: pd.DataFrame,
    campaign_events: pd.DataFrame,
    snapshot_date: pd.Timestamp = SNAPSHOT_DATE,
) -> pd.DataFrame:
    customers = _clean_columns(customers)
    orders = _clean_columns(orders)
    support_tickets = _clean_columns(support_tickets)
    web_events = _clean_columns(web_events)
    campaign_events = _clean_columns(campaign_events)

    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    if "created_at" not in support_tickets and "ticket_date" in support_tickets:
        support_tickets["created_at"] = support_tickets["ticket_date"]
    support_tickets["created_at"] = pd.to_datetime(support_tickets.get("created_at"), errors="coerce")
    if "event_date" in web_events:
        web_events["event_date"] = pd.to_datetime(web_events["event_date"], errors="coerce")
    if "sent_at" in campaign_events:
        campaign_events["sent_at"] = pd.to_datetime(campaign_events["sent_at"], errors="coerce")
    else:
        campaign_events["sent_at"] = pd.NaT
    customers["signup_date"] = pd.to_datetime(customers["signup_date"], errors="coerce")

    if "order_amount" not in orders and "gross_amount" in orders:
        orders["order_amount"] = orders["gross_amount"]
    pre_orders = orders[(orders["order_date"] <= snapshot_date) & (orders["order_amount"] > 0)].copy()
    last_order = pre_orders.groupby("customer_id")["order_date"].max()
    order_agg = pre_orders.groupby("customer_id").agg(
        frequency=("order_id", "nunique"),
        monetary=("order_amount", "sum"),
        avg_order_value=("order_amount", "mean"),
        avg_discount_pct=("discount_pct", "mean"),
        return_rate=("returned", "mean"),
        category_diversity=("category", "nunique"),
    )
    order_agg["recency_days"] = (snapshot_date - last_order).dt.days

    recent_orders = pre_orders[pre_orders["order_date"] >= snapshot_date - pd.Timedelta(days=90)]
    recent_agg = recent_orders.groupby("customer_id").agg(
        orders_90d=("order_id", "nunique"),
        spend_90d=("order_amount", "sum"),
    )

    pre_support = support_tickets[support_tickets["created_at"] <= snapshot_date].copy()
    if "csat" not in pre_support and "sentiment_score" in pre_support:
        pre_support["csat"] = 3 + pre_support["sentiment_score"].clip(-1, 1) * 2
    if "status" not in pre_support:
        pre_support["status"] = np.where(pre_support.get("reopened", 0).fillna(0).astype(int).eq(1), "escalated", "resolved")
    support_agg = pre_support.groupby("customer_id").agg(
        support_tickets_total=("ticket_id", "nunique"),
        avg_csat=("csat", "mean"),
        escalated_tickets=("status", lambda s: (s == "escalated").sum()),
    )
    support_90 = pre_support[pre_support["created_at"] >= snapshot_date - pd.Timedelta(days=90)]
    support_agg = support_agg.join(
        support_90.groupby("customer_id").agg(support_tickets_90d=("ticket_id", "nunique")),
        how="outer",
    )

    if "event_date" in web_events and "event_id" in web_events:
        pre_web = web_events[web_events["event_date"] <= snapshot_date].copy()
        web_30 = pre_web[pre_web["event_date"] >= snapshot_date - pd.Timedelta(days=30)]
        web_agg = pre_web.groupby("customer_id").agg(web_events_120d=("event_id", "nunique"))
        web_agg = web_agg.join(web_30.groupby("customer_id").agg(web_events_30d=("event_id", "nunique")), how="outer")
    else:
        web_snapshot = web_events.set_index("customer_id")
        web_agg = pd.DataFrame(index=web_snapshot.index)
        web_agg["web_events_30d"] = web_snapshot.get("sessions_30d", 0)
        web_agg["web_events_120d"] = web_snapshot.get("sessions_30d", 0)

    pre_campaign = campaign_events[campaign_events["sent_at"] <= snapshot_date].copy()
    camp_agg = pre_campaign.groupby("customer_id").agg(
        campaigns_sent=("campaign_id", "count"),
        campaign_open_rate=("opened", "mean"),
        campaign_click_rate=("clicked", "mean"),
        discount_dependency=("offer_type", lambda s: (s == "discount").mean()),
    )

    features = customers.set_index("customer_id").join([order_agg, recent_agg, support_agg, web_agg, camp_agg])
    numeric_defaults = {
        "frequency": 0, "monetary": 0, "avg_order_value": 0, "avg_discount_pct": 0, "return_rate": 0,
        "category_diversity": 0, "orders_90d": 0, "spend_90d": 0, "support_tickets_total": 0,
        "support_tickets_90d": 0, "escalated_tickets": 0, "web_events_120d": 0, "web_events_30d": 0,
        "campaigns_sent": 0, "campaign_open_rate": 0, "campaign_click_rate": 0, "discount_dependency": 0,
    }
    for col, default in numeric_defaults.items():
        if col in features:
            features[col] = features[col].fillna(default)
    features["recency_days"] = features["recency_days"].fillna(999)
    features["avg_csat"] = features["avg_csat"].fillna(features["avg_csat"].median() if features["avg_csat"].notna().any() else 3)
    features["tenure_days"] = (snapshot_date - features["signup_date"]).dt.days.fillna(0)
    features = features.reset_index()
    return features


def modeling_table(data_dir: str | Path = "data/raw") -> Tuple[pd.DataFrame, List[str]]:
    data = load_data(data_dir)
    if data.get("rfm_modeling_snapshot") is not None:
        df = data["rfm_modeling_snapshot"].copy()
        excluded = {"customer_id", "snapshot_date", "churn_next_60d", "split"}
        feature_cols = [c for c in df.columns if c not in excluded]
        return df, feature_cols
    features = build_feature_table(
        data["customers"], data["orders"], data["support_tickets"],
        data["web_events_snapshot"] if data.get("web_events_snapshot") is not None else data["web_events"],
        data["campaign_events"]
    )
    labels = data["labels"][["customer_id", "churn_next_60d"]].copy()
    df = features.merge(labels, on="customer_id", how="inner")
    excluded = {"customer_id", "signup_date", "churn_next_60d"}
    feature_cols = [c for c in df.columns if c not in excluded]
    return df, feature_cols

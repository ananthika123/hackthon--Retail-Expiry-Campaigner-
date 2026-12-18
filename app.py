"""app.py - Clean, simplified Streamlit application for Retail Expiry Campaigner."""

import html
import pandas as pd
import streamlit as st

from agent import enrich_inventory_with_expiry, run_campaign_agent
from data_handler import (
    datasets_ready,
    get_active_dataset_id,
    list_saved_datasets,
    load_data,
    save_uploaded_datasets,
    switch_active_dataset,
    update_campaign_status,
    validate_and_prepare_customer_csv,
    validate_and_prepare_inventory_csv
)

# Set browser tab title and wide layout with collapsed sidebar.
st.set_page_config(
    page_title="Retail Expiry Campaigner",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)


def apply_green_white_theme():
    """Apply clean green-and-white CSS styling with consistent card spacing."""
    st.markdown(
        """
        <style>
        .stApp { background-color: #f4f6f5; color: #1e293b; }
        [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
        .block-container { padding-top: 4.25rem !important; padding-bottom: 2rem; max-width: 1280px; }
        .header-banner {
            background: linear-gradient(90deg, #15803d, #16a34a);
            color: white; padding: 1.15rem 1.5rem;
            border-radius: 12px; margin-bottom: 1.2rem;
        }
        .header-banner h1 { color: white; margin: 0; font-size: 1.65rem; }
        .header-banner p { color: #dcfce7; margin: 0.3rem 0 0; }
        div[data-testid="stMetric"] {
            background: #ffffff; border: 1px solid #e2e8f0;
            border-left: 4px solid #16a34a; padding: 0.85rem 1rem;
            border-radius: 10px; min-height: 108px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        div[data-testid="stMetricLabel"] p, div[data-testid="stMetricValue"] div {
            color: #1e293b !important;
        }
        .stButton > button[kind="primary"] {
            background-color: #15803d; border-color: #15803d; color: white; font-weight: 600;
        }
        .stButton > button[kind="secondary"] {
            background-color: #ffffff; border-color: #bbf7d0; color: #166534; font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True
    )


def render_banner(title, subtitle):
    """Display the green page header banner."""
    st.markdown(
        f"<div class='header-banner'><h1>{html.escape(title)}</h1>"
        f"<p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True
    )


def compute_campaign_metrics(history_df):
    """Calculate campaign counts and estimated vs. actual (Redeemed) revenue and profit."""
    if history_df is None or history_df.empty:
        return {
            "total": 0, "active": 0,
            "revenue": 0.0, "profit": 0.0,
            "actual_revenue": 0.0, "actual_profit": 0.0,
        }

    statuses = history_df["status"].astype(str).str.strip()
    active = history_df[statuses != "Cancelled"]
    redeemed = history_df[statuses == "Redeemed"]

    est_rev = pd.to_numeric(active["estimated_revenue"], errors="coerce").fillna(0.0).sum()
    est_prof = pd.to_numeric(active["expected_profit"], errors="coerce").fillna(0.0).sum()
    act_rev = pd.to_numeric(redeemed["estimated_revenue"], errors="coerce").fillna(0.0).sum()
    act_prof = pd.to_numeric(redeemed["expected_profit"], errors="coerce").fillna(0.0).sum()

    return {
        "total": int(len(history_df)),
        "active": int(len(active)),
        "revenue": round(float(est_rev), 2),
        "profit": round(float(est_prof), 2),
        "actual_revenue": round(float(act_rev), 2),
        "actual_profit": round(float(act_prof), 2),
    }


def add_offer_display_column(df):
    """Format discount percentage or bonus loyalty points into one readable Offer column."""
    out = df.copy()
    if "bonus_points" not in out.columns:
        out["bonus_points"] = 0

    def _fmt(row):
        disc = int(round(float(row.get("discount_percentage", 0) or 0)))
        pts = int(round(float(row.get("bonus_points", 0) or 0)))
        if disc > 0:
            return f"{disc}% off"
        if pts > 0:
            return f"{pts} pts"
        return "No reward"

    out["offer"] = out.apply(_fmt, axis=1)
    return out


def render_campaign_card(row):
    """Display one campaign's full decision reasoning and in-app message preview."""
    pts = int(round(float(row.get("bonus_points", 0) or 0)))
    disc = int(round(float(row.get("discount_percentage", 0) or 0)))
    offer_label = f"{disc}% off" if disc > 0 else (f"{pts} bonus pts" if pts > 0 else "No reward")

    with st.container(border=True):
        st.write(f"**{row['campaign_id']} — {row['customer_name']} → {row['product_name']}**")
        st.write(
            f"Urgency: {row['expiry_urgency']} | Strategy: {row['selected_strategy']} | "
            f"Offer: {offer_label} | Status: {row['status']}"
        )
        st.write(
            f"Price: ₹{float(row['original_price']):.2f} → ₹{float(row['expected_selling_price']):.2f} | "
            f"Estimated Profit: ₹{float(row['expected_profit']):.2f}"
        )
        st.write(f"**Reason:** {row['reason']}")
        st.info(f"**In-app message preview:** {row['campaign_message']}")


def process_uploaded_csv(uploaded_file, validator):
    """Read, preview, and validate one uploaded CSV file."""
    if uploaded_file is None:
        return None

    st.caption(f"Selected file: {uploaded_file.name}")
    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception:
        st.error("Could not read this file. Please upload a valid CSV file.")
        return None

    st.dataframe(raw_df.head(), width="stretch", hide_index=True)

    clean_df, error = validator(raw_df)
    if error:
        st.error(error)
        return None

    st.success(f"Valid file: {len(clean_df)} record(s).")
    return clean_df


# -----------------------------------------------------------------------------
# 1. UPLOAD CSV
# -----------------------------------------------------------------------------
def page_upload_files(inventory_df, customers_df):
    """Upload, preview, validate, and switch between uploaded CSV datasets."""
    render_banner("🌿 Retail Expiry Campaigner", "Upload your store CSV files to begin.")

    if datasets_ready():
        st.info(f"Active dataset: {len(inventory_df)} products and {len(customers_df)} customers.")
        saved_datasets = list_saved_datasets()
        if len(saved_datasets) > 1:
            active_id = get_active_dataset_id()
            labels_map = {
                f"{item['label']} ({item['products']} products, {item['customers']} customers)": item["dataset_id"]
                for item in saved_datasets
            }
            options = list(labels_map.keys())
            default_idx = next((i for i, lbl in enumerate(options) if labels_map[lbl] == active_id), 0)

            sw1, sw2 = st.columns([3, 1])
            chosen_label = sw1.selectbox("Switch Previously Uploaded Dataset", options, index=default_idx, key="dataset_switcher")
            sw2.write("")
            sw2.write("")
            if sw2.button("Load Dataset", key="load_saved_dataset_btn", width="stretch"):
                if switch_active_dataset(labels_map[chosen_label]):
                    st.session_state["current_page"] = "Dashboard"
                    st.session_state["upload_success_msg"] = "Switched active dataset and loaded its saved campaign history."
                    st.session_state.pop("last_run_result", None)
                    st.rerun()

    left, right = st.columns(2)
    with left:
        st.subheader("Inventory CSV")
        st.caption("Required: Product_ID, Product_Name, Category, Quantity, Price, Cost_Price, Expiry_Date")
        inventory_file = st.file_uploader("Choose Inventory CSV", type=["csv"], key="inventory_upload")
        clean_inventory = process_uploaded_csv(inventory_file, validate_and_prepare_inventory_csv)

    with right:
        st.subheader("Customer CSV")
        st.caption("Required: Customer_ID, Customer_Name, Preferred_Category, Purchase_Frequency, Loyalty_Level, Discount_Sensitivity")
        customer_file = st.file_uploader("Choose Customer CSV", type=["csv"], key="customer_upload")
        clean_customers = process_uploaded_csv(customer_file, validate_and_prepare_customer_csv)

    both_valid = clean_inventory is not None and clean_customers is not None
    if st.button("Save Files and Continue to Dashboard", type="primary", disabled=not both_valid, width="stretch"):
        save_uploaded_datasets(clean_inventory, clean_customers, label=f"{inventory_file.name} + {customer_file.name}")
        st.session_state["current_page"] = "Dashboard"
        st.session_state["upload_success_msg"] = "Both CSV files were saved successfully."
        st.session_state.pop("last_run_result", None)
        st.rerun()


# -----------------------------------------------------------------------------
# 2. DASHBOARD
# -----------------------------------------------------------------------------
def _render_expiry_alert_section(title, df_slice):
    """Render one expiry alert bucket as a clean table."""
    st.markdown(f"**{title} ({len(df_slice)})**")
    if df_slice.empty:
        st.caption("No products in this window.")
        return

    cols = ["product_name", "category", "quantity", "expiry_date", "expiry_urgency"]
    st.dataframe(
        df_slice[cols].sort_values(["expiry_date", "quantity"], ascending=[True, False]),
        width="stretch",
        hide_index=True,
        column_config={
            "product_name": st.column_config.TextColumn("Product Name"),
            "category": st.column_config.TextColumn("Category"),
            "quantity": st.column_config.NumberColumn("Available Quantity", format="%d"),
            "expiry_date": st.column_config.TextColumn("Expiry Date"),
            "expiry_urgency": st.column_config.TextColumn("Expiry Status"),
        }
    )


def page_dashboard(inventory_df, history_df):
    """Display KPI cards and grouped Expiry Alerts (no charts or repeated summaries)."""
    render_banner("🌿 Retail Expiry Campaigner", "Store inventory overview and expiry alerts.")
    if "upload_success_msg" in st.session_state:
        st.success(st.session_state.pop("upload_success_msg"))

    safe_inv = inventory_df.copy() if inventory_df is not None else pd.DataFrame()
    if not safe_inv.empty:
        safe_inv["quantity"] = pd.to_numeric(safe_inv["quantity"], errors="coerce").fillna(0).astype(int)
        enriched = enrich_inventory_with_expiry(safe_inv)
    else:
        enriched = pd.DataFrame(columns=["product_name", "category", "quantity", "expiry_date", "days_left", "expiry_urgency"])

    in_stock = enriched[enriched["quantity"] > 0] if not enriched.empty else enriched
    expiring_today = in_stock[in_stock["days_left"] == 0]
    expiring_3_days = in_stock[(in_stock["days_left"] >= 1) & (in_stock["days_left"] <= 3)]
    expiring_7_days = in_stock[(in_stock["days_left"] >= 4) & (in_stock["days_left"] <= 7)]
    already_expired = enriched[enriched["days_left"] < 0] if not enriched.empty else enriched
    expiring_soon = in_stock[(in_stock["days_left"] >= 0) & (in_stock["days_left"] <= 7)]

    total_qty = int(enriched["quantity"].sum()) if not enriched.empty else 0
    metrics = compute_campaign_metrics(history_df)

    st.subheader("Key Performance Metrics")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Products", int(len(safe_inv)))
    m2.metric("Total Inventory Quantity", total_qty)
    m3.metric("Products Expiring Soon", int(len(expiring_soon)))

    m4, m5, m6 = st.columns(3)
    m4.metric("Expired Products", int(len(already_expired)))
    m5.metric("Active Campaigns", metrics["active"])
    m6.metric("Estimated Revenue", f"₹{metrics['revenue']:,.2f}")

    st.divider()

    st.subheader("Expiry Alerts")
    col_l, col_r = st.columns(2)
    with col_l:
        _render_expiry_alert_section("Expiring Today", expiring_today)
        _render_expiry_alert_section("Expiring Within 7 Days (4–7d)", expiring_7_days)
    with col_r:
        _render_expiry_alert_section("Expiring Within 3 Days (1–3d)", expiring_3_days)
        _render_expiry_alert_section("Already Expired", already_expired)


# -----------------------------------------------------------------------------
# 3. AI AGENT
# -----------------------------------------------------------------------------
def page_ai_agent():
    """Configure agent parameters, generate campaigns, and review newly created decisions."""
    render_banner("🤖 AI Campaign Agent", "Scan expiring stock, match customers, and generate profit-safe offers.")

    col1, col2, col3, col4 = st.columns(4)
    expiry_days = col1.slider("Expiry Window (days)", min_value=1, max_value=15, value=7)
    matches_per_product = col2.slider("Top Customers per Product", min_value=1, max_value=5, value=2)
    traffic_level = col3.selectbox("Current Store Traffic", ["Low", "Normal", "High"], index=0)
    max_reward_cost = col4.number_input("Maximum Bonus Reward Cost (₹)", min_value=0.0, max_value=50.0, value=5.0, step=0.5)

    if st.button("Generate Campaign", type="primary"):
        st.session_state["last_run_result"] = run_campaign_agent(
            expiry_days, matches_per_product, traffic_level, max_reward_cost
        )
        st.rerun()

    if "last_run_result" not in st.session_state:
        return

    result = st.session_state["last_run_result"]
    st.success(
        f"Scan completed: {result['expiring_products_found']} product(s) scanned, "
        f"{result['new_campaigns_created']} new campaign(s) created, "
        f"{result['duplicates_skipped']} duplicate(s) skipped."
    )

    if result["new_campaigns"]:
        st.subheader("Newly Generated Campaigns")
        new_df = add_offer_display_column(pd.DataFrame(result["new_campaigns"]))
        st.dataframe(
            new_df[["campaign_id", "product_name", "customer_name", "expiry_urgency", "selected_strategy", "offer", "expected_profit"]],
            width="stretch",
            hide_index=True,
            column_config={
                "campaign_id": st.column_config.TextColumn("ID"),
                "product_name": st.column_config.TextColumn("Product Name"),
                "customer_name": st.column_config.TextColumn("Customer Name"),
                "expiry_urgency": st.column_config.TextColumn("Urgency"),
                "selected_strategy": st.column_config.TextColumn("Strategy"),
                "offer": st.column_config.TextColumn("Offer"),
                "expected_profit": st.column_config.NumberColumn("Est. Profit", format="₹%.2f"),
            }
        )

        st.subheader("Decision Reasons and Message Previews")
        for _, row in new_df.iloc[::-1].iterrows():
            render_campaign_card(row)


# -----------------------------------------------------------------------------
# 4. RESULTS
# -----------------------------------------------------------------------------
def _build_customer_segment_map(customers_df):
    """Map customer_id to a concise segment label."""
    if customers_df is None or customers_df.empty:
        return {}
    return {
        str(r.get("customer_id", "")).strip(): f"{r.get('loyalty_tier', 'Standard')} | {r.get('purchase_frequency', 'Medium')} | {r.get('discount_sensitivity', 'Medium')}"
        for _, r in customers_df.iterrows()
    }


def page_campaign_results(customers_df, history_df):
    """Filter campaigns, inspect the Campaign Details table, update status, and view one selected campaign."""
    render_banner("📋 Campaign Results", "Search campaigns, update status, and inspect selected campaign details.")

    if history_df.empty:
        st.info("No campaigns saved yet. Run the AI Agent first.")
        return

    st.subheader("Filter Campaigns")
    c1, c2, c3, c4 = st.columns(4)
    sel_strat = c1.multiselect("Strategy", sorted(history_df["selected_strategy"].dropna().unique()))
    sel_urg = c2.multiselect("Expiry Urgency", sorted(history_df["expiry_urgency"].dropna().unique()))
    sel_stat = c3.multiselect("Status", sorted(history_df["status"].dropna().unique()))
    search_text = c4.text_input("Search Customer or Product").strip().lower()

    filtered = history_df.copy()
    if sel_strat:
        filtered = filtered[filtered["selected_strategy"].isin(sel_strat)]
    if sel_urg:
        filtered = filtered[filtered["expiry_urgency"].isin(sel_urg)]
    if sel_stat:
        filtered = filtered[filtered["status"].isin(sel_stat)]
    if search_text:
        cust_m = filtered["customer_name"].astype(str).str.lower().str.contains(search_text, na=False)
        prod_m = filtered["product_name"].astype(str).str.lower().str.contains(search_text, na=False)
        filtered = filtered[cust_m | prod_m]

    st.caption(f"Showing {len(filtered)} of {len(history_df)} campaign(s).")
    if filtered.empty:
        st.warning("No campaigns match these filters.")
        return

    segment_map = _build_customer_segment_map(customers_df)
    table_df = add_offer_display_column(filtered)
    table_df["customer_segment"] = table_df["customer_id"].astype(str).map(segment_map).fillna("General")

    st.subheader("Campaign Details")
    st.dataframe(
        table_df[["campaign_id", "product_name", "customer_name", "customer_segment", "expiry_urgency", "selected_strategy", "offer", "expected_selling_price", "estimated_revenue", "expected_profit", "status"]].iloc[::-1],
        width="stretch",
        hide_index=True,
        column_config={
            "campaign_id": st.column_config.TextColumn("ID"),
            "product_name": st.column_config.TextColumn("Product"),
            "customer_name": st.column_config.TextColumn("Customer"),
            "customer_segment": st.column_config.TextColumn("Segment"),
            "expiry_urgency": st.column_config.TextColumn("Urgency"),
            "selected_strategy": st.column_config.TextColumn("Strategy"),
            "offer": st.column_config.TextColumn("Offer"),
            "expected_selling_price": st.column_config.NumberColumn("Selling Price", format="₹%.2f"),
            "estimated_revenue": st.column_config.NumberColumn("Est. Revenue", format="₹%.2f"),
            "expected_profit": st.column_config.NumberColumn("Est. Profit", format="₹%.2f"),
            "status": st.column_config.TextColumn("Status"),
        }
    )

    st.subheader("Manage & View Selected Campaign")
    if "status_update_msg" in st.session_state:
        st.success(st.session_state.pop("status_update_msg"))

    campaign_ids = filtered["campaign_id"].tolist()[::-1]
    u1, u2, u3 = st.columns([2, 2, 1])
    selected_id = u1.selectbox("Select Campaign ID", campaign_ids, key="results_selected_campaign")
    new_status = u2.selectbox("New Status", ["Generated (In-App)", "Approved", "Redeemed", "Cancelled"], key="results_new_status")
    u3.write("")
    u3.write("")
    if u3.button("Update Status", type="primary", width="stretch"):
        if update_campaign_status(selected_id, new_status):
            st.session_state["status_update_msg"] = f"{selected_id} status updated to '{new_status}'."
            st.rerun()

    # Show details and message preview for ONLY the selected campaign.
    selected_row = filtered[filtered["campaign_id"] == selected_id].iloc[0]
    render_campaign_card(selected_row)


# -----------------------------------------------------------------------------
# 5. REPORTS
# -----------------------------------------------------------------------------
def page_reports(inventory_df, history_df):
    """Display consolidated inventory, campaign, category, status, and strategy summary tables."""
    render_banner("📊 Store Reports", "Consolidated inventory, status, and strategy summaries.")

    safe_inv = inventory_df.copy() if inventory_df is not None else pd.DataFrame()
    if not safe_inv.empty:
        safe_inv["quantity"] = pd.to_numeric(safe_inv["quantity"], errors="coerce").fillna(0).astype(int)
        enriched = enrich_inventory_with_expiry(safe_inv)
        nearing_7 = enriched[(enriched["quantity"] > 0) & (enriched["days_left"] >= 0) & (enriched["days_left"] <= 7)]
        highly_urgent = enriched[(enriched["quantity"] > 0) & (enriched["days_left"] >= 0) & (enriched["days_left"] <= 1)]
    else:
        nearing_7 = pd.DataFrame()
        highly_urgent = pd.DataFrame()

    st.subheader("Overall Inventory Summary")
    a, b, c = st.columns(3)
    a.metric("Products Nearing Expiry (≤7d)", int(len(nearing_7)))
    b.metric("Highly Urgent (≤1d)", int(len(highly_urgent)))
    c.metric("Out-of-Stock Products", int((safe_inv["quantity"] <= 0).sum()) if not safe_inv.empty else 0)

    metrics = compute_campaign_metrics(history_df)
    st.subheader("Campaign Summary")
    p, q, r, s = st.columns(4)
    p.metric("Total Campaigns", metrics["total"])
    q.metric("Estimated Revenue (Active)", f"₹{metrics['revenue']:,.2f}")
    r.metric("Estimated Profit (Active)", f"₹{metrics['profit']:,.2f}")
    s.metric("Actual Revenue (Redeemed)", f"₹{metrics['actual_revenue']:,.2f}", f"Profit: ₹{metrics['actual_profit']:,.2f}")

    st.subheader("Category Expiry Breakdown")
    if nearing_7.empty:
        st.info("No products nearing expiry within 7 days.")
    else:
        cat_tbl = nearing_7.groupby("category", as_index=False).agg(
            Products=("product_id", "count"), Total_Quantity=("quantity", "sum")
        )
        st.dataframe(
            cat_tbl, width="stretch", hide_index=True,
            column_config={"category": st.column_config.TextColumn("Category"), "Products": st.column_config.NumberColumn("Products", format="%d"), "Total_Quantity": st.column_config.NumberColumn("Total Quantity", format="%d")}
        )

    if not history_df.empty:
        st.subheader("Campaigns by Status")
        status_tbl = history_df.groupby("status", as_index=False).agg(
            Campaigns=("campaign_id", "count"),
            Estimated_Revenue=("estimated_revenue", "sum"),
            Estimated_Profit=("expected_profit", "sum")
        )
        status_tbl.loc[status_tbl["status"] == "Cancelled", ["Estimated_Revenue", "Estimated_Profit"]] = 0.0
        status_tbl["Estimated_Revenue"] = status_tbl["Estimated_Revenue"].round(2)
        status_tbl["Estimated_Profit"] = status_tbl["Estimated_Profit"].round(2)
        st.dataframe(
            status_tbl, width="stretch", hide_index=True,
            column_config={
                "status": st.column_config.TextColumn("Status"),
                "Campaigns": st.column_config.NumberColumn("Campaigns", format="%d"),
                "Estimated_Revenue": st.column_config.NumberColumn("Est. Revenue (Active)", format="₹%.2f"),
                "Estimated_Profit": st.column_config.NumberColumn("Est. Profit (Active)", format="₹%.2f"),
            }
        )

        st.subheader("Strategy Summary")
        active = history_df[history_df["status"].astype(str) != "Cancelled"]
        if not active.empty:
            strat_tbl = active.groupby("selected_strategy", as_index=False).agg(
                Number_of_Campaigns=("campaign_id", "count"),
                Average_Discount=("discount_percentage", "mean"),
                Estimated_Revenue=("estimated_revenue", "sum"),
                Estimated_Profit=("expected_profit", "sum")
            )
            strat_tbl["Average_Discount"] = strat_tbl["Average_Discount"].round(1)
            strat_tbl["Estimated_Revenue"] = strat_tbl["Estimated_Revenue"].round(2)
            strat_tbl["Estimated_Profit"] = strat_tbl["Estimated_Profit"].round(2)
            st.dataframe(
                strat_tbl, width="stretch", hide_index=True,
                column_config={
                    "selected_strategy": st.column_config.TextColumn("Selected Strategy"),
                    "Number_of_Campaigns": st.column_config.NumberColumn("Campaigns", format="%d"),
                    "Average_Discount": st.column_config.NumberColumn("Avg Discount", format="%.1f%%"),
                    "Estimated_Revenue": st.column_config.NumberColumn("Est. Revenue", format="₹%.2f"),
                    "Estimated_Profit": st.column_config.NumberColumn("Est. Profit", format="₹%.2f"),
                }
            )

        st.download_button(
            label="Download Campaign Report (CSV)",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="campaign_report.csv",
            mime="text/csv",
            type="primary"
        )


def render_top_navbar():
    """Render the horizontal 5-section navigation bar."""
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Dashboard"

    nav_items = [
        ("Upload CSV Files", "📂 Upload CSV"),
        ("Dashboard", "🌿 Dashboard"),
        ("AI Campaign Agent", "🤖 AI Agent"),
        ("Campaign Results", "📋 Results"),
        ("Reports", "📊 Reports")
    ]
    columns = st.columns(len(nav_items))
    for column, (page_name, label) in zip(columns, nav_items):
        active = st.session_state["current_page"] == page_name
        if column.button(label, key=f"nav_{page_name}", type="primary" if active else "secondary", width="stretch"):
            st.session_state["current_page"] = page_name
            st.rerun()

    return st.session_state["current_page"]


def main():
    """Start the application and route to the active section."""
    apply_green_white_theme()
    ready = datasets_ready()
    inventory_df, customers_df, history_df = load_data()

    if not ready:
        page_upload_files(inventory_df, customers_df)
        return

    current_page = render_top_navbar()
    if current_page == "Upload CSV Files":
        page_upload_files(inventory_df, customers_df)
    elif current_page == "Dashboard":
        page_dashboard(inventory_df, history_df)
    elif current_page == "AI Campaign Agent":
        page_ai_agent()
    elif current_page == "Campaign Results":
        page_campaign_results(customers_df, history_df)
    elif current_page == "Reports":
        page_reports(inventory_df, history_df)


if __name__ == "__main__":
    main()

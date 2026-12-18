"""app.py - Streamlit application for Retail Expiry Campaigner."""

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


# Set the browser tab and page layout.
st.set_page_config(
    page_title="Retail Expiry Campaigner",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)


def apply_green_white_theme():
    """Apply the project's green-and-white design."""
    st.markdown(
        """
        <style>
        .stApp { background-color: #f8faf9; color: #1e293b; }
        [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none; }
        .block-container { padding-top: 4.25rem !important; padding-bottom: 2rem; max-width: 1280px; }
        .header-banner {
            background: linear-gradient(90deg, #15803d, #16a34a);
            color: white; padding: 1.2rem 1.5rem;
            border-radius: 12px; margin-bottom: 1.2rem;
        }
        .header-banner h1 { color: white; margin: 0; font-size: 1.65rem; }
        .header-banner p { color: #dcfce7; margin: 0.3rem 0 0; }
        div[data-testid="stMetric"] {
            background: white; border: 1px solid #dcfce7;
            border-left: 4px solid #16a34a; padding: 0.85rem 1rem;
            border-radius: 10px; min-height: 112px;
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
    """Show the green page heading."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)

    st.markdown(
        f"<div class='header-banner'><h1>{safe_title}</h1>"
        f"<p>{safe_subtitle}</p></div>",
        unsafe_allow_html=True
    )


def compute_campaign_metrics(history_df):
    """Calculate campaign totals, active campaigns, revenue, and profit."""
    if history_df.empty:
        return {
            "total": 0, "active": 0,
            "revenue": 0.0, "profit": 0.0
        }

    active = history_df[
        history_df["status"].astype(str) != "Cancelled"
    ]

    return {
        "total": len(history_df),
        "active": len(active),
        "revenue": round(active["estimated_revenue"].sum(), 2),
        "profit": round(active["expected_profit"].sum(), 2)
    }


def add_offer_display_column(df):
    """Format either discount percentage or bonus loyalty points for display."""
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


def render_strategy_summary(history_df):
    """Show campaign totals grouped by strategy."""
    if history_df.empty:
        st.info("No campaigns have been generated yet.")
        return

    active = history_df[
        history_df["status"].astype(str) != "Cancelled"
    ]

    if active.empty:
        st.info("There are no active campaigns.")
        return

    summary = active.groupby("selected_strategy", as_index=False).agg(
        Campaigns=("campaign_id", "count"),
        Average_Discount=("discount_percentage", "mean"),
        Total_Bonus_Points=("bonus_points", "sum"),
        Estimated_Revenue=("estimated_revenue", "sum"),
        Estimated_Profit=("expected_profit", "sum")
    )

    summary["Average_Discount"] = summary["Average_Discount"].round(1)
    summary["Estimated_Revenue"] = summary["Estimated_Revenue"].round(2)
    summary["Estimated_Profit"] = summary["Estimated_Profit"].round(2)

    st.dataframe(summary, width="stretch", hide_index=True)


def render_campaign_details(campaign_df, limit=12):
    """Show the reason and message for each campaign."""
    if campaign_df.empty:
        st.info("No campaign details to display.")
        return

    for _, row in campaign_df.iloc[::-1].head(limit).iterrows():
        pts = int(round(float(row.get("bonus_points", 0) or 0)))
        disc = int(round(float(row.get("discount_percentage", 0) or 0)))
        offer_label = f"{disc}% off" if disc > 0 else (f"{pts} bonus pts" if pts > 0 else "No reward")
        with st.container(border=True):
            st.write(
                f"**{row['campaign_id']} — {row['customer_name']} → "
                f"{row['product_name']}**"
            )
            st.write(
                f"Urgency: {row['expiry_urgency']} | "
                f"Strategy: {row['selected_strategy']} | "
                f"Offer: {offer_label}"
            )
            st.write(
                f"Price: ₹{row['original_price']:.2f} → "
                f"₹{row['expected_selling_price']:.2f} | "
                f"Estimated profit: ₹{row['expected_profit']:.2f}"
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

    st.write("Data preview")
    st.dataframe(raw_df.head(), width="stretch", hide_index=True)

    clean_df, error = validator(raw_df)

    if error:
        st.error(error)
        return None

    st.success(f"Valid file: {len(clean_df)} record(s).")
    return clean_df


def page_upload_files(inventory_df, customers_df):
    """Show the page where users upload or replace both CSV files."""
    render_banner(
        "🌿 Retail Expiry Campaigner",
        "Upload your store data to start managing expiry campaigns."
    )

    if datasets_ready():
        st.info(
            f"Current data: {len(inventory_df)} products and "
            f"{len(customers_df)} customers. Upload both files to switch to a new dataset."
        )
        saved_datasets = list_saved_datasets()
        if len(saved_datasets) > 1:
            active_id = get_active_dataset_id()
            labels_map = {
                f"{item['label']} ({item['products']} products, {item['customers']} customers)": item["dataset_id"]
                for item in saved_datasets
            }
            options = list(labels_map.keys())
            default_idx = next(
                (i for i, lbl in enumerate(options) if labels_map[lbl] == active_id),
                0
            )
            sw_col1, sw_col2 = st.columns([3, 1])
            chosen_label = sw_col1.selectbox(
                "Switch Previously Uploaded Dataset",
                options,
                index=default_idx,
                key="dataset_switcher"
            )
            sw_col2.write("")
            sw_col2.write("")
            if sw_col2.button("Load Dataset", key="load_saved_dataset_btn", width="stretch"):
                target_id = labels_map[chosen_label]
                if switch_active_dataset(target_id):
                    st.session_state["current_page"] = "Dashboard"
                    st.session_state["upload_success_msg"] = "Switched active dataset and loaded its saved campaign history."
                    st.session_state.pop("last_run_result", None)
                    st.rerun()
    else:
        st.info(
            "Welcome! Upload both your Inventory CSV and Customer CSV "
            "to continue to the dashboard."
        )

    left, right = st.columns(2)

    with left:
        st.subheader("Inventory CSV")
        st.caption(
            "Required: Product_ID, Product_Name, Category, Quantity, "
            "Price, Cost_Price, Expiry_Date"
        )
        inventory_file = st.file_uploader(
            "Choose Inventory CSV", type=["csv"], key="inventory_upload"
        )
        clean_inventory = process_uploaded_csv(
            inventory_file, validate_and_prepare_inventory_csv
        )

    with right:
        st.subheader("Customer CSV")
        st.caption(
            "Required: Customer_ID, Customer_Name, Preferred_Category, "
            "Purchase_Frequency, Loyalty_Level, Discount_Sensitivity"
        )
        customer_file = st.file_uploader(
            "Choose Customer CSV", type=["csv"], key="customer_upload"
        )
        clean_customers = process_uploaded_csv(
            customer_file, validate_and_prepare_customer_csv
        )

    st.divider()

    both_valid = clean_inventory is not None and clean_customers is not None

    if st.button(
        "Save Files and Continue to Dashboard",
        type="primary",
        disabled=not both_valid,
        width="stretch"
    ):
        dataset_label = f"{inventory_file.name} + {customer_file.name}"
        save_uploaded_datasets(clean_inventory, clean_customers, label=dataset_label)
        st.session_state["current_page"] = "Dashboard"
        st.session_state["upload_success_msg"] = "Both CSV files were saved successfully."
        st.session_state.pop("last_run_result", None)
        st.rerun()


def page_dashboard(inventory_df, customers_df, history_df):
    """Show store inventory, expiry, and campaign summary."""
    render_banner(
        "🌿 Retail Expiry Campaigner",
        "Smart retail assistant for reducing expiry waste and protecting store profit."
    )
    if "upload_success_msg" in st.session_state:
        st.success(st.session_state.pop("upload_success_msg"))

    enriched = enrich_inventory_with_expiry(inventory_df)

    # Count products with stock that expire within seven days.
    nearing = enriched[
        (enriched["quantity"] > 0)
        & (enriched["days_left"] >= 0)
        & (enriched["days_left"] <= 7)
    ]

    # Count products with stock that expire within one day (highly urgent).
    critical = enriched[
        (enriched["quantity"] > 0)
        & (enriched["days_left"] >= 0)
        & (enriched["days_left"] <= 1)
    ]

    metrics = compute_campaign_metrics(history_df)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Products", len(inventory_df))
    c2.metric("Nearing Expiry (≤7 days)", len(nearing))
    c3.metric("Highly Urgent (≤1 day)", len(critical))
    c4.metric("Total Customers", len(customers_df))
    c5.metric("Campaigns Generated", metrics["total"], f"{metrics['active']} active")

    st.subheader("Store Overview")
    left, right = st.columns(2)

    with left:
        st.write("**Inventory Expiry Status**")
        counts = enriched["expiry_urgency"].value_counts().reindex(
            ["Highly Urgent", "High", "Medium", "Low", "Expired"], fill_value=0
        )
        st.bar_chart(counts, color="#16a34a")

    with right:
        st.write("**Campaign Strategy Breakdown**")
        if history_df.empty:
            st.info("Generate your first campaign from the AI Campaign Agent page.")
        else:
            st.bar_chart(history_df["selected_strategy"].value_counts())

    st.subheader("Products Nearing Expiry")
    if nearing.empty:
        st.success("No in-stock products are expiring within seven days.")
    else:
        columns = [
            "product_name", "category", "quantity", "price",
            "days_left", "expiry_urgency"
        ]
        st.dataframe(
            nearing[columns].sort_values("days_left"),
            width="stretch",
            hide_index=True
        )

    st.subheader("Campaign Strategy Summary")
    render_strategy_summary(history_df)


def page_ai_agent():
    """Allow the user to run the campaign agent."""
    render_banner(
        "🤖 AI Campaign Agent",
        "Scan expiring stock, match customers, and choose suitable offers."
    )

    col1, col2, col3, col4 = st.columns(4)

    expiry_days = col1.slider(
        "Expiry Window (days)", min_value=1, max_value=15, value=7
    )
    matches_per_product = col2.slider(
        "Top Customers per Product", min_value=1, max_value=5, value=2
    )
    traffic_level = col3.selectbox(
        "Current Store Traffic", ["Low", "Normal", "High"], index=0
    )
    max_reward_cost = col4.number_input(
        "Max Bonus Reward Cost (₹)", min_value=0.0, max_value=50.0, value=5.0, step=0.5
    )

    st.caption(
        "Choose Low when the store has slow weekday traffic. "
        "Bonus loyalty points are offered only when reward cost stays within the configured limit."
    )

    if st.button("Generate Campaign", type="primary"):
        st.session_state["last_run_result"] = run_campaign_agent(
            expiry_days, matches_per_product, traffic_level, max_reward_cost
        )
        st.rerun()

    if "last_run_result" not in st.session_state:
        st.info("Choose your settings and click Generate Campaign.")
        return

    result = st.session_state["last_run_result"]

    st.success(
        f"Scan completed. Found {result['expiring_products_found']} product(s), "
        f"created {result['new_campaigns_created']} new campaign(s), and "
        f"skipped {result['duplicates_skipped']} duplicate(s)."
    )

    st.write(
        f"**Latest scan:** {result['expiry_window_days']} day(s) | "
        f"**Store traffic:** {result['traffic_level']} | "
        f"**Max reward cost:** ₹{result.get('max_reward_cost_limit', 5.0):.2f}"
    )

    if result["new_campaigns"]:
        st.subheader("Newly Generated Campaigns")
        new_df = add_offer_display_column(pd.DataFrame(result["new_campaigns"]))

        columns = [
            "product_name", "customer_name", "expiry_urgency",
            "selected_strategy", "offer", "expected_selling_price",
            "expected_profit", "campaign_message", "reason"
        ]

        st.dataframe(
            new_df[columns],
            width="stretch",
            hide_index=True
        )

        st.subheader("Decision Reasons and Message Previews")
        render_campaign_details(new_df)


def page_campaign_results(history_df):
    """Show saved campaigns and allow their statuses to be changed."""
    render_banner(
        "📋 Campaign Results",
        "Review generated campaigns, their reasons, and message previews."
    )

    if history_df.empty:
        st.info("No campaigns saved yet. Run the AI Campaign Agent first.")
        return

    st.subheader("Filter Campaigns")
    c1, c2, c3 = st.columns(3)

    strategies = sorted(history_df["selected_strategy"].dropna().unique())
    urgencies = sorted(history_df["expiry_urgency"].dropna().unique())
    statuses = sorted(history_df["status"].dropna().unique())

    selected_strategies = c1.multiselect("Strategy", strategies)
    selected_urgencies = c2.multiselect("Expiry Urgency", urgencies)
    selected_statuses = c3.multiselect("Status", statuses)

    search_text = st.text_input("Search customer or product").strip().lower()

    filtered = history_df.copy()

    if selected_strategies:
        filtered = filtered[filtered["selected_strategy"].isin(selected_strategies)]

    if selected_urgencies:
        filtered = filtered[filtered["expiry_urgency"].isin(selected_urgencies)]

    if selected_statuses:
        filtered = filtered[filtered["status"].isin(selected_statuses)]

    if search_text:
        customer_match = filtered["customer_name"].astype(str).str.lower().str.contains(
            search_text, na=False
        )
        product_match = filtered["product_name"].astype(str).str.lower().str.contains(
            search_text, na=False
        )
        filtered = filtered[customer_match | product_match]

    st.caption(f"Showing {len(filtered)} of {len(history_df)} saved campaign(s).")

    if filtered.empty:
        st.warning("No campaigns match these filters.")
        return

    display_filtered = add_offer_display_column(filtered)
    columns = [
        "campaign_id", "product_name", "customer_name", "expiry_urgency",
        "selected_strategy", "offer", "expected_selling_price",
        "expected_profit", "campaign_message", "reason", "status"
    ]

    st.dataframe(
        display_filtered[columns].iloc[::-1],
        width="stretch",
        hide_index=True
    )

    st.subheader("Update Campaign Status")
    if "status_update_msg" in st.session_state:
        st.success(st.session_state.pop("status_update_msg"))

    campaign_ids = filtered["campaign_id"].tolist()[::-1]
    selected_id = st.selectbox("Campaign ID", campaign_ids)
    new_status = st.selectbox(
        "New Status",
        ["Generated (In-App)", "Approved", "Redeemed", "Cancelled"]
    )

    if st.button("Update Status", type="primary"):
        if update_campaign_status(selected_id, new_status):
            st.session_state["status_update_msg"] = (
                f"{selected_id} status updated to '{new_status}'."
            )
            st.rerun()

    st.subheader("Decision Reasons and Message Previews")
    st.caption("Messages are previews only. No SMS, email, or WhatsApp messages are sent.")
    render_campaign_details(filtered, limit=15)


def page_reports(inventory_df, history_df, last_run_result):
    """Show overall expiry information and the latest agent scan separately."""
    render_banner(
        "📊 Store Reports and Profit Impact",
        "Review expiry levels, campaign activity, and estimated financial impact."
    )

    enriched = enrich_inventory_with_expiry(inventory_df)

    # This is the overall seven-day expiry count.
    nearing_7_days = enriched[
        (enriched["quantity"] > 0)
        & (enriched["days_left"] >= 0)
        & (enriched["days_left"] <= 7)
    ]

    metrics = compute_campaign_metrics(history_df)

    st.subheader("Overall Inventory Summary")
    a, b, c = st.columns(3)
    a.metric("Products Nearing Expiry (≤7 days)", len(nearing_7_days))
    a.caption("Overall inventory count, not the latest agent scan.")
    b.metric("Highly Urgent (≤1 day)", len(enriched[
        (enriched["quantity"] > 0)
        & (enriched["days_left"] >= 0)
        & (enriched["days_left"] <= 1)
    ]))
    c.metric("Total Products", len(inventory_df))

    st.subheader("Latest Agent Scan")
    if last_run_result is None:
        st.info("No agent scan has been run in this session yet.")
    else:
        x, y, z = st.columns(3)
        x.metric(
            f"Products Scanned (≤{last_run_result['expiry_window_days']} days)",
            last_run_result["expiring_products_found"]
        )
        y.metric("New Campaigns", last_run_result["new_campaigns_created"])
        z.metric("Duplicates Skipped", last_run_result["duplicates_skipped"])
        st.caption(
            f"Store traffic setting: {last_run_result['traffic_level']}. "
            "The scan count uses the expiry window selected in the agent."
        )

    st.subheader("Campaign Summary")
    p, q, r = st.columns(3)
    p.metric("Campaigns Generated", metrics["total"])
    q.metric("Estimated Revenue (Active)", f"₹{metrics['revenue']:,.2f}")
    r.metric("Estimated Profit (Active)", f"₹{metrics['profit']:,.2f}")

    st.caption(
        "Revenue and profit are estimates based on campaign offers. "
        "They are not confirmed sales."
    )

    st.subheader("Expiry and Strategy Charts")
    left, right = st.columns(2)

    with left:
        st.write("**Products Nearing Expiry by Category (7 days)**")
        if nearing_7_days.empty:
            st.info("No products are nearing expiry.")
        else:
            category_counts = nearing_7_days.groupby("category")["product_id"].count()
            st.bar_chart(category_counts, color="#16a34a")

    with right:
        st.write("**Campaign Strategies Selected**")
        if history_df.empty:
            st.info("No campaigns generated yet.")
        else:
            st.bar_chart(history_df["selected_strategy"].value_counts())

    st.subheader("Campaigns by Status")
    if history_df.empty:
        st.info("No campaign history available.")
    else:
        status_summary = history_df.groupby("status", as_index=False).agg(
            Campaigns=("campaign_id", "count"),
            Estimated_Revenue=("estimated_revenue", "sum"),
            Estimated_Profit=("expected_profit", "sum")
        )
        st.dataframe(status_summary, width="stretch", hide_index=True)

    st.subheader("Strategy Summary")
    render_strategy_summary(history_df)


def render_top_navbar():
    """Show the navigation menu with Upload CSV Files first."""
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Dashboard"

    # Upload CSV Files is the first navigation item.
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

        if column.button(
            label,
            key=f"nav_{page_name}",
            type="primary" if active else "secondary",
            width="stretch"
        ):
            st.session_state["current_page"] = page_name
            st.rerun()

    return st.session_state["current_page"]


def main():
    """Start the app and show the correct page."""
    apply_green_white_theme()

    ready = datasets_ready()
    inventory_df, customers_df, history_df = load_data()

    # First-time users must upload both CSV files before using the app.
    if not ready:
        page_upload_files(inventory_df, customers_df)
        return

    # Show navigation after both CSV files are available.
    current_page = render_top_navbar()

    if current_page == "Upload CSV Files":
        page_upload_files(inventory_df, customers_df)

    elif current_page == "Dashboard":
        page_dashboard(inventory_df, customers_df, history_df)

    elif current_page == "AI Campaign Agent":
        page_ai_agent()

    elif current_page == "Campaign Results":
        page_campaign_results(history_df)

    elif current_page == "Reports":
        page_reports(
            inventory_df,
            history_df,
            st.session_state.get("last_run_result")
        )


if __name__ == "__main__":
    main()

"""agent.py - Finds expiring products and creates suitable campaigns."""

from datetime import date
import pandas as pd

from data_handler import (
    datasets_ready,
    get_next_campaign_number,
    load_data,
    save_campaign_records
)


def calculate_days_to_expiry(expiry_date_value):
    """Calculate how many days remain before a product expires."""
    expiry_date = pd.to_datetime(expiry_date_value).date()
    return (expiry_date - date.today()).days


def get_expiry_urgency(days_left):
    """Give each product an urgency label."""
    if days_left < 0:
        return "Expired"
    if days_left <= 2:
        return "Critical"
    if days_left <= 5:
        return "High"
    if days_left <= 7:
        return "Medium"
    return "Low"


def enrich_inventory_with_expiry(inventory_df):
    """Add days remaining and urgency to every inventory row."""
    result = inventory_df.copy()
    result["days_left"] = result["expiry_date"].apply(calculate_days_to_expiry)
    result["expiry_urgency"] = result["days_left"].apply(get_expiry_urgency)
    return result


def scan_inventory(inventory_df, expiry_window_days):
    """Find products in stock that expire within the selected number of days."""
    enriched = enrich_inventory_with_expiry(inventory_df)

    # Ignore products with no stock, expired products, and products outside the window.
    expiring = enriched[
        (enriched["quantity"] > 0)
        & (enriched["days_left"] >= 0)
        & (enriched["days_left"] <= expiry_window_days)
    ].copy()

    # Show the products with the nearest expiry dates first.
    expiring = expiring.sort_values(
        by=["days_left", "quantity"], ascending=[True, False]
    )

    return expiring.to_dict("records")


def calculate_customer_match_score(product, customer, traffic_level):
    """Give customers a simple score based on their shopping details."""
    frequency_points = {"High": 4, "Medium": 3, "Low": 2}
    loyalty_points = {"Platinum": 4, "Gold": 3, "Silver": 2, "Bronze": 1}
    sensitivity_points = {"High": 5, "Medium": 3, "Low": 1}

    score = (
        frequency_points.get(customer["purchase_frequency"], 1)
        + loyalty_points.get(customer["loyalty_tier"], 1)
        + sensitivity_points.get(customer["discount_sensitivity"], 1)
    )

    # During low traffic, give a little priority to customers who may need an offer.
    if traffic_level == "Low":
        if customer["purchase_frequency"] == "Low":
            score += 2
        if customer["discount_sensitivity"] == "High":
            score += 2

    # Urgent products with larger stock need faster attention.
    if product["expiry_urgency"] in ["Critical", "High"]:
        if int(product["quantity"]) >= 20:
            score += 2

    return score


def has_existing_campaign(history_df, product_id, customer_id):
    """Check whether this customer already has an active campaign for this product."""
    if history_df.empty:
        return False

    active_rows = history_df["status"].astype(str) != "Cancelled"
    same_product = history_df["product_id"].astype(str) == str(product_id)
    same_customer = history_df["customer_id"].astype(str) == str(customer_id)

    return bool((active_rows & same_product & same_customer).any())


def get_safe_discount(price, cost_price, target_percentage):
    """Find a discount that never makes the selling price lower than cost."""
    if price <= 0 or price <= cost_price or target_percentage <= 0:
        return 0

    maximum_discount = min(
        int(target_percentage),
        int(((price - cost_price) / price) * 100)
    )

    # Reduce the discount if rounding would put the price below cost.
    for discount in range(maximum_discount, -1, -1):
        selling_price = round(price * (1 - discount / 100), 2)
        if selling_price >= round(cost_price, 2):
            return discount

    return 0


def decide_strategy(product, customer, traffic_level):
    """Choose an offer and explain why it was selected."""
    urgency = product["expiry_urgency"]
    days_left = int(product["days_left"])
    quantity = int(product["quantity"])
    price = float(product["price"])
    cost = float(product["cost_price"])

    frequency = customer["purchase_frequency"]
    loyalty = customer["loyalty_tier"]
    sensitivity = customer["discount_sensitivity"]

    safe_discount = get_safe_discount(price, cost, 100)

    customer_info = (
        f"{customer['customer_name']} has {loyalty} loyalty, "
        f"{frequency} purchase frequency, and {sensitivity} discount sensitivity"
    )
    product_info = (
        f"{product['product_name']} has {urgency} urgency, "
        f"{days_left} day(s) left, and {quantity} unit(s) in stock"
    )

    # Explain how the current store traffic affects the decision.
    if traffic_level == "Low":
        traffic_reason = "Low store traffic makes an extra customer offer useful."
    elif traffic_level == "High":
        traffic_reason = "Store traffic is high, so a large discount is less necessary."
    else:
        traffic_reason = "Store traffic is normal."

    # Do not offer a discount when there is almost no profit margin.
    if safe_discount < 5:
        return (
            "Notification without discount", 0, 1,
            f"{product_info}. {customer_info}. The profit margin is too small "
            f"for a safe discount. {traffic_reason}"
        )

    # Frequent loyal customers may buy without a discount.
    if loyalty in ["Gold", "Platinum"] and frequency == "High" and sensitivity == "Low":
        return (
            "Notification without discount", 0, 1,
            f"{customer_info}. A reminder may be enough without reducing profit. "
            f"{product_info}. {traffic_reason}"
        )

    # Avoid large discounts when only a few units remain.
    if quantity < 10:
        if sensitivity == "High":
            discount = get_safe_discount(price, cost, 8)
            return (
                "Small discount", discount, 1,
                f"{product_info}. {customer_info}. A small offer may encourage a purchase. "
                f"{traffic_reason}"
            )

        return (
            "Notification without discount", 0, 1,
            f"{product_info}. Low stock does not require a large discount. "
            f"{customer_info}. {traffic_reason}"
        )

    # Offer a bundle when there is urgent expiry and enough stock.
    if quantity >= 25 and urgency in ["Critical", "High"] and safe_discount >= 15:
        discount = get_safe_discount(price, cost, 15)
        return (
            "Special offer", discount, 2,
            f"{product_info}. A two-unit offer can help move more stock. "
            f"{customer_info}. {traffic_reason}"
        )

    # Use a stronger discount for urgent products and highly price-sensitive customers.
    if urgency == "Critical" and quantity >= 20 and sensitivity == "High":
        discount = get_safe_discount(price, cost, 25)
        return (
            "High discount", discount, 1,
            f"{product_info}. {customer_info}. A stronger offer may help clear urgent stock. "
            f"{traffic_reason}"
        )

    # Use a medium discount for urgent stock when the customer may respond to an offer.
    if urgency in ["Critical", "High"] and (
        sensitivity in ["High", "Medium"] or loyalty == "Bronze"
    ):
        discount = get_safe_discount(price, cost, 15)
        if discount >= 10:
            return (
                "Medium discount", discount, 1,
                f"{product_info}. {customer_info}. A medium offer balances urgency and profit. "
                f"{traffic_reason}"
            )

    # Use a small offer when a larger discount is not necessary.
    discount = get_safe_discount(price, cost, 8)

    return (
        "Small discount", discount, 1,
        f"{product_info}. {customer_info}. A small offer is sufficient. "
        f"{traffic_reason}"
    )


def generate_campaign_message(product, customer, strategy, discount_percentage):
    """Create a message preview inside the app. No message is sent externally."""
    first_name = str(customer["customer_name"]).split()[0]
    product_name = product["product_name"]
    category = product["category"]
    price = float(product["price"])

    selling_price = round(price * (1 - discount_percentage / 100), 2)

    if strategy == "Notification without discount":
        return (
            f"Hello {first_name}! Your preferred {category} product, "
            f"{product_name}, is available at ₹{price:.2f}. "
            "Please visit the store soon."
        )

    if strategy == "Special offer":
        return (
            f"Hello {first_name}! Special offer on {product_name}: "
            f"Buy 2 units and get {discount_percentage}% off each. "
            f"Offer price: ₹{selling_price:.2f} per unit."
        )

    return (
        f"Hello {first_name}! Enjoy {discount_percentage}% off "
        f"{product_name}. Now ₹{selling_price:.2f} instead of ₹{price:.2f}. "
        "Visit the store before the offer ends."
    )


def run_campaign_agent(
    expiry_window_days=7,
    max_customers_per_product=2,
    traffic_level="Low"
):
    """Run the complete process: scan, match, decide, and save campaigns."""

    empty_result = {
        "expiry_window_days": expiry_window_days,
        "traffic_level": traffic_level,
        "expiring_products_found": 0,
        "new_campaigns_created": 0,
        "duplicates_skipped": 0,
        "new_campaigns": []
    }

    # Do not run until both CSV files have been uploaded.
    if not datasets_ready():
        return empty_result

    inventory_df, customers_df, history_df = load_data()

    if inventory_df.empty or customers_df.empty:
        return empty_result

    # Find products that match the selected expiry window.
    expiring_products = scan_inventory(inventory_df, expiry_window_days)

    new_campaigns = []
    duplicates_skipped = 0
    seen_pairs = set()
    next_number = get_next_campaign_number(history_df)
    today = date.today().strftime("%Y-%m-%d")

    # Process each expiring product.
    for product in expiring_products:
        # Score customers using the selected traffic level.
        category = str(product["category"]).strip().lower()
        matching_customers = customers_df[
            customers_df["preferred_category"].astype(str).str.strip().str.lower()
            == category
        ].copy()

        candidates = []

        for _, row in matching_customers.iterrows():
            customer = row.to_dict()
            customer["match_score"] = calculate_customer_match_score(
                product, customer, traffic_level
            )
            candidates.append(customer)

        candidates.sort(
            key=lambda customer: customer["match_score"], reverse=True
        )

        selected_customers = []

        # Inspect only the top max_customers_per_product matches so repeated clicks do not dig lower.
        for customer in candidates[:max_customers_per_product]:
            pair = (str(product["product_id"]), str(customer["customer_id"]))

            if pair in seen_pairs or has_existing_campaign(
                history_df, product["product_id"], customer["customer_id"]
            ):
                duplicates_skipped += 1
                continue

            selected_customers.append(customer)
            seen_pairs.add(pair)

        # Create a campaign for each selected customer.
        for customer in selected_customers:
            strategy, discount, units, reason = decide_strategy(
                product, customer, traffic_level
            )

            # Never estimate more units than the available stock.
            units = min(units, int(product["quantity"]))

            original_price = round(float(product["price"]), 2)
            cost_price = round(float(product["cost_price"]), 2)
            selling_price = round(
                original_price * (1 - discount / 100), 2
            )

            # Final safety check: selling price must not be below cost.
            if selling_price < cost_price:
                strategy = "Notification without discount"
                discount = 0
                units = 1
                selling_price = original_price

            message = generate_campaign_message(
                product, customer, strategy, discount
            )

            new_campaigns.append({
                "campaign_id": f"CMP-{next_number:03d}",
                "campaign_date": today,
                "product_id": product["product_id"],
                "product_name": product["product_name"],
                "customer_id": customer["customer_id"],
                "customer_name": customer["customer_name"],
                "expiry_urgency": product["expiry_urgency"],
                "selected_strategy": strategy,
                "discount_percentage": discount,
                "original_price": original_price,
                "cost_price": cost_price,
                "expected_selling_price": selling_price,
                "expected_profit": round(
                    (selling_price - cost_price) * units, 2
                ),
                "estimated_units": units,
                "estimated_revenue": round(selling_price * units, 2),
                "reason": reason,
                "campaign_message": message,
                "status": "Generated (In-App)"
            })

            next_number += 1

    # Save only newly generated campaigns.
    if new_campaigns:
        save_campaign_records(new_campaigns)

    return {
        "expiry_window_days": expiry_window_days,
        "traffic_level": traffic_level,
        "expiring_products_found": len(expiring_products),
        "new_campaigns_created": len(new_campaigns),
        "duplicates_skipped": duplicates_skipped,
        "new_campaigns": new_campaigns
    }

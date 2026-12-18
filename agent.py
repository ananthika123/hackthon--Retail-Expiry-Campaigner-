"""agent.py - Finds expiring products and creates profit-safe campaigns."""

from datetime import date
import pandas as pd

from data_handler import (
    datasets_ready,
    get_next_campaign_number,
    load_data,
    save_campaign_records
)

# Estimated cost to the store for each bonus loyalty point (in ₹).
LOYALTY_POINT_COST = 0.25


def calculate_days_to_expiry(expiry_date_value):
    """Calculate how many days remain before a product expires."""
    expiry_date = pd.to_datetime(expiry_date_value).date()
    return (expiry_date - date.today()).days


def get_expiry_urgency(days_left):
    """Assign an urgency label; items expiring within 1 day are Highly Urgent."""
    if days_left < 0:
        return "Expired"
    if days_left <= 1:
        return "Highly Urgent"
    if days_left <= 4:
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
    """Find products in stock that expire within the selected expiry window."""
    enriched = enrich_inventory_with_expiry(inventory_df)

    # Exclude out-of-stock items, already expired items, and items outside the window.
    expiring = enriched[
        (enriched["quantity"] > 0)
        & (enriched["days_left"] >= 0)
        & (enriched["days_left"] <= expiry_window_days)
    ].copy()

    # Process the most urgent and highest-stock items first.
    expiring = expiring.sort_values(
        by=["days_left", "quantity"], ascending=[True, False]
    )
    return expiring.to_dict("records")


def calculate_customer_match_score(product, customer, traffic_level):
    """Score customers by purchase frequency, loyalty, sensitivity, and urgency."""
    frequency_points = {"High": 4, "Medium": 3, "Low": 2}
    loyalty_points = {"Platinum": 4, "Gold": 3, "Silver": 2, "Bronze": 1}
    sensitivity_points = {"High": 5, "Medium": 3, "Low": 1}

    score = (
        frequency_points.get(customer["purchase_frequency"], 1)
        + loyalty_points.get(customer["loyalty_tier"], 1)
        + sensitivity_points.get(customer["discount_sensitivity"], 1)
    )

    if traffic_level == "Low":
        if customer["purchase_frequency"] == "Low":
            score += 2
        if customer["discount_sensitivity"] == "High":
            score += 2

    if product["expiry_urgency"] in ["Highly Urgent", "High"] and int(product["quantity"]) >= 20:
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
    """Find the highest discount <= target_percentage keeping selling price >= cost."""
    if price <= 0 or price <= cost_price or target_percentage <= 0:
        return 0

    maximum_discount = min(
        int(target_percentage),
        int(((price - cost_price) / price) * 100)
    )

    # Verify after 2-decimal rounding so selling price never drops below cost.
    for discount in range(maximum_discount, -1, -1):
        selling_price = round(price * (1 - discount / 100), 2)
        if selling_price >= round(cost_price, 2):
            return discount
    return 0


def get_safe_bonus_points(price, cost_price, max_reward_cost_limit, urgency, loyalty):
    """
    Choose bonus loyalty points only if reward cost is within both
    max_reward_cost_limit and the product's profit margin (no loss).
    """
    margin = round(float(price) - float(cost_price), 2)
    limit = round(float(max_reward_cost_limit), 2)

    if margin <= 0 or limit <= 0:
        return 0, 0.0

    # Preferred point tiers based on urgency and customer loyalty.
    if urgency == "Highly Urgent" or loyalty in ["Gold", "Platinum"]:
        candidate_points = [30, 20, 10]
    else:
        candidate_points = [20, 10]

    for points in candidate_points:
        reward_cost = round(points * LOYALTY_POINT_COST, 2)
        if reward_cost <= limit and round(margin - reward_cost, 2) >= 0:
            return points, reward_cost

    return 0, 0.0


def decide_strategy(
    product,
    customer,
    traffic_level="Low",
    max_reward_cost_limit=5.0
):
    """
    Select the best profit-safe strategy:
    1. Safe Discount
    2. Bonus Loyalty Points (when discount is not safe)
    3. Urgent Message Without Reward (when neither discount nor points is safe)
    Returns: (strategy, discount_pct, bonus_points, reward_cost, units, reason)
    """
    urgency = product["expiry_urgency"]
    days_left = int(product["days_left"])
    quantity = int(product["quantity"])
    price = round(float(product["price"]), 2)
    cost = round(float(product["cost_price"]), 2)

    frequency = customer["purchase_frequency"]
    loyalty = customer["loyalty_tier"]
    sensitivity = customer["discount_sensitivity"]

    customer_info = (
        f"{customer['customer_name']} ({loyalty} loyalty, "
        f"{frequency} frequency, {sensitivity} sensitivity)"
    )
    product_info = (
        f"{product['product_name']} ({urgency}, {days_left} day(s) left, "
        f"{quantity} unit(s) in stock)"
    )

    if traffic_level == "Low":
        traffic_note = "Low store traffic supports an extra incentive."
    elif traffic_level == "High":
        traffic_note = "High store traffic reduces the need for deep discounts."
    else:
        traffic_note = "Store traffic is normal."

    # Check maximum possible discount without selling below cost price.
    max_safe_discount = get_safe_discount(price, cost, 100)

    # Strategy 1: Safe Discount (only when at least a 5% discount is safe).
    if max_safe_discount >= 5:
        base_target = {"Highly Urgent": 15, "High": 10, "Medium": 6}.get(urgency, 6)

        if sensitivity == "High":
            base_target += 5
        elif sensitivity == "Medium":
            base_target += 2
        else:
            base_target -= 4

        if loyalty in ["Gold", "Platinum"] and frequency == "High" and sensitivity == "Low":
            base_target = min(base_target, 6)

        if quantity < 10:
            base_target = min(base_target, 8)
        elif quantity >= 25 and urgency == "Highly Urgent" and sensitivity == "High":
            base_target += 5

        if traffic_level == "Low":
            base_target += 2
        elif traffic_level == "High":
            base_target -= 2

        target_discount = max(5, min(25, base_target))
        safe_discount = get_safe_discount(price, cost, target_discount)

        if safe_discount >= 5:
            units = 2 if (quantity >= 25 and urgency in ["Highly Urgent", "High"]) else 1
            reason = (
                f"Selected Safe Discount ({safe_discount}%): {product_info} has sufficient margin "
                f"(Price ₹{price:.2f} vs Cost ₹{cost:.2f}, max safe {max_safe_discount}%). "
                f"Tailored for {customer_info}. {traffic_note}"
            )
            return ("Safe Discount", safe_discount, 0, 0.0, units, reason)

    # Strategy 2: Bonus Loyalty Points (checked when discount is not safe).
    bonus_points, reward_cost = get_safe_bonus_points(
        price, cost, max_reward_cost_limit, urgency, loyalty
    )
    if bonus_points > 0:
        reason = (
            f"Selected Bonus Loyalty Points ({bonus_points} pts, est. reward cost ₹{reward_cost:.2f}): "
            f"A percentage discount is not safe on {product_info} (Price ₹{price:.2f} vs Cost ₹{cost:.2f}), "
            f"but {bonus_points} bonus points stay within the ₹{float(max_reward_cost_limit):.2f} reward limit "
            f"without causing a loss for {customer_info}."
        )
        return ("Bonus Loyalty Points", 0, bonus_points, reward_cost, 1, reason)

    # Strategy 3: Urgent Message Without Reward (when neither discount nor points is safe).
    reason = (
        f"Selected Urgent Message Without Reward: Margin on {product_info} "
        f"(Price ₹{price:.2f} vs Cost ₹{cost:.2f}) is too small for a safe discount or bonus points "
        f"within the ₹{float(max_reward_cost_limit):.2f} limit. Sent a zero-cost urgent alert to {customer_info}."
    )
    return ("Urgent Message Without Reward", 0, 0, 0.0, 1, reason)


def generate_campaign_message(
    product,
    customer,
    strategy,
    discount_percentage=0,
    bonus_points=0,
    include_expiry_date=False
):
    """Create a personalized in-app campaign message without forcing expiry dates."""
    first_name = str(customer["customer_name"]).split()[0]
    product_name = product["product_name"]
    price = round(float(product["price"]), 2)
    selling_price = round(price * (1 - discount_percentage / 100), 2)
    urgency_tag = "today" if product.get("expiry_urgency") == "Highly Urgent" else "soon"
    expiry_note = f" (best before {product['expiry_date']})" if include_expiry_date and product.get("expiry_date") else ""

    if strategy == "Safe Discount":
        return (
            f"Hi {first_name}! Grab {product_name}{expiry_note} at {discount_percentage}% off — "
            f"now ₹{selling_price:.2f} instead of ₹{price:.2f}. Visit our store {urgency_tag} before stocks run out!"
        )

    if strategy == "Bonus Loyalty Points":
        return (
            f"Hi {first_name}! Pick up fresh {product_name}{expiry_note} at ₹{price:.2f} and earn "
            f"{bonus_points} bonus loyalty points on your purchase. Stop by {urgency_tag}!"
        )

    return (
        f"Hi {first_name}! Fresh {product_name}{expiry_note} is available in limited stock at ₹{price:.2f}. "
        f"Visit our store {urgency_tag} before this batch sells out!"
    )


def run_campaign_agent(
    expiry_window_days=7,
    max_customers_per_product=2,
    traffic_level="Low",
    max_reward_cost_limit=5.0
):
    """Run the complete workflow: scan, match, choose profit-safe offer, and save history."""
    empty_result = {
        "expiry_window_days": expiry_window_days,
        "traffic_level": traffic_level,
        "max_reward_cost_limit": round(float(max_reward_cost_limit), 2),
        "expiring_products_found": 0,
        "new_campaigns_created": 0,
        "duplicates_skipped": 0,
        "new_campaigns": []
    }

    if not datasets_ready():
        return empty_result

    inventory_df, customers_df, history_df = load_data()
    if inventory_df.empty or customers_df.empty:
        return empty_result

    expiring_products = scan_inventory(inventory_df, expiry_window_days)

    new_campaigns = []
    duplicates_skipped = 0
    seen_pairs = set()
    next_number = get_next_campaign_number(history_df)
    today = date.today().strftime("%Y-%m-%d")

    for product in expiring_products:
        category = str(product["category"]).strip().lower()
        matching_customers = customers_df[
            customers_df["preferred_category"].astype(str).str.strip().str.lower() == category
        ].copy()

        candidates = []
        for _, row in matching_customers.iterrows():
            customer = row.to_dict()
            customer["match_score"] = calculate_customer_match_score(
                product, customer, traffic_level
            )
            candidates.append(customer)

        candidates.sort(key=lambda c: c["match_score"], reverse=True)

        selected_customers = []
        for customer in candidates[:max_customers_per_product]:
            pair = (str(product["product_id"]), str(customer["customer_id"]))
            if pair in seen_pairs or has_existing_campaign(
                history_df, product["product_id"], customer["customer_id"]
            ):
                duplicates_skipped += 1
                continue
            selected_customers.append(customer)
            seen_pairs.add(pair)

        for customer in selected_customers:
            strategy, discount, bonus_pts, reward_cost, units, reason = decide_strategy(
                product, customer, traffic_level, max_reward_cost_limit
            )

            units = min(units, int(product["quantity"]))
            original_price = round(float(product["price"]), 2)
            cost_price = round(float(product["cost_price"]), 2)
            selling_price = round(original_price * (1 - discount / 100), 2)
            total_reward_cost = round(reward_cost * units, 2)
            expected_profit = round(((selling_price - cost_price) * units) - total_reward_cost, 2)

            # Final profit-protection safety check: never create an estimated loss.
            if selling_price < cost_price or expected_profit < 0:
                strategy = "Urgent Message Without Reward"
                discount = 0
                bonus_pts = 0
                total_reward_cost = 0.0
                units = 1
                selling_price = original_price
                expected_profit = round(original_price - cost_price, 2)

            # Include expiry date only on Highly Urgent items when useful (never mandatory).
            include_date = (product["expiry_urgency"] == "Highly Urgent") and (units == 1)
            message = generate_campaign_message(
                product, customer, strategy, discount, bonus_pts, include_expiry_date=include_date
            )

            new_campaigns.append({
                "campaign_id": f"CMP-{next_number:03d}",
                "campaign_date": today,
                "product_id": product["product_id"],
                "product_name": product["product_name"],
                "expiry_date": str(product.get("expiry_date", "")),
                "customer_id": customer["customer_id"],
                "customer_name": customer["customer_name"],
                "expiry_urgency": product["expiry_urgency"],
                "selected_strategy": strategy,
                "discount_percentage": discount,
                "bonus_points": bonus_pts,
                "reward_cost": total_reward_cost,
                "original_price": original_price,
                "cost_price": cost_price,
                "expected_selling_price": selling_price,
                "expected_profit": expected_profit,
                "estimated_units": units,
                "estimated_revenue": round(selling_price * units, 2),
                "reason": reason,
                "campaign_message": message,
                "status": "Generated (In-App)"
            })
            next_number += 1

    if new_campaigns:
        save_campaign_records(new_campaigns)

    return {
        "expiry_window_days": expiry_window_days,
        "traffic_level": traffic_level,
        "max_reward_cost_limit": round(float(max_reward_cost_limit), 2),
        "expiring_products_found": len(expiring_products),
        "new_campaigns_created": len(new_campaigns),
        "duplicates_skipped": duplicates_skipped,
        "new_campaigns": new_campaigns
    }

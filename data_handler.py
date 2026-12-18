"""data_handler.py - Handles uploaded CSV files and campaign history."""

import os
import pandas as pd

# Find the folder that contains this Python file.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Set the paths for all project data files.
DATA_DIR = os.path.join(BASE_DIR, "data")
INVENTORY_FILE = os.path.join(DATA_DIR, "inventory.csv")
CUSTOMERS_FILE = os.path.join(DATA_DIR, "customers.csv")
HISTORY_FILE = os.path.join(DATA_DIR, "campaign_history.csv")

# Required columns in the Inventory CSV.
INVENTORY_COLUMNS = [
    "product_id", "product_name", "category", "quantity",
    "price", "cost_price", "expiry_date"
]

# Required columns in the Customer CSV.
CUSTOMER_COLUMNS = [
    "customer_id", "customer_name", "preferred_category",
    "purchase_frequency", "loyalty_tier", "discount_sensitivity"
]

# Required columns in the Campaign History CSV.
HISTORY_COLUMNS = [
    "campaign_id", "campaign_date", "product_id", "product_name",
    "customer_id", "customer_name", "expiry_urgency", "selected_strategy",
    "discount_percentage", "original_price", "cost_price",
    "expected_selling_price", "expected_profit", "estimated_units",
    "estimated_revenue", "reason", "campaign_message", "status"
]


def create_data_folder():
    """Create the data folder if it is not already available."""
    os.makedirs(DATA_DIR, exist_ok=True)


def datasets_ready():
    """Check whether both required CSV files have been uploaded."""
    return os.path.exists(INVENTORY_FILE) and os.path.exists(CUSTOMERS_FILE)


def ensure_history_file_exists():
    """Create an empty history file when there are no previous campaigns."""
    create_data_folder()

    if not os.path.exists(HISTORY_FILE):
        pd.DataFrame(columns=HISTORY_COLUMNS).to_csv(HISTORY_FILE, index=False)


def clean_column_name(name):
    """Convert headers such as Product ID into product_id."""
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def has_blank_values(series):
    """Check whether a column contains missing or empty values."""
    return series.isna().any() or series.astype(str).str.strip().eq("").any()


def load_data():
    """Load the uploaded inventory, customers, and saved campaign history."""
    ensure_history_file_exists()

    # Load inventory and customers if their files exist.
    if os.path.exists(INVENTORY_FILE):
        inventory_df = pd.read_csv(INVENTORY_FILE)
    else:
        inventory_df = pd.DataFrame(columns=INVENTORY_COLUMNS)

    if os.path.exists(CUSTOMERS_FILE):
        customers_df = pd.read_csv(CUSTOMERS_FILE)
    else:
        customers_df = pd.DataFrame(columns=CUSTOMER_COLUMNS)

    # Load previous campaign records.
    history_df = pd.read_csv(HISTORY_FILE)

    # Add missing columns so older history files can still be read.
    for column in HISTORY_COLUMNS:
        if column not in history_df.columns:
            history_df[column] = ""

    # Convert money and percentage columns into numbers.
    number_columns = [
        "discount_percentage", "original_price", "cost_price",
        "expected_selling_price", "expected_profit", "estimated_revenue"
    ]

    for column in number_columns:
        history_df[column] = pd.to_numeric(
            history_df[column], errors="coerce"
        ).fillna(0)

    # Convert estimated units into whole numbers.
    history_df["estimated_units"] = pd.to_numeric(
        history_df["estimated_units"], errors="coerce"
    ).fillna(1).astype(int)

    return inventory_df, customers_df, history_df[HISTORY_COLUMNS]


def get_next_campaign_number(history_df):
    """Find the next campaign number, for example CMP-012."""
    if history_df.empty:
        return 1

    numbers = []

    for campaign_id in history_df["campaign_id"].astype(str):
        if campaign_id.startswith("CMP-"):
            number = campaign_id.replace("CMP-", "")
            if number.isdigit():
                numbers.append(int(number))

    return max(numbers, default=0) + 1


def save_campaign_records(new_records):
    """Append new campaigns without deleting older campaign history."""
    if not new_records:
        return

    _, _, old_history = load_data()
    new_history = pd.DataFrame(new_records).reindex(columns=HISTORY_COLUMNS)

    # Keep old and new records together.
    all_history = pd.concat([old_history, new_history], ignore_index=True)
    all_history.to_csv(HISTORY_FILE, index=False)


def update_campaign_status(campaign_id, new_status):
    """Change the status of one saved campaign."""
    _, _, history_df = load_data()

    matching_rows = history_df["campaign_id"].astype(str) == str(campaign_id)

    if not matching_rows.any():
        return False

    history_df.loc[matching_rows, "status"] = new_status
    history_df.to_csv(HISTORY_FILE, index=False)
    return True


def validate_and_prepare_inventory_csv(uploaded_df):
    """Check and clean the uploaded Inventory CSV."""
    if uploaded_df is None or uploaded_df.empty:
        return None, "The Inventory CSV file is empty."

    # Standardize the uploaded column names.
    df = uploaded_df.copy()
    df.columns = [clean_column_name(column) for column in df.columns]

    missing = [column for column in INVENTORY_COLUMNS if column not in df.columns]
    if missing:
        return None, f"Missing Inventory columns: {', '.join(missing)}"

    # Keep only the columns needed by this project.
    df = df[INVENTORY_COLUMNS].copy()

    # Do not accept missing values in required columns.
    for column in INVENTORY_COLUMNS:
        if has_blank_values(df[column]):
            return None, f"Column '{column}' contains blank values."

    # Clean text columns.
    for column in ["product_id", "product_name", "category"]:
        df[column] = df[column].astype(str).str.strip()

    # Product IDs must be unique.
    if df["product_id"].duplicated().any():
        return None, "Duplicate Product_ID values found."

    # Check that quantity and prices are numbers.
    for column in ["quantity", "price", "cost_price"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[["quantity", "price", "cost_price"]].isna().any().any():
        return None, "Quantity, Price, and Cost_Price must contain valid numbers."

    if (df["quantity"] < 0).any() or (df["quantity"] % 1 != 0).any():
        return None, "Quantity must be a whole number greater than or equal to zero."

    if (df["price"] <= 0).any() or (df["cost_price"] < 0).any():
        return None, "Price must be above zero and Cost_Price cannot be negative."

    if (df["cost_price"] > df["price"]).any():
        return None, "Cost_Price cannot be greater than Price."

    # Check and standardize expiry dates.
    dates = pd.to_datetime(df["expiry_date"], errors="coerce")
    if dates.isna().any():
        return None, "Expiry_Date contains invalid date values."

    df["quantity"] = df["quantity"].astype(int)
    df["price"] = df["price"].round(2)
    df["cost_price"] = df["cost_price"].round(2)
    df["expiry_date"] = dates.dt.strftime("%Y-%m-%d")

    return df, None


def validate_and_prepare_customer_csv(uploaded_df):
    """Check and clean the uploaded Customer CSV."""
    if uploaded_df is None or uploaded_df.empty:
        return None, "The Customer CSV file is empty."

    # Standardize the uploaded column names.
    df = uploaded_df.copy()
    df.columns = [clean_column_name(column) for column in df.columns]

    # Accept either Loyalty_Level or loyalty_tier.
    if "loyalty_tier" not in df.columns and "loyalty_level" in df.columns:
        df = df.rename(columns={"loyalty_level": "loyalty_tier"})

    missing = [column for column in CUSTOMER_COLUMNS if column not in df.columns]
    if missing:
        return None, f"Missing Customer columns: {', '.join(missing)}"

    df = df[CUSTOMER_COLUMNS].copy()

    # Check for blank values and remove extra spaces.
    for column in CUSTOMER_COLUMNS:
        if has_blank_values(df[column]):
            return None, f"Column '{column}' contains blank values."
        df[column] = df[column].astype(str).str.strip()

    # Customer IDs must be unique.
    if df["customer_id"].duplicated().any():
        return None, "Duplicate Customer_ID values found."

    # Make customer preference values consistent.
    df["purchase_frequency"] = df["purchase_frequency"].str.title()
    df["loyalty_tier"] = df["loyalty_tier"].str.title()
    df["discount_sensitivity"] = df["discount_sensitivity"].str.title()

    allowed_values = {
        "purchase_frequency": ["High", "Medium", "Low"],
        "loyalty_tier": ["Platinum", "Gold", "Silver", "Bronze"],
        "discount_sensitivity": ["High", "Medium", "Low"]
    }

    # Reject values that are not in the allowed lists.
    for column, allowed in allowed_values.items():
        if not df[column].isin(allowed).all():
            return None, f"Invalid value in {column}. Allowed values: {', '.join(allowed)}."

    return df, None


def save_uploaded_datasets(clean_inventory_df, clean_customers_df):
    """Save both validated files and keep the old campaign history."""
    create_data_folder()

    clean_inventory_df.to_csv(INVENTORY_FILE, index=False)
    clean_customers_df.to_csv(CUSTOMERS_FILE, index=False)

    # This creates history only if it does not already exist.
    ensure_history_file_exists()

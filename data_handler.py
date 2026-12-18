"""data_handler.py - Handles uploaded CSV files and per-dataset campaign history."""

import hashlib
import json
import os
from datetime import datetime
import pandas as pd

# Find the folder that contains this Python file.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Set the paths for all project data files.
DATA_DIR = os.path.join(BASE_DIR, "data")
SAVED_DATASETS_DIR = os.path.join(DATA_DIR, "saved_datasets")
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

# Required columns in the Campaign History CSV (includes dataset_id for isolation).
HISTORY_COLUMNS = [
    "dataset_id", "campaign_id", "campaign_date", "product_id", "product_name",
    "expiry_date", "customer_id", "customer_name", "expiry_urgency",
    "selected_strategy", "discount_percentage", "bonus_points", "reward_cost",
    "original_price", "cost_price", "expected_selling_price", "expected_profit",
    "estimated_units", "estimated_revenue", "reason", "campaign_message", "status"
]


def create_data_folder():
    """Create the data and saved_datasets folders if not already available."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(SAVED_DATASETS_DIR, exist_ok=True)


def datasets_ready():
    """Check whether both required CSV files have been uploaded."""
    return os.path.exists(INVENTORY_FILE) and os.path.exists(CUSTOMERS_FILE)


def ensure_history_file_exists():
    """Create a valid campaign history CSV if it is missing or empty."""
    create_data_folder()
    if not os.path.exists(HISTORY_FILE) or os.path.getsize(HISTORY_FILE) == 0:
        pd.DataFrame(columns=HISTORY_COLUMNS).to_csv(HISTORY_FILE, index=False)


def clean_column_name(name):
    """Convert headers such as Product ID into product_id."""
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def has_blank_values(series):
    """Check whether a column contains missing or empty values."""
    return series.isna().any() or series.astype(str).str.strip().eq("").any()


def get_dataset_id(inventory_df, customers_df):
    """Generate a stable ID from normalized inventory and customer CSV content."""
    if inventory_df is None or customers_df is None or inventory_df.empty or customers_df.empty:
        return ""

    inv = inventory_df.reindex(columns=INVENTORY_COLUMNS).copy()
    cust = customers_df.reindex(columns=CUSTOMER_COLUMNS).copy()

    inv["product_id"] = inv["product_id"].astype(str).str.strip()
    cust["customer_id"] = cust["customer_id"].astype(str).str.strip()

    inv = inv.sort_values("product_id").reset_index(drop=True)
    cust = cust.sort_values("customer_id").reset_index(drop=True)

    payload = inv.to_csv(index=False) + "\n---\n" + cust.to_csv(index=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"ds_{digest}"


def _read_active_csv_pair():
    """Read raw active inventory.csv and customers.csv without filtering history."""
    if os.path.exists(INVENTORY_FILE):
        inventory_df = pd.read_csv(INVENTORY_FILE)
    else:
        inventory_df = pd.DataFrame(columns=INVENTORY_COLUMNS)

    if os.path.exists(CUSTOMERS_FILE):
        customers_df = pd.read_csv(CUSTOMERS_FILE)
    else:
        customers_df = pd.DataFrame(columns=CUSTOMER_COLUMNS)

    return inventory_df, customers_df


def register_dataset_snapshot(inventory_df, customers_df, label=None):
    """Save a reusable copy of a dataset pair under data/saved_datasets/<dataset_id>/."""
    dataset_id = get_dataset_id(inventory_df, customers_df)
    if not dataset_id:
        return ""

    create_data_folder()
    ds_folder = os.path.join(SAVED_DATASETS_DIR, dataset_id)
    os.makedirs(ds_folder, exist_ok=True)

    inventory_df.to_csv(os.path.join(ds_folder, "inventory.csv"), index=False)
    customers_df.to_csv(os.path.join(ds_folder, "customers.csv"), index=False)

    meta_path = os.path.join(ds_folder, "meta.json")
    existing_label = None
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                existing_label = json.load(fh).get("label")
        except Exception:
            existing_label = None

    final_label = label or existing_label or f"Dataset {dataset_id[-6:]} ({len(inventory_df)} products, {len(customers_df)} customers)"
    meta = {
        "dataset_id": dataset_id,
        "label": final_label,
        "products": int(len(inventory_df)),
        "customers": int(len(customers_df)),
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    return dataset_id


def list_saved_datasets():
    """Return metadata dicts for all previously uploaded datasets."""
    create_data_folder()
    entries = []
    for name in sorted(os.listdir(SAVED_DATASETS_DIR)):
        meta_path = os.path.join(SAVED_DATASETS_DIR, name, "meta.json")
        inv_path = os.path.join(SAVED_DATASETS_DIR, name, "inventory.csv")
        cust_path = os.path.join(SAVED_DATASETS_DIR, name, "customers.csv")
        if os.path.exists(meta_path) and os.path.exists(inv_path) and os.path.exists(cust_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as fh:
                    entries.append(json.load(fh))
            except Exception:
                pass
    entries.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
    return entries


def switch_active_dataset(dataset_id):
    """Load a previously saved dataset pair into the active CSV files without altering histories."""
    ds_folder = os.path.join(SAVED_DATASETS_DIR, str(dataset_id))
    inv_path = os.path.join(ds_folder, "inventory.csv")
    cust_path = os.path.join(ds_folder, "customers.csv")
    if not (os.path.exists(inv_path) and os.path.exists(cust_path)):
        return False

    inv_df = pd.read_csv(inv_path)
    cust_df = pd.read_csv(cust_path)
    inv_df.to_csv(INVENTORY_FILE, index=False)
    cust_df.to_csv(CUSTOMERS_FILE, index=False)
    return True


def _load_full_history_df():
    """Read the full campaign_history.csv across all datasets and normalize schema."""
    ensure_history_file_exists()
    try:
        if os.path.getsize(HISTORY_FILE) > 0:
            history_df = pd.read_csv(HISTORY_FILE)
        else:
            history_df = pd.DataFrame(columns=HISTORY_COLUMNS)
    except pd.errors.EmptyDataError:
        history_df = pd.DataFrame(columns=HISTORY_COLUMNS)

    for column in HISTORY_COLUMNS:
        if column not in history_df.columns:
            history_df[column] = ""

    history_df["dataset_id"] = history_df["dataset_id"].fillna("").astype(str).str.strip()

    number_columns = [
        "discount_percentage", "reward_cost", "original_price", "cost_price",
        "expected_selling_price", "expected_profit", "estimated_revenue"
    ]
    for column in number_columns:
        history_df[column] = pd.to_numeric(history_df[column], errors="coerce").fillna(0.0)

    for int_column, default_val in [("estimated_units", 1), ("bonus_points", 0)]:
        history_df[int_column] = pd.to_numeric(
            history_df[int_column], errors="coerce"
        ).fillna(default_val).astype(int)

    return history_df[HISTORY_COLUMNS]


def _migrate_legacy_history(full_history_df, active_dataset_id):
    """Assign any legacy rows missing dataset_id to the current dataset without losing history."""
    if full_history_df.empty or not active_dataset_id:
        return full_history_df

    unassigned = full_history_df["dataset_id"].eq("")
    if unassigned.any():
        migrated = full_history_df.copy()
        migrated.loc[unassigned, "dataset_id"] = active_dataset_id
        migrated.to_csv(HISTORY_FILE, index=False)
        return migrated

    return full_history_df


def get_active_dataset_id():
    """Return the dataset_id of the currently active inventory and customer CSVs."""
    inventory_df, customers_df = _read_active_csv_pair()
    return get_dataset_id(inventory_df, customers_df)


def load_data():
    """Load active inventory, active customers, and ONLY that dataset's campaign history."""
    ensure_history_file_exists()
    inventory_df, customers_df = _read_active_csv_pair()
    full_history_df = _load_full_history_df()

    active_id = get_dataset_id(inventory_df, customers_df)
    if active_id:
        register_dataset_snapshot(inventory_df, customers_df)
        full_history_df = _migrate_legacy_history(full_history_df, active_id)
        dataset_history_df = full_history_df[full_history_df["dataset_id"] == active_id].copy()
    else:
        dataset_history_df = pd.DataFrame(columns=HISTORY_COLUMNS)

    return inventory_df, customers_df, dataset_history_df[HISTORY_COLUMNS]


def get_next_campaign_number(history_df=None):
    """Find the next globally unique campaign number across all saved histories."""
    full_history_df = _load_full_history_df()
    if full_history_df.empty:
        return 1

    numbers = []
    for campaign_id in full_history_df["campaign_id"].astype(str):
        if campaign_id.startswith("CMP-"):
            number = campaign_id.replace("CMP-", "")
            if number.isdigit():
                numbers.append(int(number))

    return max(numbers, default=0) + 1


def save_campaign_records(new_records):
    """Append new campaigns to the active dataset's history without altering other datasets."""
    if not new_records:
        return

    active_id = get_active_dataset_id()
    full_history_df = _load_full_history_df()
    full_history_df = _migrate_legacy_history(full_history_df, active_id)

    tagged_records = []
    for rec in new_records:
        row = dict(rec)
        row["dataset_id"] = row.get("dataset_id") or active_id
        tagged_records.append(row)

    new_history = pd.DataFrame(tagged_records).reindex(columns=HISTORY_COLUMNS)
    all_history = pd.concat([full_history_df, new_history], ignore_index=True)

    create_data_folder()
    all_history.to_csv(HISTORY_FILE, index=False)


def update_campaign_status(campaign_id, new_status):
    """Update status for one campaign belonging to the active dataset."""
    active_id = get_active_dataset_id()
    full_history_df = _load_full_history_df()
    if full_history_df.empty:
        return False

    if active_id:
        matching_rows = (
            (full_history_df["campaign_id"].astype(str) == str(campaign_id))
            & (full_history_df["dataset_id"].astype(str) == str(active_id))
        )
    else:
        matching_rows = full_history_df["campaign_id"].astype(str) == str(campaign_id)

    if not matching_rows.any():
        return False

    full_history_df.loc[matching_rows, "status"] = new_status
    full_history_df.to_csv(HISTORY_FILE, index=False)
    return True


def validate_and_prepare_inventory_csv(uploaded_df):
    """Check and clean the uploaded Inventory CSV."""
    if uploaded_df is None or uploaded_df.empty:
        return None, "The Inventory CSV file is empty."

    df = uploaded_df.copy()
    df.columns = [clean_column_name(column) for column in df.columns]

    missing = [column for column in INVENTORY_COLUMNS if column not in df.columns]
    if missing:
        return None, f"Missing Inventory columns: {', '.join(missing)}"

    df = df[INVENTORY_COLUMNS].copy()

    for column in INVENTORY_COLUMNS:
        if has_blank_values(df[column]):
            return None, f"Column '{column}' contains blank values."

    for column in ["product_id", "product_name", "category"]:
        df[column] = df[column].astype(str).str.strip()

    if df["product_id"].duplicated().any():
        return None, "Duplicate Product_ID values found."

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

    df = uploaded_df.copy()
    df.columns = [clean_column_name(column) for column in df.columns]

    if "loyalty_tier" not in df.columns and "loyalty_level" in df.columns:
        df = df.rename(columns={"loyalty_level": "loyalty_tier"})

    missing = [column for column in CUSTOMER_COLUMNS if column not in df.columns]
    if missing:
        return None, f"Missing Customer columns: {', '.join(missing)}"

    df = df[CUSTOMER_COLUMNS].copy()

    for column in CUSTOMER_COLUMNS:
        if has_blank_values(df[column]):
            return None, f"Column '{column}' contains blank values."
        df[column] = df[column].astype(str).str.strip()

    if df["customer_id"].duplicated().any():
        return None, "Duplicate Customer_ID values found."

    df["purchase_frequency"] = df["purchase_frequency"].str.title()
    df["loyalty_tier"] = df["loyalty_tier"].str.title()
    df["discount_sensitivity"] = df["discount_sensitivity"].str.title()

    allowed_values = {
        "purchase_frequency": ["High", "Medium", "Low"],
        "loyalty_tier": ["Platinum", "Gold", "Silver", "Bronze"],
        "discount_sensitivity": ["High", "Medium", "Low"]
    }

    for column, allowed in allowed_values.items():
        if not df[column].isin(allowed).all():
            return None, f"Invalid value in {column}. Allowed values: {', '.join(allowed)}."

    return df, None


def save_uploaded_datasets(clean_inventory_df, clean_customers_df, label=None):
    """
    Preserve any previous dataset + legacy history first, then save the newly
    uploaded files as active CSVs and register their snapshot.
    """
    create_data_folder()
    ensure_history_file_exists()

    # Preserve existing active dataset and migrate any legacy history before switching.
    if datasets_ready():
        prev_inv, prev_cust = _read_active_csv_pair()
        prev_id = register_dataset_snapshot(prev_inv, prev_cust)
        if prev_id:
            full_hist = _load_full_history_df()
            _migrate_legacy_history(full_hist, prev_id)

    clean_inventory_df.to_csv(INVENTORY_FILE, index=False)
    clean_customers_df.to_csv(CUSTOMERS_FILE, index=False)
    return register_dataset_snapshot(clean_inventory_df, clean_customers_df, label=label)

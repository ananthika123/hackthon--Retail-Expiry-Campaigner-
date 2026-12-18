# Retail Expiry Campaigner

**Hackathon:** Cymonic Agentic Workforce Hackathon  
**Built with:** Python, Streamlit, Pandas, and local CSV files.

## 1. Project Overview

**Retail Expiry Campaigner** helps retail stores reduce perishable product waste and boost store profit margins. When the app opens for the first time, users upload their own **Inventory CSV** and **Customer CSV** files (no default sample data is created automatically). Once uploaded, the data is saved locally and loaded automatically on future restarts.

## 2. Project Structure

```text
retail_expiry_campaigner/
├── app.py              # Green-and-white Streamlit UI (Welcome Upload, Dashboard, Agent, Results, Reports)
├── agent.py            # AI Campaign Agent (expiry scan, customer matching, safe discounts, messages)
├── data_handler.py     # CSV validation and local persistence (inventory.csv, customers.csv, campaign_history.csv)
├── data/               # Created when user uploads CSVs and generates campaigns
├── requirements.txt
└── README.md
```

## 3. Required CSV Columns

- **Inventory CSV:** `Product_ID`, `Product_Name`, `Category`, `Quantity`, `Price`, `Cost_Price`, `Expiry_Date`
- **Customer CSV:** `Customer_ID`, `Customer_Name`, `Preferred_Category`, `Purchase_Frequency`, `Loyalty_Level`, `Discount_Sensitivity`

## 4. How to Run Locally

```powershell
cd retail_expiry_campaigner
pip install -r requirements.txt
streamlit run app.py
```

*(On Windows with the Python Launcher, use `py -m pip install -r requirements.txt` and `py -m streamlit run app.py`.)*

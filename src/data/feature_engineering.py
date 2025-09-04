import pandas as pd

def add_ratio_features(df):
    df['sales_to_forecast'] = df['sales_1_month'] / (df['forecast_3_month'] + 1e-6)
    df['inventory_to_sales'] = df['national_inv'] / (df['sales_1_month'] + 1e-6)
    return df

def add_risk_scores(df):
    # Example: supplier risk score
    df['supplier_risk'] = (1 - df['perf_6_month_avg']) * df['lead_time']
    return df

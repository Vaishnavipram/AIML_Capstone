"""
generate_data.py - Generates synthetic historical sales data for forecasting
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_sales_data(n_products=10, days=730, seed=42):
    np.random.seed(seed)
    records = []
    products = [
        {"id": f"P{str(i+1).zfill(3)}", "name": name, "category": cat}
        for i, (name, cat) in enumerate([
            ("Wireless Headphones",  "Electronics"),
            ("Running Shoes",        "Footwear"),
            ("Coffee Maker",         "Appliances"),
            ("Yoga Mat",             "Fitness"),
            ("Laptop Stand",         "Electronics"),
            ("Water Bottle",         "Fitness"),
            ("Desk Lamp",            "Appliances"),
            ("Backpack",             "Accessories"),
            ("Bluetooth Speaker",    "Electronics"),
            ("Resistance Bands",     "Fitness"),
        ])
    ]

    start = datetime(2023, 1, 1)
    for product in products:
        base_demand   = np.random.randint(20, 80)
        trend         = np.random.uniform(-0.02, 0.05)
        seasonal_amp  = np.random.uniform(0.1, 0.4)
        promo_effect  = np.random.uniform(1.3, 2.0)

        for day in range(days):
            date = start + timedelta(days=day)
            t    = day / days
            doy  = date.timetuple().tm_yday
            seasonal = 1 + seasonal_amp * np.sin(2 * np.pi * doy / 365)
            trend_factor = 1 + trend * t
            is_weekend   = 1.2 if date.weekday() >= 5 else 1.0
            is_promo     = promo_effect if np.random.random() < 0.05 else 1.0
            price        = np.random.uniform(0.85, 1.15)
            demand = base_demand * seasonal * trend_factor * is_weekend * is_promo
            noise  = np.random.normal(0, demand * 0.1)
            units  = max(0, int(demand + noise))
            records.append({
                "date":        date.strftime("%Y-%m-%d"),
                "product_id":  product["id"],
                "product_name":product["name"],
                "category":    product["category"],
                "units_sold":  units,
                "price_index": round(price, 2),
                "is_promotion":int(is_promo > 1),
                "is_weekend":  int(date.weekday() >= 5),
                "month":       date.month,
                "day_of_week": date.weekday(),
                "week_of_year":date.isocalendar()[1],
            })

    df = pd.DataFrame(records)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/sales_data.csv", index=False)
    print(f"✅ Generated {len(df):,} records for {len(products)} products over {days} days")
    return df

if __name__ == "__main__":
    generate_sales_data()

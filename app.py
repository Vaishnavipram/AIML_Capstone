"""
app.py — Flask backend for Inventory Demand Forecasting Dashboard
"""
from flask import Flask, render_template, jsonify, request
import pandas as pd
import sys, os, json

sys.path.insert(0, os.path.dirname(__file__))
from data.generate_data import generate_sales_data
from models.forecaster   import (train_models, forecast,
                                  plot_forecast, plot_model_comparison,
                                  plot_category_heatmap, analyze_sentiment)

app = Flask(__name__)

# ── Bootstrap data & model on first run ───────────────────────────────────────
DATA_PATH    = "data/sales_data.csv"
METRICS_PATH = "models/metrics.json"
MODEL_PATH   = "models/best_model.pkl"

def bootstrap():
    os.makedirs("data",           exist_ok=True)
    os.makedirs("models",         exist_ok=True)
    os.makedirs("static/plots",   exist_ok=True)

    if not os.path.exists(DATA_PATH):
        generate_sales_data()

    df = pd.read_csv(DATA_PATH)

    if not os.path.exists(MODEL_PATH):
        print("Training models …")
        metrics, best, df_feat, _, _, _ = train_models(df)
        plot_model_comparison(metrics)
        plot_category_heatmap(df)
    else:
        with open(METRICS_PATH) as f:
            info = json.load(f)
        metrics = info["models"]
        plot_category_heatmap(df)

    return df, metrics

DF, METRICS = bootstrap()


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/summary")
def api_summary():
    df = DF
    products = df[["product_id","product_name","category"]].drop_duplicates().to_dict("records")
    total_units = int(df["units_sold"].sum())
    avg_daily   = round(df.groupby("date")["units_sold"].sum().mean(), 1)
    top_product = df.groupby("product_name")["units_sold"].sum().idxmax()

    with open(METRICS_PATH) as f:
        info = json.load(f)

    return jsonify({
        "products":    products,
        "total_units": total_units,
        "avg_daily":   avg_daily,
        "top_product": top_product,
        "best_model":  info["best"],
        "metrics":     info["models"],
    })


@app.route("/api/forecast", methods=["POST"])
def api_forecast():
    body       = request.get_json(force=True)
    product_id = body.get("product_id","P001")
    days       = int(body.get("days", 30))
    market_txt = body.get("market_text","")

    result = forecast(product_id, DF, days, market_txt)
    if "error" in result:
        return jsonify(result), 400

    img_path = f"static/plots/forecast_{product_id}.png"
    plot_forecast(result, DF, img_path)
    result["chart_url"] = f"/{img_path}"
    return jsonify(result)


@app.route("/api/history/<product_id>")
def api_history(product_id):
    df = DF[DF["product_id"] == product_id].copy()
    df = df.tail(90)[["date","units_sold","is_promotion","is_weekend"]]
    return jsonify(df.to_dict("records"))


@app.route("/api/sentiment", methods=["POST"])
def api_sentiment():
    body = request.get_json(force=True)
    text = body.get("text","")
    return jsonify(analyze_sentiment(text))


@app.route("/api/category_stats")
def api_category_stats():
    df = DF.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.to_period("M").astype(str)
    cat = df.groupby(["category","month"])["units_sold"].sum().reset_index()
    return jsonify(cat.to_dict("records"))


if __name__ == "__main__":
    app.run(debug=True, port=5000)

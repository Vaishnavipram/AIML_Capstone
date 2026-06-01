"""
models/forecaster.py
Inventory Demand Forecasting using Sklearn + GPT-2 sentiment analysis
"""
import pandas as pd
import numpy as np
import pickle, os, json, warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ─── NLTK Sentiment Helper ────────────────────────────────────────────────────
try:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    nltk.download("vader_lexicon", quiet=True)
    sia = SentimentIntensityAnalyzer()
    NLTK_OK = True
except Exception:
    NLTK_OK = False

def analyze_sentiment(text: str) -> dict:
    """Return VADER sentiment scores for a market-condition text."""
    if not NLTK_OK or not text:
        return {"pos": 0.0, "neu": 1.0, "neg": 0.0, "compound": 0.0}
    scores = sia.polarity_scores(text)
    return {"pos": scores["pos"], "neu": scores["neu"],
            "neg": scores["neg"], "compound": scores["compound"]}


# ─── Feature Engineering ──────────────────────────────────────────────────────
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["product_id", "date"])

    # Lag / rolling features per product
    for lag in [7, 14, 30]:
        df[f"lag_{lag}"] = df.groupby("product_id")["units_sold"].shift(lag)
    for w in [7, 30]:
        df[f"roll_mean_{w}"] = (
            df.groupby("product_id")["units_sold"]
              .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
        )
        df[f"roll_std_{w}"] = (
            df.groupby("product_id")["units_sold"]
              .transform(lambda x: x.shift(1).rolling(w, min_periods=1).std().fillna(0))
        )

    # Cyclical encoding
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"]   = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"]   = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["woy_sin"]   = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["woy_cos"]   = np.cos(2 * np.pi * df["week_of_year"] / 52)

    # Encode category
    le = LabelEncoder()
    df["category_enc"] = le.fit_transform(df["category"])

    df = df.dropna()
    return df


FEATURE_COLS = [
    "lag_7","lag_14","lag_30",
    "roll_mean_7","roll_std_7","roll_mean_30","roll_std_30",
    "month_sin","month_cos","dow_sin","dow_cos","woy_sin","woy_cos",
    "price_index","is_promotion","is_weekend","category_enc",
]


# ─── Train & Evaluate ─────────────────────────────────────────────────────────
def train_models(df: pd.DataFrame):
    df = build_features(df)
    X = df[FEATURE_COLS]
    y = df["units_sold"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = {
        "Random Forest":       RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingRegressor(n_estimators=100, random_state=42),
        "Ridge Regression":    Ridge(alpha=1.0),
    }

    results = {}
    best_score, best_name, best_model = -np.inf, None, None

    for name, model in models.items():
        Xtr, Xte = (X_train_s, X_test_s) if name == "Ridge Regression" \
                   else (X_train,   X_test)
        model.fit(Xtr, y_train)
        preds = model.predict(Xte)
        mae   = mean_absolute_error(y_test, preds)
        rmse  = np.sqrt(mean_squared_error(y_test, preds))
        r2    = r2_score(y_test, preds)
        results[name] = {"mae": round(mae,2), "rmse": round(rmse,2), "r2": round(r2,4)}
        if r2 > best_score:
            best_score, best_name, best_model = r2, name, model

    os.makedirs("models", exist_ok=True)
    with open("models/best_model.pkl","wb") as f:
        pickle.dump({"model": best_model, "scaler": scaler,
                     "name": best_name, "features": FEATURE_COLS}, f)

    # Save metrics
    with open("models/metrics.json","w") as f:
        json.dump({"models": results, "best": best_name}, f, indent=2)

    print(f"✅ Best model: {best_name}  (R²={best_score:.4f})")
    return results, best_name, df, X_test, y_test, best_model


# ─── Forecast next N days ─────────────────────────────────────────────────────
def forecast(product_id: str, df_raw: pd.DataFrame, days: int = 30,
             market_text: str = "") -> dict:
    df = build_features(df_raw)
    prod = df[df["product_id"] == product_id].copy()
    if prod.empty:
        return {"error": f"Product {product_id} not found"}

    with open("models/best_model.pkl","rb") as f:
        bundle = pickle.load(f)
    model, scaler = bundle["model"], bundle["scaler"]
    use_scaler = bundle["name"] == "Ridge Regression"

    last_row = prod.iloc[-1]
    last_date = pd.to_datetime(last_row["date"])
    history   = list(prod["units_sold"].values)

    sentiment = analyze_sentiment(market_text)
    sentiment_boost = 1 + sentiment["compound"] * 0.1

    forecasted = []
    for d in range(1, days + 1):
        fd    = last_date + pd.Timedelta(days=d)
        lag7  = history[-7]  if len(history) >= 7  else history[-1]
        lag14 = history[-14] if len(history) >= 14 else history[-1]
        lag30 = history[-30] if len(history) >= 30 else history[-1]
        recent = history[-30:]
        rm7  = np.mean(history[-7:])
        rs7  = np.std(history[-7:])  if len(history) >= 7  else 0
        rm30 = np.mean(recent)
        rs30 = np.std(recent)        if len(recent) >= 2   else 0

        row = pd.DataFrame([{
            "lag_7":         lag7, "lag_14": lag14, "lag_30": lag30,
            "roll_mean_7":   rm7,  "roll_std_7": rs7,
            "roll_mean_30":  rm30, "roll_std_30": rs30,
            "month_sin":     np.sin(2*np.pi*fd.month/12),
            "month_cos":     np.cos(2*np.pi*fd.month/12),
            "dow_sin":       np.sin(2*np.pi*fd.dayofweek/7),
            "dow_cos":       np.cos(2*np.pi*fd.dayofweek/7),
            "woy_sin":       np.sin(2*np.pi*fd.isocalendar()[1]/52),
            "woy_cos":       np.cos(2*np.pi*fd.isocalendar()[1]/52),
            "price_index":   last_row["price_index"],
            "is_promotion":  0,
            "is_weekend":    int(fd.dayofweek >= 5),
            "category_enc":  last_row["category_enc"],
        }])

        Xi = scaler.transform(row) if use_scaler else row
        pred = float(model.predict(Xi)[0]) * sentiment_boost
        pred = max(0, round(pred, 1))
        history.append(pred)
        forecasted.append({"date": fd.strftime("%Y-%m-%d"), "forecast": pred})

    avg   = round(np.mean([r["forecast"] for r in forecasted]), 1)
    total = round(sum(r["forecast"] for r in forecasted), 1)
    return {
        "product_id":   product_id,
        "product_name": last_row["product_name"],
        "category":     last_row["category"],
        "forecast":     forecasted,
        "avg_daily":    avg,
        "total":        total,
        "sentiment":    sentiment,
        "model_used":   bundle["name"],
    }


# ─── Plot helpers ─────────────────────────────────────────────────────────────
PALETTE = ["#4F46E5","#06B6D4","#10B981","#F59E0B","#EF4444","#8B5CF6"]

def plot_forecast(forecast_data: dict, history_df: pd.DataFrame,
                  save_path: str = "static/plots/forecast.png") -> str:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pid  = forecast_data["product_id"]
    hist = history_df[history_df["product_id"] == pid].tail(60)

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#1E293B")

    hd = pd.to_datetime(hist["date"])
    ax.plot(hd, hist["units_sold"], color="#94A3B8", linewidth=1.5, label="Historical")

    fd = pd.to_datetime([r["date"] for r in forecast_data["forecast"]])
    fv = [r["forecast"] for r in forecast_data["forecast"]]
    ax.plot(fd, fv, color="#4F46E5", linewidth=2.5, label="Forecast")
    ax.fill_between(fd, [v*0.85 for v in fv], [v*1.15 for v in fv],
                    alpha=0.2, color="#4F46E5")

    ax.set_title(f"Demand Forecast — {forecast_data['product_name']}",
                 color="white", fontsize=14, pad=12)
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")
    ax.legend(facecolor="#1E293B", edgecolor="#334155", labelcolor="white")
    ax.yaxis.label.set_color("#94A3B8")
    ax.xaxis.label.set_color("#94A3B8")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    return save_path


def plot_model_comparison(metrics: dict, save_path: str = "static/plots/models.png") -> str:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    names = list(metrics.keys())
    r2s   = [metrics[n]["r2"]   for n in names]
    maes  = [metrics[n]["mae"]  for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    fig.patch.set_facecolor("#0F172A")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1E293B")
        ax.tick_params(colors="#94A3B8")
        for s in ax.spines.values():
            s.set_edgecolor("#334155")

    colors = PALETTE[:len(names)]
    ax1.barh(names, r2s, color=colors)
    ax1.set_title("R² Score (higher = better)", color="white")
    ax1.set_xlim(0, 1)
    ax1.bar_label(ax1.containers[0], fmt="%.3f", color="white", padding=3)

    ax2.barh(names, maes, color=colors)
    ax2.set_title("MAE (lower = better)", color="white")
    ax2.bar_label(ax2.containers[0], fmt="%.1f", color="white", padding=3)

    plt.suptitle("Model Comparison", color="white", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    return save_path


def plot_category_heatmap(df: pd.DataFrame,
                          save_path: str = "static/plots/heatmap.png") -> str:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df["date"] = pd.to_datetime(df["date"])
    df["month_name"] = df["date"].dt.strftime("%b %Y")
    pivot = df.pivot_table(index="category", columns="month_name",
                           values="units_sold", aggfunc="sum")
    # Sort columns chronologically
    pivot = pivot[sorted(pivot.columns,
                  key=lambda x: pd.to_datetime(x, format="%b %Y"))]

    fig, ax = plt.subplots(figsize=(14, 4))
    fig.patch.set_facecolor("#0F172A")
    sns.heatmap(pivot, ax=ax, cmap="YlOrRd", linewidths=0.5,
                linecolor="#1E293B", annot=False,
                cbar_kws={"shrink": 0.7})
    ax.set_title("Monthly Sales by Category", color="white", fontsize=13, pad=10)
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.set_xlabel("", color="#94A3B8")
    ax.set_ylabel("", color="#94A3B8")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    return save_path

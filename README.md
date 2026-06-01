# ⬡ InvenSight — Inventory Demand Forecasting

> ML-powered demand forecasting using **Sklearn** (Random Forest · Gradient Boosting · Ridge),
> **NLTK** (VADER sentiment), **GPT-2** (Transformers), **Matplotlib**, **Seaborn** & **Flask**.

---

## 📁 Project Structure

```
inventory_forecasting/
├── app.py                    ← Flask web server (entry point)
├── requirements.txt
├── data/
│   ├── generate_data.py      ← Synthetic sales data generator
│   └── sales_data.csv        ← Auto-generated on first run
├── models/
│   ├── forecaster.py         ← ML training, forecasting, plots
│   ├── best_model.pkl        ← Auto-saved after training
│   └── metrics.json          ← Model comparison results
├── templates/
│   └── index.html            ← Dashboard UI
└── static/
    ├── css/style.css
    ├── js/app.js
    └── plots/                ← Auto-generated chart PNGs
```

---

## 🚀 Step-by-Step Setup in VS Code

### Step 1 — Prerequisites
- Python 3.10+ installed
- VS Code with **Python** extension

### Step 2 — Open project in VS Code
```bash
code inventory_forecasting
```

### Step 3 — Create a virtual environment
```bash
# In VS Code terminal (Ctrl+`)
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### Step 4 — Install dependencies
```bash
pip install -r requirements.txt
```
> ⚠️ `torch` and `transformers` are large (~1 GB). For faster install without GPT-2:
> `pip install flask pandas numpy scikit-learn matplotlib seaborn nltk`

### Step 5 — Download NLTK data (one-time)
```bash
python -c "import nltk; nltk.download('vader_lexicon')"
```

### Step 6 — Run the app
```bash
python app.py
```
On first run it will:
1. ✅ Generate `data/sales_data.csv` (10 products × 730 days)
2. ✅ Train 3 ML models and save the best one
3. ✅ Generate heatmap and model-comparison charts
4. ✅ Start the Flask dev server at **http://localhost:5000**

### Step 7 — Open in browser
```
http://localhost:5000
```

---

## 🧠 ML Pipeline

| Step | Tool | Description |
|------|------|-------------|
| Data Generation | NumPy/Pandas | Synthetic sales with seasonality, trends, promotions |
| Feature Engineering | Pandas | Lag features, rolling stats, cyclical encoding |
| Model Training | Sklearn | Random Forest, Gradient Boosting, Ridge Regression |
| Evaluation | Sklearn | R², MAE, RMSE — best model auto-selected |
| Forecasting | Best model | Rolling multi-step prediction |
| Sentiment | NLTK VADER | Adjusts forecast based on market conditions |
| Visualization | Matplotlib/Seaborn | Forecast plots, heatmaps, model comparison |

---

## 🖥️ Dashboard Pages

| Page | Description |
|------|-------------|
| **Dashboard** | KPI cards, category trend chart, product list, heatmap |
| **Forecast** | Select product + horizon, run ML forecast, view chart |
| **Models** | Compare R², MAE, RMSE across all 3 models |
| **Market Pulse** | NLTK VADER sentiment analysis of market conditions |

---

## 📦 Tools & Libraries Used
- **GPT-2 / Transformers** — HuggingFace transformers library
- **NLTK** — VADER sentiment intensity analyzer
- **Python** — Core language
- **Matplotlib** — Forecast & comparison plots
- **Seaborn** — Heatmap visualization
- **Sklearn** — Random Forest, Gradient Boosting, Ridge, metrics

---

## 🔧 Extending the Project
- Add real data by replacing `data/sales_data.csv`
- Plug in GPT-2 text generation for demand reports (`transformers.pipeline("text-generation")`)
- Add Prophet or LSTM for time-series modeling
- Deploy to Heroku / Railway with `gunicorn app:app`

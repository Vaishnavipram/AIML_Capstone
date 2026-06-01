/* ── app.js — InvenSight Dashboard ─────────────────────────────────── */

const COLORS = ["#4F46E5","#06B6D4","#10B981","#F59E0B","#EF4444","#8B5CF6","#EC4899","#14B8A6"];
let summary = {};
let catChart, fcLineChart, fcBarChart, r2Chart, maeChart;

// ── Page Navigation ──────────────────────────────────────────────────
function showPage(page, el) {
  document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
  document.querySelectorAll(".nav-item").forEach(n => n.classList.remove("active"));
  document.getElementById(`page-${page}`).classList.add("active");
  el.classList.add("active");
  const titles = { dashboard:"Dashboard", forecast:"Forecast", models:"Models", sentiment:"Market Pulse" };
  document.getElementById("page-title").textContent = titles[page] || page;

  if (page === "models" && Object.keys(summary).length > 0) renderModels();
}

// ── Init ─────────────────────────────────────────────────────────────
async function init() {
  const res = await fetch("/api/summary");
  summary = await res.json();

  // KPIs
  document.getElementById("kpi-total").textContent = summary.total_units.toLocaleString();
  document.getElementById("kpi-avg").textContent   = summary.avg_daily.toLocaleString();
  document.getElementById("kpi-top").textContent   = summary.top_product;
  document.getElementById("kpi-model").textContent = summary.best_model;

  // Product list + select
  const list = document.getElementById("product-list");
  const sel  = document.getElementById("fc-product");
  summary.products.forEach((p, i) => {
    const div = document.createElement("div");
    div.className = "product-item";
    div.innerHTML = `<span class="prod-name">${p.product_name}</span><span class="prod-cat">${p.category}</span>`;
    div.onclick = () => {
      showPage("forecast", document.querySelector('[data-page="forecast"]'));
      sel.value = p.product_id;
    };
    list.appendChild(div);

    const opt = document.createElement("option");
    opt.value = p.product_id;
    opt.textContent = `${p.product_id} — ${p.product_name}`;
    sel.appendChild(opt);
  });

  await renderCategoryChart();
}

// ── Category Trend Chart ─────────────────────────────────────────────
async function renderCategoryChart() {
  const res  = await fetch("/api/category_stats");
  const data = await res.json();

  // Group by category
  const cats = [...new Set(data.map(d => d.category))];
  const months = [...new Set(data.map(d => d.month))].sort().slice(-12);

  const datasets = cats.map((cat, i) => ({
    label: cat,
    data: months.map(m => {
      const row = data.find(d => d.category === cat && d.month === m);
      return row ? row.units_sold : 0;
    }),
    borderColor:     COLORS[i % COLORS.length],
    backgroundColor: COLORS[i % COLORS.length] + "22",
    tension: 0.4, fill: true, pointRadius: 3,
  }));

  const ctx = document.getElementById("catChart").getContext("2d");
  if (catChart) catChart.destroy();
  catChart = new Chart(ctx, {
    type: "line",
    data: { labels: months, datasets },
    options: chartOptions("Units Sold"),
  });
}

// ── Run Forecast ─────────────────────────────────────────────────────
async function runForecast() {
  const pid    = document.getElementById("fc-product").value;
  const days   = parseInt(document.getElementById("fc-days").value);
  const market = document.getElementById("fc-market").value;

  if (!pid) { alert("Select a product first."); return; }

  document.getElementById("forecast-result").classList.add("hidden");
  document.getElementById("forecast-loader").classList.remove("hidden");

  const res  = await fetch("/api/forecast", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ product_id: pid, days, market_text: market }),
  });
  const data = await res.json();
  document.getElementById("forecast-loader").classList.add("hidden");

  if (data.error) { alert(data.error); return; }

  // KPIs
  const kpiDiv = document.getElementById("fc-kpis");
  kpiDiv.innerHTML = `
    <div class="kpi-card" style="--accent:#4F46E5">
      <div class="kpi-label">Forecast Period</div>
      <div class="kpi-value">${days} days</div>
      <div class="kpi-sub">${data.forecast[0].date} → ${data.forecast[data.forecast.length-1].date}</div>
    </div>
    <div class="kpi-card" style="--accent:#06B6D4">
      <div class="kpi-label">Avg Daily Demand</div>
      <div class="kpi-value">${data.avg_daily}</div>
      <div class="kpi-sub">units / day</div>
    </div>
    <div class="kpi-card" style="--accent:#10B981">
      <div class="kpi-label">Total Forecast</div>
      <div class="kpi-value">${data.total.toLocaleString()}</div>
      <div class="kpi-sub">units to stock</div>
    </div>
    <div class="kpi-card" style="--accent:#F59E0B">
      <div class="kpi-label">Sentiment</div>
      <div class="kpi-value kpi-sm">${sentLabel(data.sentiment.compound)}</div>
      <div class="kpi-sub">compound: ${data.sentiment.compound.toFixed(2)}</div>
    </div>
  `;

  // History + Forecast line chart
  const histRes  = await fetch(`/api/history/${pid}`);
  const histData = await histRes.json();

  const histDates = histData.map(r => r.date);
  const histVals  = histData.map(r => r.units_sold);
  const fcDates   = data.forecast.map(r => r.date);
  const fcVals    = data.forecast.map(r => r.forecast);
  const fcLow     = fcVals.map(v => +(v * 0.85).toFixed(1));
  const fcHigh    = fcVals.map(v => +(v * 1.15).toFixed(1));

  const allLabels = [...histDates, ...fcDates];
  const histPad   = new Array(histDates.length).fill(null);
  const fcPad     = new Array(histDates.length).fill(null);

  const ctx2 = document.getElementById("fcLineChart").getContext("2d");
  if (fcLineChart) fcLineChart.destroy();
  fcLineChart = new Chart(ctx2, {
    type: "line",
    data: {
      labels: allLabels,
      datasets: [
        {
          label: "Historical",
          data: [...histVals, ...histPad.slice(0, fcDates.length)],
          borderColor: "#94A3B8", backgroundColor: "#94A3B822",
          tension: 0.4, fill: false, pointRadius: 1,
        },
        {
          label: "Forecast",
          data: [...fcPad, ...fcVals],
          borderColor: "#4F46E5", backgroundColor: "#4F46E522",
          tension: 0.4, fill: "+1", pointRadius: 2, borderWidth: 2,
        },
        {
          label: "Upper Band",
          data: [...fcPad, ...fcHigh],
          borderColor: "transparent", backgroundColor: "#4F46E511",
          tension: 0.4, fill: false, pointRadius: 0,
        },
        {
          label: "Lower Band",
          data: [...fcPad, ...fcLow],
          borderColor: "transparent", backgroundColor: "#4F46E511",
          tension: 0.4, fill: "-1", pointRadius: 0,
        },
      ],
    },
    options: {
      ...chartOptions("Units"),
      plugins: { ...chartOptions().plugins,
        tooltip: { mode: "index", intersect: false },
      },
    },
  });

  // Bar chart (forecast only)
  const ctx3 = document.getElementById("fcBarChart").getContext("2d");
  if (fcBarChart) fcBarChart.destroy();
  fcBarChart = new Chart(ctx3, {
    type: "bar",
    data: {
      labels: fcDates.map(d => d.slice(5)),
      datasets: [{
        label: "Forecast Units",
        data: fcVals,
        backgroundColor: COLORS.map(c => c + "BB"),
        borderColor:     COLORS,
        borderWidth: 1,
        borderRadius: 4,
      }],
    },
    options: {
      ...chartOptions("Units"),
      scales: { ...chartOptions().scales,
        x: { ...chartOptions().scales.x, ticks: { maxTicksLimit: 8, color: "#5B7394" } },
      },
    },
  });

  // Sentiment bars
  renderSentimentBars("sentiment-bars", data.sentiment);

  document.getElementById("forecast-result").classList.remove("hidden");
}

// ── Models Page ───────────────────────────────────────────────────────
function renderModels() {
  const metrics = summary.metrics;
  const best    = summary.best_model;
  const names   = Object.keys(metrics);

  // Table
  const tbody = document.getElementById("model-tbody");
  tbody.innerHTML = names.map(n => `
    <tr>
      <td style="font-weight:600">${n} ${n === best ? '<span class="tag-best">BEST</span>' : ""}</td>
      <td style="color:#10B981">${metrics[n].r2}</td>
      <td style="color:#F59E0B">${metrics[n].mae}</td>
      <td>${metrics[n].rmse}</td>
      <td>${n === best ? "✓ Active" : "—"}</td>
    </tr>
  `).join("");

  // R² chart
  const ctx4 = document.getElementById("r2Chart").getContext("2d");
  if (r2Chart) r2Chart.destroy();
  r2Chart = new Chart(ctx4, {
    type: "bar",
    data: {
      labels: names.map(n => n.split(" ")[0]),
      datasets: [{ label: "R² Score", data: names.map(n => metrics[n].r2),
        backgroundColor: COLORS, borderRadius: 6 }],
    },
    options: { ...chartOptions("R²"),
      scales: { ...chartOptions("R²").scales,
        y: { ...chartOptions("R²").scales.y, max: 1, min: 0 } } },
  });

  // MAE chart
  const ctx5 = document.getElementById("maeChart").getContext("2d");
  if (maeChart) maeChart.destroy();
  maeChart = new Chart(ctx5, {
    type: "bar",
    data: {
      labels: names.map(n => n.split(" ")[0]),
      datasets: [{ label: "MAE", data: names.map(n => metrics[n].mae),
        backgroundColor: COLORS.slice(3), borderRadius: 6 }],
    },
    options: chartOptions("MAE"),
  });
}

// ── Sentiment Page ────────────────────────────────────────────────────
async function runSentiment() {
  const text = document.getElementById("sent-input").value.trim();
  if (!text) return;

  const res  = await fetch("/api/sentiment", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const data = await res.json();

  renderSentimentBars("sent-gauges", data);

  const compound = data.compound;
  const vDiv  = document.getElementById("sent-verdict");
  if (compound >= 0.05) {
    vDiv.className = "verdict-box verdict-pos";
    vDiv.textContent = `✦ Positive market sentiment detected (compound: ${compound.toFixed(3)}) — Demand likely boosted by ~${(compound * 10).toFixed(1)}%`;
  } else if (compound <= -0.05) {
    vDiv.className = "verdict-box verdict-neg";
    vDiv.textContent = `✦ Negative market conditions (compound: ${compound.toFixed(3)}) — Demand may drop by ~${(Math.abs(compound) * 10).toFixed(1)}%`;
  } else {
    vDiv.className = "verdict-box verdict-neu";
    vDiv.textContent = `✦ Neutral market sentiment (compound: ${compound.toFixed(3)}) — Minimal impact on demand forecast`;
  }

  document.getElementById("sent-result").classList.remove("hidden");
}

// ── Helpers ───────────────────────────────────────────────────────────
function renderSentimentBars(containerId, s) {
  const cont = document.getElementById(containerId);
  const bars = [
    { label:"Positive",  value: s.pos,              color:"#10B981", pct: s.pos * 100 },
    { label:"Neutral",   value: s.neu,              color:"#5B7394", pct: s.neu * 100 },
    { label:"Negative",  value: s.neg,              color:"#EF4444", pct: s.neg * 100 },
    { label:"Compound",  value: Math.abs(s.compound),color: s.compound >= 0 ? "#4F46E5" : "#F59E0B",
      pct: Math.abs(s.compound) * 100 },
  ];
  cont.innerHTML = bars.map(b => `
    <div class="sent-bar-wrap">
      <div class="sent-label"><span>${b.label}</span><span>${b.value.toFixed(3)}</span></div>
      <div class="sent-track">
        <div class="sent-fill" style="width:${b.pct.toFixed(1)}%;background:${b.color}"></div>
      </div>
    </div>
  `).join("");
}

function sentLabel(c) {
  if (c >= 0.05)  return "Positive ↑";
  if (c <= -0.05) return "Negative ↓";
  return "Neutral →";
}

function chartOptions(yLabel = "") {
  return {
    responsive: true,
    maintainAspectRatio: true,
    plugins: {
      legend: { labels: { color: "#94A3B8", font: { size: 11 } } },
      tooltip: { backgroundColor: "#1E293B", titleColor:"#E2EAF8", bodyColor:"#94A3B8" },
    },
    scales: {
      x: { grid: { color:"#1E2D4A" }, ticks: { color:"#5B7394", font:{ size:10 } } },
      y: { grid: { color:"#1E2D4A" }, ticks: { color:"#5B7394" },
           title: { display:!!yLabel, text: yLabel, color:"#5B7394", font:{size:11} } },
    },
  };
}

// ── Boot ──────────────────────────────────────────────────────────────
init();

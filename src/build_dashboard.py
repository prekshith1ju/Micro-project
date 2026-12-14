"""Builds a self-contained interactive HTML dashboard with zero external dependencies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import pandas as pd


def _build_compact_records(df: pd.DataFrame) -> dict[str, Any]:
    """Encode order rows into a compact indexed payload for fast in-browser filtering."""
    locations = sorted(df["location"].astype(str).unique().tolist())
    categories = sorted(df["food_category"].astype(str).unique().tolist())
    weathers = sorted(df["weather"].astype(str).unique().tolist())
    traffics = ["Low", "Medium", "High", "Severe"]
    traffics = [t for t in traffics if t in set(df["traffic_level"].astype(str))] + sorted(
        set(df["traffic_level"].astype(str)) - set(traffics)
    )
    vehicles = sorted(df["vehicle_type"].astype(str).unique().tolist())
    customers = sorted(df["customer_id"].astype(str).unique().tolist())

    loc_map = {v: i for i, v in enumerate(locations)}
    cat_map = {v: i for i, v in enumerate(categories)}
    wea_map = {v: i for i, v in enumerate(weathers)}
    trf_map = {v: i for i, v in enumerate(traffics)}
    veh_map = {v: i for i, v in enumerate(vehicles)}
    cust_map = {v: i for i, v in enumerate(customers)}

    # Row format: [loc, cat, hour, dow, wea, trf, veh, cust, rev, dt, prep, transit, delay, rating, is_late]
    rows = []
    for row in df.itertuples(index=False):
        rows.append([
            loc_map[str(row.location)],
            cat_map[str(row.food_category)],
            int(row.order_hour),
            int(row.day_of_week_num),
            wea_map[str(row.weather)],
            trf_map[str(row.traffic_level)],
            veh_map[str(row.vehicle_type)],
            cust_map[str(row.customer_id)],
            round(float(row.order_value), 2),
            round(float(row.delivery_time_min), 1),
            round(float(row.prep_time_min), 1),
            round(float(row.transit_time_min), 1),
            round(float(row.delivery_delay_min), 1),
            int(row.customer_rating),
            int(row.is_late),
        ])

    return {
        "dicts": {
            "locations": locations,
            "categories": categories,
            "weathers": weathers,
            "traffics": traffics,
            "vehicles": vehicles,
            "customerCount": len(customers),
        },
        "rows": rows,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Food Delivery Time & Customer Behavior Analytics</title>
<style>
  :root {
    --bg: #0b1020;
    --surface: #121931;
    --surface-2: #192241;
    --border: #27335e;
    --text: #e8ecf8;
    --muted: #9aa7cc;
    --accent: #5b8cff;
    --accent-2: #22d3ee;
    --good: #34d399;
    --warn: #fbbf24;
    --bad: #f87171;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  .container { max-width: 1380px; margin: 0 auto; padding: 20px 24px 48px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 18px;
  }
  h1 { margin: 0; font-size: 1.65rem; font-weight: 700; letter-spacing: -0.02em; }
  .subtitle { color: var(--muted); font-size: 0.9rem; margin-top: 4px; }
  .badge {
    display: inline-block; padding: 4px 10px; border-radius: 999px;
    background: rgba(91,140,255,0.16); color: var(--accent-2); font-size: 0.78rem; font-weight: 600;
    border: 1px solid rgba(34,211,238,0.28);
  }
  .filters {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px;
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px; margin-bottom: 18px; align-items: end;
  }
  .filter-group label {
    display: block; font-size: 0.75rem; color: var(--muted); text-transform: uppercase;
    letter-spacing: 0.05em; margin-bottom: 5px; font-weight: 600;
  }
  .filter-group select, .sim-control select, .sim-control input[type="range"] {
    width: 100%; background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 0.88rem; outline: none;
  }
  .btn-reset {
    background: var(--surface-2); color: var(--accent-2); border: 1px solid var(--border);
    border-radius: 8px; padding: 9px 14px; font-size: 0.85rem; font-weight: 600; cursor: pointer;
  }
  .btn-reset:hover { border-color: var(--accent-2); background: rgba(34,211,238,0.08); }

  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }
  .tab-btn {
    background: var(--surface); color: var(--muted); border: 1px solid var(--border);
    padding: 9px 16px; border-radius: 9px; font-size: 0.88rem; font-weight: 600; cursor: pointer;
    transition: all 0.15s ease;
  }
  .tab-btn.active {
    background: var(--accent); color: #fff; border-color: var(--accent);
    box-shadow: 0 4px 14px rgba(91,140,255,0.3);
  }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }

  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 14px; margin-bottom: 20px;
  }
  .kpi-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
  }
  .kpi-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi-value { font-size: 1.65rem; font-weight: 700; margin-top: 6px; }
  .kpi-sub { font-size: 0.8rem; color: var(--muted); margin-top: 4px; }

  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 16px; }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 18px;
    margin-bottom: 16px;
  }
  .card h2 { margin: 0 0 4px; font-size: 1.05rem; font-weight: 650; }
  .card .card-desc { color: var(--muted); font-size: 0.82rem; margin-bottom: 14px; }

  .bar-row { display: grid; grid-template-columns: 170px 1fr 90px; align-items: center; gap: 10px; margin-bottom: 9px; font-size: 0.84rem; }
  .bar-label { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: var(--text); }
  .bar-track { height: 11px; background: var(--surface-2); border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 999px; transition: width 0.25s ease; }
  .bar-val { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; font-size: 0.82rem; }

  table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
  th, td { padding: 9px 10px; text-align: left; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  tr:hover td { background: rgba(91,140,255,0.06); }

  .pill {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 600;
  }
  .pill-high { background: rgba(248,113,113,0.16); color: var(--bad); }
  .pill-med { background: rgba(251,191,36,0.16); color: var(--warn); }
  .pill-good { background: rgba(52,211,153,0.16); color: var(--good); }

  .rec-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px; }
  .rec-item {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
  }
  .rec-item h3 { margin: 8px 0 6px; font-size: 0.95rem; }
  .rec-item p { margin: 0 0 8px; font-size: 0.83rem; color: var(--muted); }
  .rec-action { color: var(--text) !important; font-size: 0.83rem; }

  .heatmap-wrap { overflow-x: auto; }
  .heatmap-grid {
    display: grid; grid-template-columns: 92px repeat(24, minmax(22px, 1fr)); gap: 3px; font-size: 0.72rem;
    align-items: center;
  }
  .hm-cell {
    height: 26px; border-radius: 4px; display: flex; align-items: center; justify-content: center;
    font-size: 0.68rem; color: rgba(255,255,255,0.88); cursor: default;
  }
  .hm-hdr { text-align: center; color: var(--muted); padding-bottom: 4px; }
  .hm-day { color: var(--muted); font-weight: 600; padding-right: 6px; }

  .decomp-bar { display: flex; height: 26px; border-radius: 8px; overflow: hidden; margin: 10px 0 12px; }
  .decomp-seg { display: flex; align-items: center; justify-content: center; font-size: 0.76rem; font-weight: 600; color: #0b1020; }

  .sim-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; }
  .sim-control label { display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--muted); margin-bottom: 5px; }
  .sim-output {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px;
    margin-top: 16px; padding-top: 16px; border-top: 1px solid var(--border);
  }
  .sim-box { background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px; padding: 14px; text-align: center; }
  .sim-box .val { font-size: 1.7rem; font-weight: 700; margin-top: 4px; }

  .svg-chart { width: 100%; height: auto; display: block; }
  .tooltip {
    position: fixed; pointer-events: none; background: #090d1a; color: var(--text);
    border: 1px solid var(--accent); border-radius: 8px; padding: 8px 10px; font-size: 0.78rem;
    box-shadow: 0 8px 24px rgba(0,0,0,0.5); display: none; z-index: 999;
  }
  @media (max-width: 640px) {
    .grid-2 { grid-template-columns: 1fr; }
    .bar-row { grid-template-columns: 120px 1fr 74px; }
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <h1>Food Delivery Time & Customer Behavior Analytics</h1>
      <div class="subtitle" id="dateRangeLabel">Loading dataset summary...</div>
    </div>
    <span class="badge" id="filterStatusBadge">All Orders</span>
  </header>

  <section class="filters">
    <div class="filter-group">
      <label for="fLocation">Location</label>
      <select id="fLocation"><option value="ALL">All Locations</option></select>
    </div>
    <div class="filter-group">
      <label for="fCategory">Food Category</label>
      <select id="fCategory"><option value="ALL">All Categories</option></select>
    </div>
    <div class="filter-group">
      <label for="fWeather">Weather</label>
      <select id="fWeather"><option value="ALL">All Weather</option></select>
    </div>
    <div class="filter-group">
      <label for="fTraffic">Traffic Level</label>
      <select id="fTraffic"><option value="ALL">All Traffic</option></select>
    </div>
    <div class="filter-group">
      <label for="fTimeSlot">Time Window</label>
      <select id="fTimeSlot">
        <option value="ALL">All Hours</option>
        <option value="LUNCH">Lunch Peak (11-14h)</option>
        <option value="DINNER">Dinner Peak (18-21h)</option>
        <option value="OFFPEAK">Off-Peak Hours</option>
      </select>
    </div>
    <button class="btn-reset" id="btnReset">Reset Filters</button>
  </section>

  <section class="kpi-grid" id="kpiGrid"></section>

  <nav class="tabs">
    <button class="tab-btn active" data-tab="overview">Overview & Recommendations</button>
    <button class="tab-btn" data-tab="categories">Categories & Locations</button>
    <button class="tab-btn" data-tab="behavior">Peak Hours & Customer Frequency</button>
    <button class="tab-btn" data-tab="drivers">Delivery & Satisfaction Drivers + Simulator</button>
  </nav>

  <!-- TAB 1: OVERVIEW -->
  <div class="tab-panel active" id="tab-overview">
    <div class="card">
      <h2>Delivery Time Anatomy (Prep vs. Transit vs. Handoff)</h2>
      <div class="card-desc">Average share of total end-to-end delivery time for the currently filtered orders.</div>
      <div class="decomp-bar" id="decompBar"></div>
      <div id="decompLegend" style="display:flex;gap:20px;flex-wrap:wrap;font-size:0.84rem;color:var(--muted);"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Top Factors Increasing Delivery Time</h2>
        <div class="card-desc">Permutation importance (% of explained variance in 5-fold Ridge OLS model).</div>
        <div id="overviewDtDrivers"></div>
      </div>
      <div class="card">
        <h2>Top Factors Driving Customer Satisfaction</h2>
        <div class="card-desc">Permutation importance (% of explained variance in star rating 1-5).</div>
        <div id="overviewSatDrivers"></div>
      </div>
    </div>

    <div class="card">
      <h2>Actionable Operational Recommendations</h2>
      <div class="card-desc">Quantified interventions derived from dataset patterns and driver models.</div>
      <div class="rec-grid" id="recGrid"></div>
    </div>
  </div>

  <!-- TAB 2: CATEGORIES & LOCATIONS -->
  <div class="tab-panel" id="tab-categories">
    <div class="grid-2">
      <div class="card">
        <h2>Most Ordered Food Categories</h2>
        <div class="card-desc">Order volume and share across categories (updates with filters).</div>
        <div id="catBars"></div>
      </div>
      <div class="card">
        <h2>Revenue by Location</h2>
        <div class="card-desc">Total revenue and average delivery time by neighborhood/zone.</div>
        <div id="locBars"></div>
      </div>
    </div>

    <div class="card">
      <h2>Food Category Performance Breakdown</h2>
      <div style="overflow-x:auto;">
        <table id="catTable">
          <thead>
            <tr>
              <th>Category</th><th class="num">Orders</th><th class="num">Share</th>
              <th class="num">Revenue</th><th class="num">AOV</th>
              <th class="num">Avg Prep</th><th class="num">Avg Delivery</th>
              <th class="num">Late Rate</th><th class="num">Avg Rating</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>Location Revenue & Delivery Performance</h2>
      <div style="overflow-x:auto;">
        <table id="locTable">
          <thead>
            <tr>
              <th>Location</th><th class="num">Revenue</th><th class="num">Rev Share</th>
              <th class="num">Orders</th><th class="num">Customers</th><th class="num">Rev / Cust</th>
              <th class="num">Avg Delivery</th><th class="num">Late Rate</th><th class="num">Avg Rating</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 3: PEAK HOURS & CUSTOMER FREQUENCY -->
  <div class="tab-panel" id="tab-behavior">
    <div class="card">
      <h2>Peak Ordering Hours & Average Delivery Time (0h - 23h)</h2>
      <div class="card-desc">Blue bars show order volume; cyan line tracks average delivery time (minutes) by hour.</div>
      <div id="hourlyChartWrap"></div>
    </div>

    <div class="card">
      <h2>Weekly Demand Heatmap (Day of Week x Hour)</h2>
      <div class="card-desc">Hover any cell to inspect order volume and average delivery time.</div>
      <div class="heatmap-wrap" id="heatmapWrap"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Customer Ordering Frequency Distribution</h2>
        <div class="card-desc">Number of customers grouped by total orders placed in the period.</div>
        <div id="freqBars"></div>
      </div>
      <div class="card">
        <h2>Customer Loyalty Segments & First-Order Retention</h2>
        <div class="card-desc">Higher-frequency cohorts generate disproportionate revenue share.</div>
        <div id="retentionBanner" style="margin-bottom:12px;padding:10px 12px;background:var(--surface-2);border-radius:8px;font-size:0.84rem;"></div>
        <table id="segTable">
          <thead>
            <tr>
              <th>Segment</th><th class="num">Customers</th><th class="num">Orders</th>
              <th class="num">Rev Share</th><th class="num">Avg Delivery</th><th class="num">Avg Rating</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- TAB 4: DRIVERS & SIMULATOR -->
  <div class="tab-panel" id="tab-drivers">
    <div class="grid-2">
      <div class="card">
        <h2>Delivery Time Model Drivers</h2>
        <div class="card-desc" id="dtModelMetrics"></div>
        <div id="dtDriversFull"></div>
      </div>
      <div class="card">
        <h2>Customer Satisfaction Model Drivers</h2>
        <div class="card-desc" id="satModelMetrics"></div>
        <div id="satDriversFull"></div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Impact of Delivery Delay on Customer Rating</h2>
        <div class="card-desc">Satisfaction decays sharply once orders exceed estimated delivery time.</div>
        <div id="delayCurve"></div>
      </div>
      <div class="card">
        <h2>Delivery Time by Traffic & Weather</h2>
        <div class="card-desc">Operational bottlenecks across traffic congestion and weather states.</div>
        <div id="trafficWeatherTables"></div>
      </div>
    </div>

    <div class="card">
      <h2>Interactive What-If Delivery Time & Satisfaction Simulator</h2>
      <div class="card-desc">Powered by the fitted Ridge OLS regression coefficients from your dataset.</div>
      <div class="sim-grid">
        <div class="sim-control">
          <label>Distance (km) <span id="simDistVal">4.0 km</span></label>
          <input type="range" id="simDist" min="0.8" max="14" step="0.2" value="4.0" />
        </div>
        <div class="sim-control">
          <label>Items in Order <span id="simItemsVal">3</span></label>
          <input type="range" id="simItems" min="1" max="7" step="1" value="3" />
        </div>
        <div class="sim-control">
          <label>Discount (%) <span id="simDiscVal">0%</span></label>
          <input type="range" id="simDisc" min="0" max="20" step="5" value="0" />
        </div>
        <div class="sim-control">
          <label>Traffic Level</label>
          <select id="simTraffic"></select>
        </div>
        <div class="sim-control">
          <label>Weather</label>
          <select id="simWeather"></select>
        </div>
        <div class="sim-control">
          <label>Vehicle Type</label>
          <select id="simVehicle"></select>
        </div>
        <div class="sim-control">
          <label>Food Category</label>
          <select id="simCategory"></select>
        </div>
        <div class="sim-control">
          <label>Location</label>
          <select id="simLocation"></select>
        </div>
        <div class="sim-control">
          <label>Peak Hour & Issue</label>
          <select id="simPeakIssue">
            <option value="0-0">Off-Peak / No Issue</option>
            <option value="1-0">Peak Hour / No Issue</option>
            <option value="0-1">Off-Peak / Order Issue</option>
            <option value="1-1">Peak Hour / Order Issue</option>
          </select>
        </div>
      </div>
      <div class="sim-output">
        <div class="sim-box">
          <div class="kpi-label">Predicted Delivery Time</div>
          <div class="val" id="simOutTime" style="color:var(--accent-2)">--</div>
        </div>
        <div class="sim-box">
          <div class="kpi-label">Est. Delay vs Baseline ETA</div>
          <div class="val" id="simOutDelay">--</div>
        </div>
        <div class="sim-box">
          <div class="kpi-label">Predicted Satisfaction</div>
          <div class="val" id="simOutRating">--</div>
        </div>
      </div>
    </div>
  </div>
</div>
<div class="tooltip" id="tooltip"></div>

<script>
const SUMMARY = __SUMMARY_JSON__;
const COMPACT = __COMPACT_JSON__;

const DICTS = COMPACT.dicts;
const ROWS = COMPACT.rows;
// Row indices: 0:loc, 1:cat, 2:hour, 3:dow, 4:wea, 5:trf, 6:veh, 7:cust, 8:rev, 9:dt, 10:prep, 11:transit, 12:delay, 13:rating, 14:is_late

const DAYS = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"];
const tooltip = document.getElementById("tooltip");

function showTip(evt, html) {
  tooltip.innerHTML = html;
  tooltip.style.display = "block";
  tooltip.style.left = Math.min(window.innerWidth - 220, evt.clientX + 12) + "px";
  tooltip.style.top = (evt.clientY - 12) + "px";
}
function hideTip() { tooltip.style.display = "none"; }

function populateSelect(id, items, includeAll = true) {
  const el = document.getElementById(id);
  if (!includeAll) el.innerHTML = "";
  items.forEach(item => {
    const opt = document.createElement("option");
    opt.value = item;
    opt.textContent = item;
    el.appendChild(opt);
  });
}

function initControls() {
  document.getElementById("dateRangeLabel").textContent =
    `Period: ${SUMMARY.overview.date_min} to ${SUMMARY.overview.date_max} • ${SUMMARY.overview.total_orders.toLocaleString()} orders • ${SUMMARY.overview.unique_customers.toLocaleString()} customers`;

  populateSelect("fLocation", DICTS.locations);
  populateSelect("fCategory", DICTS.categories);
  populateSelect("fWeather", DICTS.weathers);
  populateSelect("fTraffic", DICTS.traffics);

  populateSelect("simTraffic", DICTS.traffics, false);
  populateSelect("simWeather", DICTS.weathers, false);
  populateSelect("simVehicle", DICTS.vehicles, false);
  populateSelect("simCategory", DICTS.categories, false);
  populateSelect("simLocation", DICTS.locations, false);

  ["fLocation","fCategory","fWeather","fTraffic","fTimeSlot"].forEach(id => {
    document.getElementById(id).addEventListener("change", renderAll);
  });
  document.getElementById("btnReset").addEventListener("click", () => {
    ["fLocation","fCategory","fWeather","fTraffic","fTimeSlot"].forEach(id => {
      document.getElementById(id).value = "ALL";
    });
    renderAll();
  });

  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
    });
  });

  ["simDist","simItems","simDisc","simTraffic","simWeather","simVehicle","simCategory","simLocation","simPeakIssue"]
    .forEach(id => document.getElementById(id).addEventListener("input", updateSimulator));
}

function getFilteredRows() {
  const fLoc = document.getElementById("fLocation").value;
  const fCat = document.getElementById("fCategory").value;
  const fWea = document.getElementById("fWeather").value;
  const fTrf = document.getElementById("fTraffic").value;
  const fSlot = document.getElementById("fTimeSlot").value;

  const locIdx = fLoc === "ALL" ? -1 : DICTS.locations.indexOf(fLoc);
  const catIdx = fCat === "ALL" ? -1 : DICTS.categories.indexOf(fCat);
  const weaIdx = fWea === "ALL" ? -1 : DICTS.weathers.indexOf(fWea);
  const trfIdx = fTrf === "ALL" ? -1 : DICTS.traffics.indexOf(fTrf);

  return ROWS.filter(r => {
    if (locIdx !== -1 && r[0] !== locIdx) return false;
    if (catIdx !== -1 && r[1] !== catIdx) return false;
    if (weaIdx !== -1 && r[4] !== weaIdx) return false;
    if (trfIdx !== -1 && r[5] !== trfIdx) return false;
    if (fSlot === "LUNCH" && !(r[2] >= 11 && r[2] <= 14)) return false;
    if (fSlot === "DINNER" && !(r[2] >= 18 && r[2] <= 21)) return false;
    if (fSlot === "OFFPEAK" && ((r[2] >= 11 && r[2] <= 14) || (r[2] >= 18 && r[2] <= 21))) return false;
    return true;
  });
}

function renderBars(containerId, items, labelKey, valKey, color, suffix = "", maxValOverride = null, subFormatter = null) {
  const el = document.getElementById(containerId);
  if (!items.length) { el.innerHTML = "<div class='subtitle'>No matching orders.</div>"; return; }
  const maxVal = maxValOverride || Math.max(...items.map(d => Math.abs(d[valKey])), 1e-6);
  el.innerHTML = items.map(d => {
    const val = d[valKey];
    const pct = Math.min(100, Math.max(2, (Math.abs(val) / maxVal) * 100));
    const display = subFormatter ? subFormatter(d) : `${typeof val === "number" ? val.toLocaleString() : val}${suffix}`;
    return `<div class="bar-row">
      <div class="bar-label" title="${d[labelKey]}">${d[labelKey]}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${color}"></div></div>
      <div class="bar-val">${display}</div>
    </div>`;
  }).join("");
}

function renderHourlyChart(hourlyStats) {
  const wrap = document.getElementById("hourlyChartWrap");
  const W = 920, H = 260, padL = 48, padR = 48, padT = 20, padB = 34;
  const chartW = W - padL - padR, chartH = H - padT - padB;
  const maxOrders = Math.max(...hourlyStats.map(h => h.orders), 1);
  const minDt = Math.max(0, Math.floor(Math.min(...hourlyStats.map(h => h.avg_delivery_time || 20)) - 5));
  const maxDt = Math.ceil(Math.max(...hourlyStats.map(h => h.avg_delivery_time || 40)) + 4);
  const barW = (chartW / 24) * 0.68;

  let barsSvg = "";
  let linePts = [];
  let dotsSvg = "";
  let xLabels = "";

  hourlyStats.forEach((h, i) => {
    const xCenter = padL + (i + 0.5) * (chartW / 24);
    const barH = (h.orders / maxOrders) * chartH;
    const yBar = padT + chartH - barH;
    const isPeak = (h.order_hour >= 12 && h.order_hour <= 14) || (h.order_hour >= 18 && h.order_hour <= 21);
    const barColor = isPeak ? "#5b8cff" : "#334785";

    barsSvg += `<rect x="${(xCenter - barW/2).toFixed(1)}" y="${yBar.toFixed(1)}" width="${barW.toFixed(1)}" height="${barH.toFixed(1)}" rx="3" fill="${barColor}"
      onmousemove="showTip(evt, '<b>Hour ${String(h.order_hour).padStart(2,'0')}:00</b><br/>Orders: ${h.orders.toLocaleString()}<br/>Avg Delivery: ${h.avg_delivery_time.toFixed(1)}m<br/>Avg Rating: ${h.avg_rating.toFixed(2)}★')"
      onmouseleave="hideTip()" />`;

    if (h.orders > 0) {
      const yLine = padT + chartH - ((h.avg_delivery_time - minDt) / Math.max(1, maxDt - minDt)) * chartH;
      linePts.push(`${xCenter.toFixed(1)},${yLine.toFixed(1)}`);
      dotsSvg += `<circle cx="${xCenter.toFixed(1)}" cy="${yLine.toFixed(1)}" r="3.5" fill="#22d3ee" stroke="#0b1020" stroke-width="1.2" />`;
    }
    if (i % 2 === 0) {
      xLabels += `<text x="${xCenter.toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="#9aa7cc" font-size="11">${String(i).padStart(2,'0')}h</text>`;
    }
  });

  wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="svg-chart">
    <line x1="${padL}" y1="${padT + chartH}" x2="${W - padR}" y2="${padT + chartH}" stroke="#27335e" />
    <text x="${padL - 8}" y="${padT + 10}" text-anchor="end" fill="#9aa7cc" font-size="11">${maxOrders}</text>
    <text x="${padL - 8}" y="${padT + chartH}" text-anchor="end" fill="#9aa7cc" font-size="11">0</text>
    <text x="${W - padR + 8}" y="${padT + 10}" text-anchor="start" fill="#22d3ee" font-size="11">${maxDt}m</text>
    <text x="${W - padR + 8}" y="${padT + chartH}" text-anchor="start" fill="#22d3ee" font-size="11">${minDt}m</text>
    ${barsSvg}
    <polyline fill="none" stroke="#22d3ee" stroke-width="2.4" points="${linePts.join(" ")}" />
    ${dotsSvg}
    ${xLabels}
  </svg>`;
}

function renderHeatmap(rows) {
  const counts = Array.from({length: 7}, () => Array(24).fill(0));
  const dtSums = Array.from({length: 7}, () => Array(24).fill(0));
  rows.forEach(r => {
    counts[r[3]][r[2]] += 1;
    dtSums[r[3]][r[2]] += r[9];
  });
  const maxC = Math.max(1, ...counts.flat());

  let html = `<div class="heatmap-grid"><div></div>`;
  for (let h = 0; h < 24; h++) html += `<div class="hm-hdr">${h}</div>`;
  for (let d = 0; d < 7; d++) {
    html += `<div class="hm-day">${DAYS[d].slice(0,3)}</div>`;
    for (let h = 0; h < 24; h++) {
      const c = counts[d][h];
      const avgDt = c ? (dtSums[d][h] / c).toFixed(1) : "0.0";
      const alpha = c === 0 ? 0.08 : (0.15 + 0.85 * (c / maxC));
      const bg = `rgba(91, 140, 255, ${alpha.toFixed(2)})`;
      html += `<div class="hm-cell" style="background:${bg}"
        onmousemove="showTip(evt, '<b>${DAYS[d]} ${String(h).padStart(2,'0')}:00</b><br/>Orders: ${c}<br/>Avg Delivery: ${avgDt}m')"
        onmouseleave="hideTip()">${c || ""}</div>`;
    }
  }
  html += `</div>`;
  document.getElementById("heatmapWrap").innerHTML = html;
}

function renderAll() {
  const rows = getFilteredRows();
  const n = rows.length;
  document.getElementById("filterStatusBadge").textContent =
    n === ROWS.length ? `All ${n.toLocaleString()} Orders` : `${n.toLocaleString()} / ${ROWS.length.toLocaleString()} Orders`;

  if (n === 0) {
    document.getElementById("kpiGrid").innerHTML = `<div class="kpi-card"><div class="kpi-label">No Matching Orders</div><div class="kpi-value">0</div></div>`;
    return;
  }

  let totalRev = 0, sumDt = 0, sumPrep = 0, sumTransit = 0, sumRating = 0, lateCount = 0;
  const custOrders = new Map();

  // Aggregates for categories, locations, hours
  const catAgg = DICTS.categories.map(name => ({ name, orders: 0, rev: 0, prep: 0, dt: 0, late: 0, rating: 0 }));
  const locAgg = DICTS.locations.map(name => ({ name, orders: 0, rev: 0, dt: 0, late: 0, rating: 0, custs: new Set() }));
  const hourAgg = Array.from({length: 24}, (_, h) => ({ order_hour: h, orders: 0, dt: 0, rating: 0 }));

  for (let i = 0; i < n; i++) {
    const r = rows[i];
    const loc = r[0], cat = r[1], hr = r[2], cust = r[7];
    const rev = r[8], dt = r[9], prep = r[10], transit = r[11], rating = r[13], isLate = r[14];
    totalRev += rev; sumDt += dt; sumPrep += prep; sumTransit += transit; sumRating += rating; lateCount += isLate;
    custOrders.set(cust, (custOrders.get(cust) || 0) + 1);

    const ca = catAgg[cat];
    ca.orders++; ca.rev += rev; ca.prep += prep; ca.dt += dt; ca.late += isLate; ca.rating += rating;

    const la = locAgg[loc];
    la.orders++; la.rev += rev; la.dt += dt; la.late += isLate; la.rating += rating; la.custs.add(cust);

    const ha = hourAgg[hr];
    ha.orders++; ha.dt += dt; ha.rating += rating;
  }

  const uniqueCust = custOrders.size;
  let repeatCust = 0;
  custOrders.forEach(c => { if (c > 1) repeatCust++; });
  const avgDt = sumDt / n;
  const avgPrep = sumPrep / n;
  const avgTransit = sumTransit / n;
  const avgHandoff = Math.max(0, avgDt - avgPrep - avgTransit);
  const onTimePct = ((n - lateCount) / n) * 100;
  const avgRating = sumRating / n;
  const repeatPct = (repeatCust / uniqueCust) * 100;

  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Total Orders</div><div class="kpi-value">${n.toLocaleString()}</div><div class="kpi-sub">${uniqueCust.toLocaleString()} unique customers</div></div>
    <div class="kpi-card"><div class="kpi-label">Total Revenue</div><div class="kpi-value">$${Math.round(totalRev).toLocaleString()}</div><div class="kpi-sub">AOV: $${(totalRev / n).toFixed(2)}</div></div>
    <div class="kpi-card"><div class="kpi-label">Avg Delivery Time</div><div class="kpi-value">${avgDt.toFixed(1)} min</div><div class="kpi-sub">Prep ${avgPrep.toFixed(1)}m + Transit ${avgTransit.toFixed(1)}m</div></div>
    <div class="kpi-card"><div class="kpi-label">On-Time Rate (&le;5m)</div><div class="kpi-value" style="color:${onTimePct >= 75 ? 'var(--good)' : 'var(--warn)'}">${onTimePct.toFixed(1)}%</div><div class="kpi-sub">${lateCount.toLocaleString()} late deliveries</div></div>
    <div class="kpi-card"><div class="kpi-label">Avg Satisfaction</div><div class="kpi-value" style="color:${avgRating >= 4.0 ? 'var(--good)' : 'var(--warn)'}">${avgRating.toFixed(2)} / 5</div><div class="kpi-sub">Based on customer ratings</div></div>
    <div class="kpi-card"><div class="kpi-label">Repeat Customer Rate</div><div class="kpi-value">${repeatPct.toFixed(1)}%</div><div class="kpi-sub">${(n / uniqueCust).toFixed(2)} orders / customer</div></div>
  `;

  // Decomposition bar
  const pPct = (avgPrep / avgDt) * 100;
  const tPct = (avgTransit / avgDt) * 100;
  const hPct = Math.max(0, 100 - pPct - tPct);
  document.getElementById("decompBar").innerHTML = `
    <div class="decomp-seg" style="width:${pPct.toFixed(1)}%;background:#5b8cff;">Prep ${pPct.toFixed(0)}%</div>
    <div class="decomp-seg" style="width:${tPct.toFixed(1)}%;background:#22d3ee;">Transit ${tPct.toFixed(0)}%</div>
    <div class="decomp-seg" style="width:${hPct.toFixed(1)}%;background:#a78bfa;">${hPct > 6 ? 'Handoff ' + hPct.toFixed(0) + '%' : ''}</div>
  `;
  document.getElementById("decompLegend").innerHTML = `
    <span><b style="color:#5b8cff">■</b> Restaurant Prep: ${avgPrep.toFixed(1)} min</span>
    <span><b style="color:#22d3ee">■</b> Courier Transit: ${avgTransit.toFixed(1)} min</span>
    <span><b style="color:#a78bfa">■</b> Parking & Handoff: ${avgHandoff.toFixed(1)} min</span>
  `;

  // Categories
  const catList = catAgg.filter(c => c.orders > 0).map(c => ({
    name: c.name,
    orders: c.orders,
    share: (c.orders / n) * 100,
    rev: c.rev,
    aov: c.rev / c.orders,
    prep: c.prep / c.orders,
    dt: c.dt / c.orders,
    latePct: (c.late / c.orders) * 100,
    rating: c.rating / c.orders,
  })).sort((a, b) => b.orders - a.orders);

  renderBars("catBars", catList, "name", "orders", "#5b8cff", "", null, d => `${d.orders.toLocaleString()} (${d.share.toFixed(1)}%)`);
  document.querySelector("#catTable tbody").innerHTML = catList.map(c => `
    <tr>
      <td><b>${c.name}</b></td>
      <td class="num">${c.orders.toLocaleString()}</td>
      <td class="num">${c.share.toFixed(1)}%</td>
      <td class="num">$${Math.round(c.rev).toLocaleString()}</td>
      <td class="num">$${c.aov.toFixed(2)}</td>
      <td class="num">${c.prep.toFixed(1)}m</td>
      <td class="num">${c.dt.toFixed(1)}m</td>
      <td class="num">${c.latePct.toFixed(1)}%</td>
      <td class="num">${c.rating.toFixed(2)} ★</td>
    </tr>
  `).join("");

  // Locations
  const locList = locAgg.filter(l => l.orders > 0).map(l => ({
    name: l.name,
    rev: l.rev,
    revShare: (l.rev / totalRev) * 100,
    orders: l.orders,
    custs: l.custs.size,
    revPerCust: l.rev / l.custs.size,
    dt: l.dt / l.orders,
    latePct: (l.late / l.orders) * 100,
    rating: l.rating / l.orders,
  })).sort((a, b) => b.rev - a.rev);

  renderBars("locBars", locList, "name", "rev", "#22d3ee", "", null, d => `$${Math.round(d.rev).toLocaleString()} (${d.dt.toFixed(1)}m)`);
  document.querySelector("#locTable tbody").innerHTML = locList.map(l => `
    <tr>
      <td><b>${l.name}</b></td>
      <td class="num">$${Math.round(l.rev).toLocaleString()}</td>
      <td class="num">${l.revShare.toFixed(1)}%</td>
      <td class="num">${l.orders.toLocaleString()}</td>
      <td class="num">${l.custs.toLocaleString()}</td>
      <td class="num">$${l.revPerCust.toFixed(1)}</td>
      <td class="num">${l.dt.toFixed(1)}m</td>
      <td class="num">${l.latePct.toFixed(1)}%</td>
      <td class="num">${l.rating.toFixed(2)} ★</td>
    </tr>
  `).join("");

  // Hourly & Heatmap
  const hourlyStats = hourAgg.map(h => ({
    order_hour: h.order_hour,
    orders: h.orders,
    avg_delivery_time: h.orders ? h.dt / h.orders : 0,
    avg_rating: h.orders ? h.rating / h.orders : 0,
  }));
  renderHourlyChart(hourlyStats);
  renderHeatmap(rows);
}

function renderStaticModelSections() {
  const dtM = SUMMARY.models.delivery_time_model;
  const satM = SUMMARY.models.satisfaction_model;

  renderBars("overviewDtDrivers", dtM.drivers.slice(0, 7), "feature", "importance_pct", "#5b8cff", "%", null,
    d => `${d.importance_pct.toFixed(1)}% (${d.raw_effect >= 0 ? '+' : ''}${d.raw_effect.toFixed(1)}m)`);
  renderBars("overviewSatDrivers", satM.drivers.slice(0, 7), "feature", "importance_pct", "#a78bfa", "%", null,
    d => `${d.importance_pct.toFixed(1)}% (${d.raw_effect >= 0 ? '+' : ''}${d.raw_effect.toFixed(2)}★)`);

  document.getElementById("recGrid").innerHTML = SUMMARY.recommendations.map(r => `
    <div class="rec-item">
      <span class="pill ${r.priority === 'High' ? 'pill-high' : 'pill-med'}">${r.priority} Priority • ${r.area}</span>
      <h3>${r.finding}</h3>
      <p class="rec-action"><b>Action:</b> ${r.action}</p>
    </div>
  `).join("");

  // Customer frequency distribution & segments
  renderBars("freqBars", SUMMARY.customer_frequency.frequency_distribution, "label", "customers", "#34d399", " custs");
  const cf = SUMMARY.customer_frequency.summary;
  document.getElementById("retentionBanner").innerHTML =
    `<b>First-Order Retention Impact:</b> Customers whose first order arrived on time repeated at <b style="color:var(--good)">${cf.retention_if_first_ontime_pct}%</b> vs. <b style="color:var(--bad)">${cf.retention_if_first_late_pct}%</b> when delayed.`;
  document.querySelector("#segTable tbody").innerHTML = SUMMARY.customer_frequency.segments.map(s => `
    <tr>
      <td><b>${s.segment}</b></td>
      <td class="num">${s.customers.toLocaleString()} (${s.customer_share_pct}%)</td>
      <td class="num">${s.total_orders.toLocaleString()}</td>
      <td class="num">${s.revenue_share_pct}%</td>
      <td class="num">${s.avg_delivery_time}m</td>
      <td class="num">${s.avg_rating} ★</td>
    </tr>
  `).join("");

  // Full Driver Model panels
  document.getElementById("dtModelMetrics").textContent =
    `5-Fold CV R²: ${dtM.metrics.cv_r2} • MAE: ${dtM.metrics.cv_mae} min • RMSE: ${dtM.metrics.cv_rmse} min`;
  renderBars("dtDriversFull", dtM.drivers.slice(0, 12), "feature", "importance_pct", "#5b8cff", "%", null,
    d => `${d.importance_pct.toFixed(1)}% (${d.raw_effect >= 0 ? '+' : ''}${d.raw_effect.toFixed(2)}m)`);

  document.getElementById("satModelMetrics").textContent =
    `5-Fold CV R²: ${satM.metrics.cv_r2} • MAE: ${satM.metrics.cv_mae} stars • RMSE: ${satM.metrics.cv_rmse} stars`;
  renderBars("satDriversFull", satM.drivers.slice(0, 12), "feature", "importance_pct", "#a78bfa", "%", null,
    d => `${d.importance_pct.toFixed(1)}% (${d.raw_effect >= 0 ? '+' : ''}${d.raw_effect.toFixed(3)}★)`);

  renderBars("delayCurve", SUMMARY.delivery_time.by_delay, "delay_bucket", "avg_rating", "#fbbf24", " ★", 5.0,
    d => `${d.avg_rating.toFixed(2)} ★ (${d.low_rating_rate_pct}% ≤3★)`);

  const trfRows = SUMMARY.delivery_time.by_traffic.map(t =>
    `<tr><td>Traffic: <b>${t.traffic_level}</b></td><td class="num">${t.orders.toLocaleString()}</td><td class="num">${t.avg_delivery_time}m</td><td class="num">${t.late_rate_pct}%</td><td class="num">${t.avg_rating} ★</td></tr>`
  ).join("");
  const weaRows = SUMMARY.delivery_time.by_weather.map(w =>
    `<tr><td>Weather: <b>${w.weather}</b></td><td class="num">${w.orders.toLocaleString()}</td><td class="num">${w.avg_delivery_time}m</td><td class="num">${w.late_rate_pct}%</td><td class="num">${w.avg_rating} ★</td></tr>`
  ).join("");
  document.getElementById("trafficWeatherTables").innerHTML = `
    <table>
      <thead><tr><th>Condition</th><th class="num">Orders</th><th class="num">Avg Time</th><th class="num">Late %</th><th class="num">Rating</th></tr></thead>
      <tbody>${trfRows}${weaRows}</tbody>
    </table>
  `;
}

function getCoef(model, key) {
  return model.coef_map[key] || 0;
}
function getCatCoef(model, col, val) {
  const base = model.baselines[col];
  if (val === base) return 0;
  return model.coef_map[`${col}: ${val} (vs ${base})`] || 0;
}

function updateSimulator() {
  const dist = parseFloat(document.getElementById("simDist").value);
  const items = parseInt(document.getElementById("simItems").value, 10);
  const disc = parseInt(document.getElementById("simDisc").value, 10);
  const trf = document.getElementById("simTraffic").value;
  const wea = document.getElementById("simWeather").value;
  const veh = document.getElementById("simVehicle").value;
  const cat = document.getElementById("simCategory").value;
  const loc = document.getElementById("simLocation").value;
  const [peakStr, issueStr] = document.getElementById("simPeakIssue").value.split("-");
  const isPeak = parseInt(peakStr, 10);
  const hasIssue = parseInt(issueStr, 10);

  document.getElementById("simDistVal").textContent = `${dist.toFixed(1)} km`;
  document.getElementById("simItemsVal").textContent = items;
  document.getElementById("simDiscVal").textContent = `${disc}%`;

  const dtM = SUMMARY.models.delivery_time_model;
  let predTime = dtM.intercept
    + getCoef(dtM, "distance_km") * dist
    + getCoef(dtM, "item_count") * items
    + getCoef(dtM, "is_peak_hour") * isPeak
    + getCoef(dtM, "courier_experience_months") * 15
    + getCatCoef(dtM, "traffic_level", trf)
    + getCatCoef(dtM, "weather", wea)
    + getCatCoef(dtM, "vehicle_type", veh)
    + getCatCoef(dtM, "food_category", cat)
    + getCatCoef(dtM, "location", loc);
  predTime = Math.max(12, predTime);

  const baselineEta = 13 + (dist / 22) * 60 + 4.5;
  const estDelay = predTime - baselineEta;
  const posDelay = Math.max(0, estDelay);

  const satM = SUMMARY.models.satisfaction_model;
  let predRating = satM.intercept
    + getCoef(satM, "positive_delay_min") * posDelay
    + getCoef(satM, "delivery_time_min") * predTime
    + getCoef(satM, "order_issue") * hasIssue
    + getCoef(satM, "distance_km") * dist
    + getCoef(satM, "discount_pct") * disc
    + getCoef(satM, "courier_experience_months") * 15
    + getCoef(satM, "order_value") * 28
    + getCoef(satM, "is_peak_hour") * isPeak
    + getCatCoef(satM, "weather", wea)
    + getCatCoef(satM, "traffic_level", trf)
    + getCatCoef(satM, "food_category", cat);
  predRating = Math.min(5.0, Math.max(1.0, predRating));

  document.getElementById("simOutTime").textContent = `${predTime.toFixed(1)} min`;
  const delayEl = document.getElementById("simOutDelay");
  delayEl.textContent = `${estDelay >= 0 ? '+' : ''}${estDelay.toFixed(1)} min`;
  delayEl.style.color = estDelay > 5 ? "var(--bad)" : estDelay > 0 ? "var(--warn)" : "var(--good)";

  const ratEl = document.getElementById("simOutRating");
  ratEl.textContent = `${predRating.toFixed(2)} / 5 ★`;
  ratEl.style.color = predRating >= 4.1 ? "var(--good)" : predRating >= 3.3 ? "var(--warn)" : "var(--bad)";
}

initControls();
renderStaticModelSections();
renderAll();
updateSimulator();
</script>
</body>
</html>
"""


def build_dashboard_html(df: pd.DataFrame, summary: dict[str, Any], output_path: Path) -> Path:
    """Generate a self-contained HTML dashboard file."""
    compact = _build_compact_records(df)
    summary_json = json.dumps(summary).replace("</", "<\\/")
    compact_json = json.dumps(compact, separators=(",", ":")).replace("</", "<\\/")

    html = HTML_TEMPLATE.replace("__SUMMARY_JSON__", summary_json).replace("__COMPACT_JSON__", compact_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path

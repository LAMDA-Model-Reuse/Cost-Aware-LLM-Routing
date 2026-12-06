/* Offline-capable leaderboard. All displayed results aggregate the original runs. */
(() => {
  "use strict";
  const data = window.ORBIT_DATA;
  if (!data || !data.datasets || !window.ORBIT_METRICS) {
    document.body.insertAdjacentHTML("beforeend", '<p class="fatal-error">Unable to load the leaderboard. Keep data.js and metrics.js alongside this page.</p>');
    return;
  }
  const $ = selector => document.querySelector(selector);
  const $$ = selector => [...document.querySelectorAll(selector)];
  const names = {mlp: "MLP", knn: "kNN"};
  const displayName = method => names[method] || method;
  // The frozen leaderboard snapshot uses the original metric keys.
  const legacyMetrics = {BVR: "IBVR", BVM: "IBVM", GOG: "AOG", GBV: "ABV", BU: "ABU", BVM_carbon: "IBVM_carbon", GBV_carbon: "ABV_carbon"};
  const metricName = key => Object.hasOwn(legacyMetrics, key) ? legacyMetrics[key] : key;
  // Reuse the method cards' attribution, keeping both views in sync.
  const affiliations = Object.fromEntries($$("#methods-track [data-method]").map(card => [
    card.dataset.method, card.querySelector(".affiliation-logos")?.outerHTML || ""
  ]));
  const escape = value => String(value).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
  const definitions = {
    mean_quality: ["Quality", "desc", "Mean ground-truth quality over the full test set", "decimal"],
    mean_cost: ["Cost", "asc", "Mean ground-truth cost in normalized cost units", "cost"],
    utility: ["Utility", "desc", "Mean ground-truth utility at this lambda: Quality − lambda × Cost", "decimal"],
    PIR: ["PIR", "asc", "Preference-Integrated Regret over uniform alpha in [0, 1]; independent of the lambda slider", "decimal"],
    IBVR: ["IBVR", "asc", "Individual Budget Violation Rate: fraction of eligible queries that overspend", "percent"],
    IBVM: ["IBVM", "asc", "Individual Budget Violation Magnitude: average excess cost per eligible query", "cost"],
    FQR: ["FQR", "asc", "Feasible Quality Regret: quality loss conditional on realized budget feasibility", "decimal"],
    FSE: ["FSE", "asc", "Feasibility Set Error: fraction of eligible query-model pairs with incorrect feasibility predictions", "percent"],
    AOG: ["AOG", "asc", "Aggregate Oracle Gap: quality loss relative to the randomized oracle, defined only when the true average budget is met", "decimal"],
    ABV: ["ABV", "asc", "Aggregate Budget Violation: excess average cost above the aggregate budget", "cost"],
    ABU: ["ABU", "desc", "Aggregate Budget Utilization: realized average cost / budget; above 100% means overspending, not better performance", "percent"],
    mean_carbon: ["Carbon", "asc", "Mean estimated carbon emissions over the full test set, in gCO₂e", "carbon"],
    IBVM_carbon: ["IBVM", "asc", "Individual Budget Violation Magnitude in estimated carbon emissions (gCO₂e)", "carbon"],
    ABV_carbon: ["ABV", "asc", "Aggregate Budget Violation in estimated carbon emissions (gCO₂e)", "carbon"],
  };
  const configs = {
    MCR: {name: "MCR", label: "Cost preference λ", symbol: "λ", parameter: "lambda", point: ["utility", "PIR", "mean_quality", "mean_cost"], rank: "utility", target: 1},
    ICR: {name: "ICR", label: "Individual cost budget b", symbol: "b", parameter: "per_query_budget", point: ["IBVR", "IBVM", "FQR", "FSE", "mean_quality", "mean_cost"], rank: "FQR", target: .01},
    ACR: {name: "ACR", label: "Aggregate mean cost budget β", symbol: "β", parameter: "average_aggregate_budget", point: ["AOG", "ABV", "ABU", "mean_quality", "mean_cost"], rank: "AOG", target: .01},
  };
  const nearest = (grid, target) => grid.reduce((best, value, index) => Math.abs(value - target) < Math.abs(grid[best] - target) ? index : best, 0);
  const defaults = Object.fromEntries(Object.keys(data.targets).map(target => [target, Object.fromEntries(Object.keys(configs).map(mode => [mode, nearest(data.datasets[data.targets[target].dataset].modes[mode].grid, configs[mode].target)]))]));
  const state = {target: "cost", mode: "MCR", indices: Object.fromEntries(Object.entries(defaults).map(([target, values]) => [target, {...values}])), sort: "utility", direction: "desc"};
  const target = () => data.targets[state.target];
  const dataset = () => data.datasets[target().dataset];
  const modeData = () => dataset().modes[state.mode];
  const pointIndex = () => state.indices[state.target][state.mode];
  const physicalParameter = (value, scale = target().scale) => state.mode === "MCR" ? value / scale : value * scale;
  const parameterUnit = (unit = target().unit) => state.mode === "MCR" ? unit + "⁻¹" : unit;
  const carbonKeys = {mean_cost: "mean_carbon", IBVM: "IBVM_carbon", ABV: "ABV_carbon"};
  const metricUnit = key => definitions[key][3] === "carbon" ? target().carbonUnit : Object.prototype.hasOwnProperty.call(carbonKeys, key) ? target().unit : "";
  function definition(key) {
    if (key === "mean_cost") return [state.target === "energy" ? "Energy" : "Cost", "asc", "Mean " + (state.target === "energy" ? "estimated GPU output energy" : "inference cost") + " over the full test set, in " + target().unit, "cost"];
    return definitions[key];
  }
  const runs = data.meta.seeds.map(String);
  const finite = value => typeof value === "number" && Number.isFinite(value);
  const format = (value, key) => {
    if (!finite(value)) return "—";
    const kind = definitions[key][3];
    if (kind === "percent") return (value * 100).toFixed(2) + "%";
    if (value !== 0 && (Math.abs(value) < .00001 || Math.abs(value) >= 1e5)) return value.toExponential(3);
    return value.toFixed(kind === "carbon" ? 5 : kind === "cost" ? (state.target === "energy" ? 2 : 6) : 4);
  };
  const parameterFormat = value => value === 0 ? "0" : (value < .0001 || value >= 10000) ? value.toExponential(3) : Number(value.toPrecision(6)).toString();
  function aggregate(values) {
    const valid = values.filter(finite);
    if (valid.length !== values.length) return {mean: null, std: null, count: valid.length};
    const mean = valid.reduce((sum, value) => sum + value, 0) / valid.length;
    const std = valid.length > 1 ? (valid.every(value => value === valid[0]) ? 0 : Math.sqrt(valid.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (valid.length - 1))) : null;
    return {mean, std, count: valid.length};
  }
  function currentRow(method) {
    const mode = modeData();
    const metrics = Object.fromEntries(mode.columns.map((key, column) => [metricName(key), aggregate(runs.map(run => mode.points[run][method][pointIndex()][column]))]));
    function scaled(metric, scale) {
      return {...metric, mean: finite(metric.mean) ? metric.mean * scale : null, std: finite(metric.std) ? metric.std * scale : null};
    }
    Object.entries(carbonKeys).forEach(([key, carbonKey]) => {
      if (!metrics[key]) return;
      if (state.target === "energy") metrics[carbonKey] = scaled(metrics[key], target().carbonScale);
      metrics[key] = scaled(metrics[key], target().scale);
    });
    // PIR is an integrated report metric, never a value interpolated at lambda.
    if (state.mode === "MCR") metrics.PIR = mode.summary.all[method].PIR;
    return metrics;
  }
  const columns = () => configs[state.mode].point.flatMap(key => state.target === "energy" && carbonKeys[key] ? [key, carbonKeys[key]] : [key]);
  const tied = (a, b) => Math.abs(a - b) <= 1e-12 * Math.max(1, Math.abs(a), Math.abs(b));
  function rankedRows() {
    const rows = data.meta.methods.map(method => ({method, metrics: currentRow(method)}));
    rows.sort((a, b) => {
      const av = a.metrics[state.sort].mean, bv = b.metrics[state.sort].mean;
      if (!finite(av) && !finite(bv)) return a.method.localeCompare(b.method);
      if (!finite(av)) return 1;
      if (!finite(bv)) return -1;
      if (tied(av, bv)) return a.method.localeCompare(b.method);
      return (av - bv) * (state.direction === "asc" ? 1 : -1);
    });
    let lastValue, lastRank;
    rows.forEach((row, index) => {
      const value = row.metrics[state.sort].mean;
      row.rank = !finite(value) ? null : finite(lastValue) && tied(value, lastValue) ? lastRank : index + 1;
      lastValue = value;
      lastRank = row.rank;
    });
    return rows;
  }
  function setDefaultSort() {
    state.sort = configs[state.mode].rank;
    state.direction = definitions[state.sort][1];
  }
  function renderControls() {
    const config = configs[state.mode], grid = modeData().grid, index = pointIndex();
    const label = (state.mode === "MCR" ? (state.target === "energy" ? "Energy preference λ" : "Cost preference λ") : config.label) + " (" + parameterUnit() + ")";
    $$("[data-target]").forEach(button => button.setAttribute("aria-pressed", button.dataset.target === state.target));
    $$("[data-mode]").forEach(button => { const active = button.dataset.mode === state.mode; button.setAttribute("aria-selected", active); button.tabIndex = active ? 0 : -1; });
    $("#routing-panel").setAttribute("aria-labelledby", "tab-" + state.mode);
    $("#mode-formula").innerHTML = window.ORBIT_METRICS[state.mode].objective;
    $("#parameter-label").textContent = label;
    $("#point-position").textContent = "Observed point " + (index + 1) + " / " + grid.length;
    $("#parameter-value").textContent = parameterFormat(physicalParameter(grid[index]));
    const range = $("#parameter");
    range.max = grid.length - 1; range.value = index;
    range.style.setProperty("--fill", (index / (grid.length - 1) * 100) + "%");
    range.setAttribute("aria-valuetext", label + " = " + parameterFormat(physicalParameter(grid[index])));
    $("#range-start").textContent = parameterFormat(physicalParameter(grid[0]));
    $("#range-end").textContent = parameterFormat(physicalParameter(grid[grid.length - 1]));
  }
  function renderTable() {
    const keys = columns();
    if (!keys.includes(state.sort)) setDefaultSort();
    const rows = rankedRows();
    $("#results-title").textContent = configs[state.mode].name + " leaderboard";
    const parameter = modeData().grid[pointIndex()];
    const carbon = state.target === "energy" ? " / " + parameterFormat(physicalParameter(parameter, target().carbonScale)) + " " + parameterUnit(target().carbonUnit) : "";
    $("#table-context").textContent = target().label + " · Observed decisions at " + configs[state.mode].symbol + " = " + parameterFormat(physicalParameter(parameter)) + " " + parameterUnit() + carbon;
    $("#table-caption").textContent = $("#results-title").textContent + ". " + $("#table-context").textContent;
    $("#ranking-table thead").innerHTML = '<tr><th scope="col">Rank / Method</th>' + keys.map(key => {
      const [label, direction, description] = definition(key), sorted = state.sort === key;
      const icon = sorted ? (state.direction === "asc" ? "↑" : "↓") : "↕";
      const unit = metricUnit(key);
      const unitLabel = unit && unit !== "USD" ? '<span class="metric-unit">' + escape(unit) + '</span>' : "";
      const subscript = state.target === "energy" && ["IBVM", "ABV", "IBVM_carbon", "ABV_carbon"].includes(key) ? '<sub>' + (key.endsWith("_carbon") ? "carbon" : "energy") + '</sub>' : "";
      return '<th scope="col" aria-sort="' + (sorted ? (state.direction === "asc" ? "ascending" : "descending") : "none") + '"><button type="button" data-sort="' + key + '" title="' + escape(description + (unit ? "; " + unit : "") + (key === "ABU" ? "" : direction === "asc" ? "; lower is better" : "; higher is better")) + '" class="' + (sorted ? "sorted" : "") + '"><span>' + escape(label) + subscript + '</span><span class="sort-icon" aria-hidden="true">' + icon + '</span></button>' + unitLabel + '</th>';
    }).join("") + "</tr>";
    const best = Object.fromEntries(keys.map(key => {
      const values = rows.map(row => row.metrics[key].mean).filter(finite);
      return [key, values.length ? (definitions[key][1] === "asc" ? Math.min(...values) : Math.max(...values)) : null];
    }));
    function rowHTML(row) {
      const rank = row.rank === null ? "—" : String(row.rank).padStart(2, "0");
      return '<tr><td><div class="method-cell"><span class="rank">' + rank + '</span><span class="method-identity">' + (affiliations[row.method] || "") + '<span class="method-name">' + escape(displayName(row.method)) + '</span></span></div></td>' + keys.map(key => {
        const metric = row.metrics[key], missing = !finite(metric.mean);
        const highlight = key !== "ABU" && !missing && tied(metric.mean, best[key]);
        const detail = missing ? (metric.count + "/" + runs.length + " runs defined") : finite(metric.std) ? "± " + format(metric.std, key) : "";
        const title = missing ? "Undefined in one or more runs" : "Full precision: " + metric.mean + (finite(metric.std) ? "; SD: " + metric.std : "");
        return '<td class="' + (missing ? "undefined" : highlight ? "best-value" : "") + '" title="' + escape(title) + '"><span class="metric-value">' + format(metric.mean, key) + '</span>' + (detail ? '<span class="metric-sd">' + detail + '</span>' : "") + '</td>';
      }).join("") + "</tr>";
    }
    $("#ranking-table tbody").innerHTML = rows.map(row => rowHTML(row)).join("");
    $("#sort-note").textContent = "Sorted by " + definition(state.sort)[0] + (metricUnit(state.sort) ? " [" + metricUnit(state.sort) + "]" : "") + (state.direction === "asc" ? " (ascending)" : " (descending)") + " · Select a column to sort";
    const note = $("#result-note");
    note.textContent = state.target === "energy" ? "Estimated GPU output energy; carbon uses " + target().carbonIntensity + " gCO₂e/kWh." : "";
    note.hidden = state.target !== "energy";
  }
  function renderMetrics() {
    // Replacing this content, rather than appending sections, keeps only the active scenario visible.
    const metrics = window.ORBIT_METRICS[state.mode];
    if ($("#metric-details").dataset.scenario === state.mode) return;
    $("#metrics-title").textContent = metrics.title;
    $("#metric-details").dataset.scenario = state.mode;
    $("#metric-details").innerHTML = metrics.html;
  }
  function cleanLocation() {
    if (!location.search) return;
    // Older shared links still open their selected view, then show the clean homepage URL.
    try { history.replaceState(history.state, "", location.pathname + location.hash); } catch (_) { /* file:// remains usable */ }
  }
  function render() {renderControls(); renderTable(); renderMetrics();}
  function restoreLegacySelection() {
    const params = new URLSearchParams(window.ORBIT_INITIAL_SEARCH || location.search);
    delete window.ORBIT_INITIAL_SEARCH;
    if (data.targets[params.get("target")]) state.target = params.get("target");
    // Historical P/B/G links are accepted only at this URL input boundary.
    const legacyModes = {P: "MCR", B: "ICR", G: "ACR"};
    const requestedMode = (params.get("mode") || "").toUpperCase();
    const mode = legacyModes[requestedMode] || requestedMode;
    if (configs[mode]) state.mode = mode;
    // Legacy view and seed parameters are deliberately ignored: the page always uses all runs.
    const index = Number(params.get("point"));
    if (params.has("point") && Number.isInteger(index) && index >= 0 && index < modeData().grid.length) state.indices[state.target][state.mode] = index;
    setDefaultSort();
    const sort = metricName(params.get("sort"));
    if (columns().includes(sort)) state.sort = sort;
    if (["asc", "desc"].includes(params.get("direction"))) state.direction = params.get("direction");
  }
  $$("[data-target]").forEach(button => button.addEventListener("click", () => {state.target = button.dataset.target; setDefaultSort(); render();}));
  $$("[data-mode]").forEach(button => button.addEventListener("click", () => {state.mode = button.dataset.mode; setDefaultSort(); render();}));
  $(".mode-tabs").addEventListener("keydown", event => {
    const previous = "ArrowLeft";
    const nextKey = "ArrowRight";
    if (![previous, nextKey, "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const tabs = $$("[data-mode]"), index = tabs.findIndex(button => button.dataset.mode === state.mode);
    const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : (index + (event.key === nextKey ? 1 : -1) + tabs.length) % tabs.length;
    tabs[next].click(); tabs[next].focus();
  });
  $("#parameter").addEventListener("input", event => {state.indices[state.target][state.mode] = Number(event.target.value); render();});
  $("#ranking-table thead").addEventListener("click", event => { const button = event.target.closest("button[data-sort]"); if (!button) return; const key = button.dataset.sort; state.direction = state.sort === key ? (state.direction === "asc" ? "desc" : "asc") : definitions[key][1]; state.sort = key; renderTable(); $("[data-sort='" + key + "']").focus(); });
  restoreLegacySelection(); cleanLocation(); render();
})();

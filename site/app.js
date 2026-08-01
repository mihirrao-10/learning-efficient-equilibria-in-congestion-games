"use strict";

const LABELS = {
  best_response: "Asynchronous best response",
  fictitious_play: "Fictitious play",
  hedge: "Hedge / multiplicative weights",
  independent_q: "Independent Q-learning",
  pigou: "Pigou network",
  parallel_links: "Parallel-link load balancing",
  grid: "Two-class grid",
  social_latency: "True social latency",
  running_average_social_latency: "Running-average true latency",
  exploitability: "Current-profile exploitability",
  potential: "Perceived-game potential",
  average_external_regret: "Maximum average external regret",
  cce_gap: "Empirical CCE deviation gap",
  toll_revenue: "Toll revenue",
  generalized_cost: "Total generalized private cost",
};

const state = { explorer: null, exact: null, findings: null };
const controls = {};
const STATIC_FALLBACKS = {
  social_latency: "assets/social-latency-trajectories.svg",
  running_average_social_latency: "assets/running-average-latency.svg",
  exploitability: "assets/exploitability.svg",
  potential: "assets/potential-descent.svg",
  average_external_regret: "assets/external-regret.svg",
  cce_gap: "assets/empirical-cce-gap.svg",
  toll_revenue: "assets/tolling-efficiency.svg",
  generalized_cost: "assets/learning-comparison.svg",
};

async function loadData() {
  const [explorer, exact, findings] = await Promise.all([
    fetch("data/explorer.json").then(checkResponse),
    fetch("data/exact.json").then(checkResponse),
    fetch("data/findings.json").then(checkResponse),
  ]);
  state.explorer = explorer;
  state.exact = exact;
  state.findings = findings;
  initializeControls();
  renderAll();
}

function checkResponse(response) {
  if (!response.ok) throw new Error(`Generated data request failed (${response.status}).`);
  return response.json();
}

function byId(id) { return document.getElementById(id); }

function initializeControls() {
  controls.benchmark = byId("benchmark-control");
  controls.algorithm = byId("algorithm-control");
  controls.toll = byId("toll-control");
  controls.metric = byId("metric-control");
  controls.seed = byId("seed-control");
  fillSelect(controls.benchmark, state.explorer.benchmarks, LABELS);
  fillSelect(controls.algorithm, state.explorer.algorithms, LABELS);
  fillSelect(controls.metric, state.explorer.metrics, LABELS);
  controls.metric.value = "social_latency";
  for (const control of Object.values(controls)) control.addEventListener("change", renderExplorer);
  controls.benchmark.addEventListener("change", renderSeedOptions);
  controls.algorithm.addEventListener("change", renderSeedOptions);
  controls.toll.addEventListener("change", renderSeedOptions);
  renderSeedOptions();
}

function fillSelect(select, values, labels) {
  select.replaceChildren(...values.map((value) => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = labels[value] || value;
    return option;
  }));
}

function selectedCondition() {
  return state.explorer.conditions.find((condition) =>
    condition.benchmark === controls.benchmark.value &&
    condition.algorithm === controls.algorithm.value &&
    String(condition.tolled) === controls.toll.value);
}

function renderSeedOptions() {
  const condition = selectedCondition();
  const previous = controls.seed.value;
  const options = [{ value: "aggregate", label: "Aggregate · 95% CI" }];
  if (condition) {
    for (const seed of condition.seeds) options.push({ value: String(seed), label: `Individual seed · ${seed}` });
  }
  controls.seed.replaceChildren(...options.map(({ value, label }) => {
    const option = document.createElement("option"); option.value = value; option.textContent = label; return option;
  }));
  if (options.some((option) => option.value === previous)) controls.seed.value = previous;
  renderExplorer();
}

function renderAll() {
  renderExplorer();
  renderFindings();
  renderExactTable();
  byId("suite-meta").textContent = `${state.explorer.seed_count} paired seeds · ${state.explorer.horizon} rounds · ${state.explorer.uncertainty}`;
  byId("pigou-generated").textContent = state.findings.case_studies.pigou;
  byId("braess-generated").textContent = state.findings.case_studies.braess;
}

function renderExplorer() {
  if (!state.explorer || !controls.benchmark) return;
  const condition = selectedCondition();
  if (!condition) return;
  const metric = controls.metric.value;
  const aggregate = controls.seed.value === "aggregate";
  const series = aggregate ? condition.trajectory[metric] : condition.individual[controls.seed.value][metric];
  const chartIsInteractive = renderChart(condition.steps, series, metric, aggregate);
  const values = aggregate ? series.mean : series;
  const selection = `${LABELS[metric]} for ${LABELS[condition.benchmark]}, ${LABELS[condition.algorithm]}, ${condition.tolled ? "with marginal tolls" : "untolled"}, ${aggregate ? `${condition.seeds.length}-seed mean` : `seed ${controls.seed.value}`}`;
  const chartSummary = `${selection}. Value starts at ${formatNumber(values[0])} and ends at ${formatNumber(values[values.length - 1])} over rounds ${condition.steps[0]} through ${condition.steps[condition.steps.length - 1]}.`;
  byId("trajectory-chart").setAttribute("aria-label", chartSummary);
  byId("chart-data-summary").textContent = chartSummary;
  byId("terminal-latency").textContent = formatNumber(condition.terminal.social_latency_mean);
  byId("terminal-exploitability").textContent = formatNumber(condition.terminal.exploitability_mean);
  const reference = state.exact.references[condition.benchmark]?.[String(condition.tolled)];
  byId("equilibrium-reference").textContent = reference ? formatRange(reference.best_equilibrium_social_latency, reference.worst_equilibrium_social_latency) : "Profile space above exact threshold";
  byId("optimum-reference").textContent = reference ? formatNumber(reference.optimal_social_latency) : "Not enumerated exactly";
  renderRoutes(condition.terminal.action_frequencies_mean);
  renderNetwork(condition.network, condition.terminal.edge_loads_mean);
  byId("chart-caption").textContent = chartIsInteractive
    ? (aggregate ? condition.uncertainty : `One deterministic run with seed ${controls.seed.value}; no uncertainty band.`)
    : `Plotly is unavailable. The static ${LABELS[metric].toLowerCase()} overview is not specific to every selected control; the numeric outcomes and network still reflect this selection.`;
}

function renderChart(steps, series, metric, aggregate) {
  const fallback = byId("chart-fallback");
  const chart = byId("trajectory-chart");
  if (!window.Plotly) {
    chart.style.display = "none";
    fallback.style.display = "block";
    fallback.src = STATIC_FALLBACKS[metric] || STATIC_FALLBACKS.social_latency;
    fallback.alt = `Static ${LABELS[metric].toLowerCase()} overview generated from experiment results; it is not specific to every explorer control.`;
    return false;
  }
  fallback.style.display = "none"; chart.style.display = "block";
  const traces = [];
  if (aggregate) {
    traces.push({ x: steps, y: series.upper_95_ci, mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false });
    traces.push({ x: steps, y: series.lower_95_ci, mode: "lines", fill: "tonexty", fillcolor: "rgba(15,118,110,0.14)", line: { width: 0 }, hoverinfo: "skip", name: "95% CI" });
    traces.push({ x: steps, y: series.mean, mode: "lines", name: "Mean", line: { color: "#0f766e", width: 3 } });
  } else traces.push({ x: steps, y: series, mode: "lines", name: "Seed", line: { color: "#c2415d", width: 3 } });
  window.Plotly.react(chart, traces, {
    margin: { t: 20, r: 18, b: 54, l: 70 }, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff",
    font: { family: "Inter, system-ui, sans-serif", color: "#101820" },
    xaxis: { title: "Round", gridcolor: "#e5eaf0", zeroline: false },
    yaxis: { title: LABELS[metric], gridcolor: "#e5eaf0", rangemode: "tozero" },
    showlegend: aggregate, legend: { orientation: "h", x: 0, y: 1.08 },
    hovermode: "x unified",
  }, { responsive: true, displayModeBar: false });
  return true;
}

function renderRoutes(frequencies) {
  const container = byId("route-distribution");
  const entries = Object.entries(frequencies).sort((left, right) => right[1] - left[1]);
  container.replaceChildren(...entries.map(([name, value]) => {
    const row = document.createElement("div"); row.className = "route-row";
    const label = document.createElement("span"); label.textContent = name;
    const track = document.createElement("span"); track.className = "route-track";
    const fill = document.createElement("span"); fill.className = "route-fill"; fill.style.width = `${Math.max(0, Math.min(100, value * 100))}%`; track.append(fill);
    const number = document.createElement("span"); number.textContent = `${(value * 100).toFixed(0)}%`;
    row.append(label, track, number); return row;
  }));
}

function renderNetwork(network, loads) {
  const svg = byId("network-view");
  svg.replaceChildren();
  const ns = "http://www.w3.org/2000/svg";
  const defs = document.createElementNS(ns, "defs");
  const marker = document.createElementNS(ns, "marker"); marker.setAttribute("id", "arrow"); marker.setAttribute("viewBox", "0 0 10 10"); marker.setAttribute("refX", "9"); marker.setAttribute("refY", "5"); marker.setAttribute("markerWidth", "7"); marker.setAttribute("markerHeight", "7"); marker.setAttribute("orient", "auto-start-reverse");
  const arrow = document.createElementNS(ns, "path"); arrow.setAttribute("d", "M 0 0 L 10 5 L 0 10 z"); arrow.setAttribute("fill", "#64748b"); marker.append(arrow); defs.append(marker); svg.append(defs);
  const maxLoad = Math.max(1, ...Object.values(loads));
  for (const edge of network.edges) {
    const source = network.nodes.find((node) => node.id === edge.source); const target = network.nodes.find((node) => node.id === edge.target); if (!source || !target) continue;
    const offset = Number(edge.offset || 0);
    const dx = target.x - source.x; const dy = target.y - source.y; const length = Math.max(1, Math.hypot(dx, dy));
    const controlX = (source.x + target.x) / 2 - (dy / length) * offset;
    const controlY = (source.y + target.y) / 2 + (dx / length) * offset;
    const line = document.createElementNS(ns, "path"); line.setAttribute("d", `M ${source.x} ${source.y} Q ${controlX} ${controlY} ${target.x} ${target.y}`); line.setAttribute("fill", "none"); line.setAttribute("stroke", "#64748b"); line.setAttribute("stroke-width", String(2 + 9 * (loads[edge.id] || 0) / maxLoad)); line.setAttribute("marker-end", "url(#arrow)"); line.setAttribute("opacity", "0.78"); svg.append(line);
    const text = document.createElementNS(ns, "text"); text.setAttribute("x", String(controlX)); text.setAttribute("y", String(controlY - 8)); text.setAttribute("text-anchor", "middle"); text.setAttribute("font-size", "12"); text.setAttribute("font-weight", "700"); text.setAttribute("paint-order", "stroke"); text.setAttribute("stroke", "white"); text.setAttribute("stroke-width", "4"); text.setAttribute("fill", "#101820"); text.textContent = `${edge.id}: k=${formatNumber(loads[edge.id] || 0)} · c=${edge.latency_label}${edge.toll_label ? ` · τ=${edge.toll_label}` : ""}`; svg.append(text);
  }
  for (const node of network.nodes) {
    const circle = document.createElementNS(ns, "circle"); circle.setAttribute("cx", node.x); circle.setAttribute("cy", node.y); circle.setAttribute("r", node.kind === "terminal" ? "22" : "17"); circle.setAttribute("fill", node.kind === "source" ? "#0f766e" : node.kind === "terminal" ? "#c2415d" : "#ffffff"); circle.setAttribute("stroke", "#101820"); circle.setAttribute("stroke-width", "2"); svg.append(circle);
    const text = document.createElementNS(ns, "text"); text.setAttribute("x", node.x); text.setAttribute("y", String(node.y + 5)); text.setAttribute("text-anchor", "middle"); text.setAttribute("font-size", "13"); text.setAttribute("font-weight", "800"); text.setAttribute("fill", node.kind === "internal" ? "#101820" : "#ffffff"); text.textContent = node.label; svg.append(text);
  }
  const loadSummary = Object.entries(loads)
    .map(([edge, load]) => `${edge} ${formatNumber(load)}`)
    .join(", ");
  byId("network-data-summary").textContent = `Terminal mean edge loads: ${loadSummary}. Edge labels state latency functions${network.edges.some((edge) => edge.toll_label) ? " and identify the marginal toll policy separately" : " and there are no tolls"}.`;
}

function renderFindings() {
  const container = byId("findings-grid");
  container.replaceChildren(...state.findings.cards.map((finding) => {
    const article = document.createElement("article"); article.className = "finding";
    const value = document.createElement("p"); value.className = "finding-value"; value.textContent = finding.value;
    const title = document.createElement("h3"); title.textContent = finding.title;
    const text = document.createElement("p"); text.textContent = finding.text;
    article.append(value, title, text); return article;
  }));
}

function renderExactTable() {
  const body = byId("exact-table").querySelector("tbody");
  body.replaceChildren(...state.exact.rows.map((row) => {
    const tr = document.createElement("tr");
    const values = [row.instance, row.tolled ? "Marginal tolls" : "Untolled", String(row.equilibrium_count), formatNumber(row.optimal_social_latency), formatNumber(row.price_of_anarchy), formatNumber(row.price_of_stability)];
    for (const [index, value] of values.entries()) { const cell = document.createElement(index === 0 ? "th" : "td"); if (index === 0) cell.setAttribute("scope", "row"); cell.textContent = value; tr.append(cell); }
    return tr;
  }));
}

function formatNumber(value) { return Number.isFinite(Number(value)) ? Number(value).toFixed(3).replace(/\.000$/, "") : "—"; }
function formatRange(low, high) { if (low == null || high == null) return "No pure equilibrium found"; return Math.abs(low - high) < 1e-9 ? formatNumber(low) : `${formatNumber(low)}–${formatNumber(high)}`; }

loadData().catch((error) => {
  console.error(error);
  byId("suite-meta").textContent = "Generated data could not be loaded. Static figures remain available.";
  byId("trajectory-chart").style.display = "none";
  byId("chart-fallback").style.display = "block";
});

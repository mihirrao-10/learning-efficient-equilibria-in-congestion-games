"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const EXPECTED_SCHEMA_VERSION = 2;
const RESULT_SCHEMA_VERSION = 1;
const CHART_HEIGHT = 270;
const browserErrors = [];

window.addEventListener("error", (event) => {
  browserErrors.push(event.message || "uncaught browser error");
});
window.addEventListener("unhandledrejection", (event) => {
  browserErrors.push(String(event.reason || "unhandled promise rejection"));
});

const NETWORKS = {
  pigou: {
    label: "Pigou: two competing roads",
    shortLabel: "Pigou",
    explanation: "Pigou has one constant road and one road whose latency rises with normalized load.",
    routeLabels: ["Constant road", "Congestion road"],
    watch: "Watch whether learning produces stability, and whether that stable split matches the exact social optimum.",
  },
  braess: {
    label: "Braess: the harmful shortcut",
    shortLabel: "Braess",
    explanation: "Braess adds a zero-cost central shortcut to two routes that mix constant and load-dependent edges.",
    routeLabels: ["Upper route", "Lower route", "Shortcut route"],
    watch: "Watch use of the central v-w edge and compare the learned profile with the exact finite references.",
  },
  parallel_links: {
    label: "Parallel links: load balancing",
    shortLabel: "Parallel links",
    explanation: "Three parallel roads offer different load-dependent costs, and more than one stable load split can exist.",
    routeLabels: ["Link A", "Link B", "Link C"],
    watch: "Watch which equilibrium is selected, not only whether exploitability reaches zero.",
  },
  grid: {
    label: "Grid: shared edges",
    shortLabel: "Grid",
    explanation: "Two origin-destination classes each choose among four paths, with shared directed edges coupling their costs.",
    routeLabels: ["Path 1 across OD classes", "Path 2 across OD classes", "Path 3 across OD classes", "Path 4 across OD classes"],
    watch: "Use the edge inspector to see how several route choices combine into local grid loads.",
  },
};

const ALGORITHMS = {
  best_response: {
    label: "Asynchronous best response",
    explanation: "One selected agent observes exact current unilateral generalized costs and moves only for a strict improvement.",
    watch: "Potential descent must stop, but the terminal equilibrium need not be the most efficient one.",
  },
  fictitious_play: {
    label: "Fictitious play",
    explanation: "Every agent uses the game model and product-form empirical opponent frequencies to compute exact expected route costs.",
    watch: "A response to historical beliefs can differ from a response to the latest pure profile.",
  },
  hedge: {
    label: "Hedge",
    explanation: "Every agent observes the complete realized counterfactual cost vector and updates normalized log weights for all routes.",
    watch: "Compare maximum average external regret with current-profile exploitability; they answer different questions.",
  },
  independent_q: {
    label: "Independent Q-learning",
    explanation: "Each learner observes only experienced generalized cost, updates the chosen route, and explores in a nonstationary multi-agent environment.",
    watch: "A final profile can look stable even when the time-average deviation diagnostic tells a different story.",
  },
};

const INCENTIVES = {
  false: {
    label: "No tolls",
    explanation: "Without tolls, private route comparisons omit the delay a choice imposes on other users.",
  },
  true: {
    label: "Marginal-externality tolls",
    explanation: "With tolls, generalized private cost adds the configured discrete marginal externality; true social latency still excludes payments.",
  },
};

const state = {
  explorer: null,
  findings: null,
  exact: null,
  replay: null,
  frame: 0,
  timer: null,
  selectedEdge: null,
  activeTab: "network-tab",
  learningMode: "shares",
  reducedMotion: window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  resizeFrame: null,
};

const controls = {};

function byId(id) {
  return document.getElementById(id);
}

function svgElement(name, attributes = {}) {
  const element = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attributes)) {
    if (value !== null && value !== undefined) element.setAttribute(key, String(value));
  }
  return element;
}

function svgText(value, attributes = {}) {
  const element = svgElement("text", attributes);
  element.textContent = value;
  return element;
}

function formatNumber(value, digits = 3) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "Unavailable";
  return new Intl.NumberFormat("en-US", {
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  }).format(Math.abs(number) < 1e-10 ? 0 : number);
}

function formatPercent(value, digits = 1) {
  return `${formatNumber(value, digits)}%`;
}

function titleCase(value) {
  return String(value)
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url.pathname} returned ${response.status}`);
  return response.json();
}

function validateExplorer(payload) {
  if (!payload || payload.schema_version !== EXPECTED_SCHEMA_VERSION) {
    throw new Error("unsupported replay schema");
  }
  const requiredArrays = ["algorithms", "benchmarks", "toll_conditions", "replays"];
  if (requiredArrays.some((name) => !Array.isArray(payload[name]) || !payload[name].length)) {
    throw new Error("incomplete replay controls");
  }
  if (!payload.replay_networks || !payload.references || !Number.isFinite(payload.representative_seed)) {
    throw new Error("missing replay metadata");
  }

  const expectedKeys = new Set();
  for (const benchmark of Object.keys(NETWORKS)) {
    for (const algorithm of Object.keys(ALGORITHMS)) {
      for (const tolled of [false, true]) expectedKeys.add(`${benchmark}:${algorithm}:${tolled}`);
    }
  }

  for (const replay of payload.replays) {
    const trajectory = replay?.trajectory;
    const series = [
      trajectory?.steps,
      trajectory?.profiles,
      trajectory?.edge_loads,
      trajectory?.social_latency,
      trajectory?.exploitability,
      trajectory?.average_external_regret,
      trajectory?.updated_agents,
      trajectory?.action_changed,
    ];
    if (!trajectory || series.some((values) => !Array.isArray(values) || values.length !== trajectory.steps.length)) {
      throw new Error("incomplete replay trajectory");
    }
    if (!trajectory.steps.length || !Array.isArray(replay.edge_order)) {
      throw new Error("empty replay trajectory");
    }
    if (trajectory.edge_loads.some((loads) => loads.length !== replay.edge_order.length)) {
      throw new Error("edge load order mismatch");
    }
    expectedKeys.delete(`${replay.benchmark}:${replay.algorithm}:${replay.tolled}`);
  }
  if (expectedKeys.size) throw new Error("missing public replay conditions");
  return payload;
}

function validateFindings(payload) {
  if (!payload || payload.schema_version !== RESULT_SCHEMA_VERSION || !payload.evidence) {
    throw new Error("unsupported findings schema");
  }
  const evidence = payload.evidence;
  const required = ["algorithm_summary", "best_response", "hedge", "toll_ablation", "pigou", "braess"];
  if (required.some((key) => evidence[key] === undefined)) throw new Error("incomplete findings evidence");
  return payload;
}

function validateExact(payload) {
  if (!payload || payload.schema_version !== RESULT_SCHEMA_VERSION || !payload.references || !payload.braess) {
    throw new Error("unsupported exact-analysis schema");
  }
  if (!Array.isArray(payload.pigou_scaling) || !Array.isArray(payload.rows)) {
    throw new Error("incomplete exact-analysis artifact");
  }
  return payload;
}

function assertArtifactMatch(...payloads) {
  const hashes = new Set(payloads.filter(Boolean).map((payload) => payload.config_hash));
  if (hashes.size > 1) throw new Error("generated artifacts have different configuration hashes");
}

function fillSelect(select, values, labels) {
  select.replaceChildren(...values.map((value) => {
    const option = document.createElement("option");
    option.value = String(value);
    option.textContent = labels[value] || String(value);
    return option;
  }));
}

function bindControls() {
  controls.network = byId("network-control");
  controls.algorithm = byId("algorithm-control");
  controls.toll = byId("toll-control");
  controls.play = byId("play-control");
  controls.reset = byId("reset-control");
  controls.round = byId("round-control");
  controls.roundValue = byId("round-value");
  controls.tabs = [byId("network-tab"), byId("cost-tab"), byId("learning-tab")];
  controls.shareMode = byId("route-share-mode");
  controls.deviationMode = byId("deviation-mode");

  for (const select of [controls.network, controls.algorithm, controls.toll]) {
    select.addEventListener("change", selectReplay);
  }
  controls.play.addEventListener("click", togglePlayback);
  controls.reset.addEventListener("click", resetReplay);
  controls.round.addEventListener("input", () => {
    pauseReplay();
    state.frame = Number(controls.round.value);
    renderReplay(false);
  });

  for (const tab of controls.tabs) {
    tab.addEventListener("click", () => activateTab(tab.id, false));
    tab.addEventListener("keydown", handleTabKeydown);
  }
  controls.shareMode.addEventListener("click", () => setLearningMode("shares"));
  controls.deviationMode.addEventListener("click", () => setLearningMode("deviation"));

  for (const link of document.querySelectorAll("[data-network-preset]")) {
    link.addEventListener("click", () => {
      const network = link.getAttribute("data-network-preset");
      if (!state.explorer || !NETWORKS[network]) return;
      controls.network.value = network;
      selectReplay();
    });
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pauseReplay();
  });

  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const updateMotionPreference = (event) => {
    state.reducedMotion = event.matches;
  };
  if (typeof motion.addEventListener === "function") motion.addEventListener("change", updateMotionPreference);

  const shell = document.querySelector(".interactive-shell");
  if ("ResizeObserver" in window && shell) {
    const observer = new ResizeObserver(() => {
      if (!state.replay || state.resizeFrame !== null) return;
      state.resizeFrame = window.requestAnimationFrame(() => {
        state.resizeFrame = null;
        renderActiveView();
      });
    });
    observer.observe(shell);
  }
}

function handleTabKeydown(event) {
  const available = controls.tabs.filter((tab) => !tab.disabled);
  const index = available.indexOf(event.currentTarget);
  if (index < 0) return;
  let next = null;
  if (event.key === "ArrowRight") next = available[(index + 1) % available.length];
  if (event.key === "ArrowLeft") next = available[(index - 1 + available.length) % available.length];
  if (event.key === "Home") next = available[0];
  if (event.key === "End") next = available[available.length - 1];
  if (!next) return;
  event.preventDefault();
  activateTab(next.id, true);
}

function activateTab(tabId, focus = false) {
  const requested = byId(tabId);
  if (!requested || requested.disabled) return;
  state.activeTab = tabId;
  for (const tab of controls.tabs) {
    const selected = tab.id === tabId;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    const panel = byId(tab.getAttribute("aria-controls"));
    panel.hidden = !selected;
  }
  if (focus) requested.focus();
  renderActiveView();
}

function setLearningMode(mode) {
  state.learningMode = mode;
  controls.shareMode.setAttribute("aria-pressed", String(mode === "shares"));
  controls.deviationMode.setAttribute("aria-pressed", String(mode === "deviation"));
  if (state.activeTab === "learning-tab") renderLearningChart();
}

function initializeExplorer(payload) {
  state.explorer = validateExplorer(payload);
  const networkOrder = ["pigou", "braess", "parallel_links", "grid"]
    .filter((network) => payload.benchmarks.includes(network));
  const algorithmOrder = ["best_response", "fictitious_play", "hedge", "independent_q"]
    .filter((algorithm) => payload.algorithms.includes(algorithm));
  fillSelect(
    controls.network,
    networkOrder,
    Object.fromEntries(Object.entries(NETWORKS).map(([key, value]) => [key, value.label])),
  );
  fillSelect(
    controls.algorithm,
    algorithmOrder,
    Object.fromEntries(Object.entries(ALGORITHMS).map(([key, value]) => [key, value.label])),
  );
  fillSelect(controls.toll, [false, true], {
    false: INCENTIVES.false.label,
    true: INCENTIVES.true.label,
  });
  const parameters = new URLSearchParams(window.location.search);
  const requestedNetwork = parameters.get("network");
  const requestedAlgorithm = parameters.get("algorithm");
  const requestedToll = parameters.get("toll");
  controls.network.value = networkOrder.includes(requestedNetwork) ? requestedNetwork : "pigou";
  controls.algorithm.value = algorithmOrder.includes(requestedAlgorithm) ? requestedAlgorithm : "best_response";
  controls.toll.value = ["true", "false"].includes(requestedToll) ? requestedToll : "false";
  for (const control of [controls.network, controls.algorithm, controls.toll, ...controls.tabs.slice(1), controls.shareMode, controls.deviationMode]) {
    control.disabled = false;
  }
  selectReplay();
  applyRequestedView(parameters);
}

function applyRequestedView(parameters) {
  if (!state.replay) return;
  const requestedFrame = parameters.get("frame");
  const last = state.replay.trajectory.steps.length - 1;
  if (requestedFrame === "middle") state.frame = Math.floor(last / 2);
  else if (requestedFrame === "final") state.frame = last;
  else if (requestedFrame !== null && Number.isFinite(Number(requestedFrame))) {
    state.frame = Math.max(0, Math.min(last, Math.round(Number(requestedFrame))));
  }
  const requestedMode = parameters.get("mode");
  if (["shares", "deviation"].includes(requestedMode)) setLearningMode(requestedMode);
  const requestedTab = `${parameters.get("tab")}-tab`;
  if (controls.tabs.some((tab) => tab.id === requestedTab)) activateTab(requestedTab, false);
  renderReplay(false);
}

function selectReplay() {
  if (!state.explorer) return;
  pauseReplay();
  const benchmark = controls.network.value;
  const algorithm = controls.algorithm.value;
  const tolled = controls.toll.value === "true";
  const replay = state.explorer.replays.find((candidate) => (
    candidate.benchmark === benchmark
    && candidate.algorithm === algorithm
    && candidate.tolled === tolled
  ));
  if (!replay) {
    showReplayError("That generated replay condition is missing.");
    return;
  }
  state.replay = replay;
  state.frame = 0;
  state.selectedEdge = null;
  controls.round.min = "0";
  controls.round.max = String(replay.trajectory.steps.length - 1);
  controls.round.value = "0";
  controls.round.disabled = false;
  controls.play.disabled = false;
  controls.reset.disabled = false;
  const status = byId("simulation-status");
  status.className = "status-message ready";
  status.replaceChildren(document.createTextNode(
    `Checked data loaded: ${state.explorer.replays.length} conditions, representative seed ${state.explorer.representative_seed}.`,
  ));
  renderReplay(true);
}

function replayNetwork() {
  if (!state.explorer || !state.replay) return null;
  return state.explorer.replay_networks[`${state.replay.benchmark}:${state.replay.tolled}`] || null;
}

function replayReference() {
  if (!state.explorer || !state.replay) return null;
  return state.explorer.references?.[state.replay.benchmark]?.[String(state.replay.tolled)] || null;
}

function currentValues() {
  const trajectory = state.replay.trajectory;
  const index = Math.max(0, Math.min(state.frame, trajectory.steps.length - 1));
  return {
    index,
    step: trajectory.steps[index],
    profile: trajectory.profiles[index],
    edgeLoads: trajectory.edge_loads[index],
    socialLatency: trajectory.social_latency[index],
    exploitability: trajectory.exploitability[index],
    averageRegret: trajectory.average_external_regret[index],
    updatedAgent: trajectory.updated_agents[index],
    actionChanged: trajectory.action_changed[index],
  };
}

function renderConditionBrief() {
  const network = NETWORKS[state.replay.benchmark];
  const algorithm = ALGORITHMS[state.replay.algorithm];
  const incentive = INCENTIVES[String(state.replay.tolled)];
  byId("condition-title").textContent = `${network.shortLabel} | ${algorithm.label} | ${incentive.label}`;
  byId("setting-summary").textContent = `${network.explanation} ${algorithm.explanation} ${incentive.explanation} ${network.watch} ${algorithm.watch}`;
}

function renderReplay(announce = false) {
  if (!state.replay) return;
  const values = currentValues();
  const reference = replayReference();
  const network = replayNetwork();
  if (!network || !reference) {
    showReplayError("The replay topology or exact reference is missing.");
    return;
  }

  state.frame = values.index;
  controls.round.value = String(values.index);
  controls.roundValue.value = String(values.step);
  controls.roundValue.textContent = String(values.step);
  renderConditionBrief();

  byId("current-latency").textContent = formatNumber(values.socialLatency);
  byId("optimum-reference").textContent = formatNumber(reference.optimal_social_latency);
  const useRegret = state.replay.algorithm === "hedge";
  const deviationValue = useRegret ? values.averageRegret : values.exploitability;
  byId("deviation-label").textContent = useRegret ? "Maximum average external regret" : "Exploitability";
  byId("current-deviation").textContent = formatNumber(deviationValue);
  byId("deviation-definition").innerHTML = useRegret
    ? "<strong>Maximum average external regret</strong> is the largest, across agents, average cost advantage of the best fixed route in hindsight. It describes the history, not only this profile."
    : "<strong>Exploitability</strong> is the largest current generalized-cost reduction available through one unilateral route change.";

  renderNetwork(network, values);
  renderRouteState(network, values.profile);
  renderSummary(network, values, reference, useRegret);
  renderCaption(values);
  renderActiveView();

  if (announce) {
    byId("simulation-summary").setAttribute("aria-live", "polite");
  }
}

function routeCounts(profile, actionCount) {
  const counts = Array.from({ length: actionCount }, () => 0);
  for (const action of profile) {
    if (Number.isInteger(action) && action >= 0 && action < counts.length) counts[action] += 1;
  }
  return counts;
}

function routeNames(network) {
  const configured = NETWORKS[state.replay.benchmark].routeLabels;
  const actionCount = Math.max(...network.agents.map((agent) => agent.actions.length));
  return Array.from({ length: actionCount }, (_, index) => (
    configured[index] || network.agents[0]?.actions[index]?.name || `Route ${index + 1}`
  ));
}

function renderRouteState(network, profile) {
  const names = routeNames(network);
  const counts = routeCounts(profile, names.length);
  const list = byId("route-count-list");
  list.replaceChildren(...names.map((name, index) => {
    const item = document.createElement("li");
    const label = document.createElement("span");
    const value = document.createElement("strong");
    label.textContent = name;
    const noun = counts[index] === 1 ? "agent" : "agents";
    value.textContent = `${counts[index]} ${noun} | ${formatPercent(100 * counts[index] / network.population, 0)}`;
    item.append(label, value);
    return item;
  }));
}

function renderSummary(network, values, reference, useRegret) {
  const names = routeNames(network);
  const counts = routeCounts(values.profile, names.length);
  const split = counts.map((count, index) => `${count} on ${names[index]}`).join(", ");
  const initialization = values.step === 0;
  const prefix = initialization ? "Initialization" : `Recorded round ${values.step}`;
  const metric = useRegret
    ? `maximum average external regret is ${formatNumber(values.averageRegret)}`
    : `exploitability is ${formatNumber(values.exploitability)}`;
  let update = "";
  if (!initialization && Number.isInteger(values.updatedAgent)) {
    update = values.actionChanged
      ? ` Agent ${values.updatedAgent + 1} changed routes at this recorded update.`
      : ` Agent ${values.updatedAgent + 1} was selected and stayed.`;
  }
  const ending = initialization
    ? " This is the paired exogenous starting profile, not a learned outcome."
    : "";
  byId("simulation-summary").textContent = `${prefix}: ${split}. True social latency is ${formatNumber(values.socialLatency)}, the exact optimum is ${formatNumber(reference.optimal_social_latency)}, and ${metric}.${update}${ending}`;
}

function renderCaption(values) {
  const replay = state.replay;
  const carried = values.step > replay.rounds_completed
    ? ` The algorithm stopped at round ${replay.rounds_completed}; this later checkpoint carries its terminal profile forward.`
    : "";
  byId("simulation-caption").textContent = `Representative seed ${replay.seed}; generated ${NETWORKS[replay.benchmark].shortLabel} / ${ALGORITHMS[replay.algorithm].label} / ${INCENTIVES[String(replay.tolled)].label} replay.${carried} The browser displays checked profiles and does not make new route decisions.`;
}

function projectedNodes(network, width, height) {
  const xs = network.nodes.map((node) => node.x);
  const ys = network.nodes.map((node) => node.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const verticalMargin = width < 520 ? 56 : 42;
  const map = new Map();
  for (const node of network.nodes) {
    const x = maxX === minX ? width / 2 : 48 + ((node.x - minX) / (maxX - minX)) * (width - 96);
    const y = maxY === minY
      ? height / 2
      : verticalMargin + ((node.y - minY) / (maxY - minY)) * (height - 2 * verticalMargin);
    map.set(node.id, { ...node, x, y });
  }
  return map;
}

function edgeGeometry(edge, nodes) {
  const sourceNode = nodes.get(edge.source);
  const targetNode = nodes.get(edge.target);
  const dx = targetNode.x - sourceNode.x;
  const dy = targetNode.y - sourceNode.y;
  const distance = Math.max(1, Math.hypot(dx, dy));
  const ux = dx / distance;
  const uy = dy / distance;
  const start = { x: sourceNode.x + ux * 15, y: sourceNode.y + uy * 15 };
  const end = { x: targetNode.x - ux * 18, y: targetNode.y - uy * 18 };
  const offset = Number(edge.offset || 0) * 0.72;
  const control = {
    x: (start.x + end.x) / 2 - uy * offset,
    y: (start.y + end.y) / 2 + ux * offset,
  };
  const midpoint = {
    x: 0.25 * start.x + 0.5 * control.x + 0.25 * end.x,
    y: 0.25 * start.y + 0.5 * control.y + 0.25 * end.y,
  };
  return {
    d: `M ${start.x} ${start.y} Q ${control.x} ${control.y} ${end.x} ${end.y}`,
    midpoint,
    perpendicular: { x: -uy, y: ux },
  };
}

function renderNetwork(network, values) {
  const svg = byId("network-view");
  const measuredWidth = Math.floor(svg.getBoundingClientRect().width || svg.parentElement?.clientWidth || 680);
  const width = Math.max(320, measuredWidth);
  const height = width < 520 ? 270 : 310;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("overflow", "hidden");
  svg.replaceChildren();

  const title = svgElement("title", { id: "network-view-title" });
  title.textContent = `${NETWORKS[state.replay.benchmark].shortLabel} at recorded round ${values.step}`;
  const description = svgElement("desc", { id: "network-view-description" });
  const loadDescription = state.replay.edge_order
    .map((edge, index) => `${edge} has load ${values.edgeLoads[index]}`)
    .join("; ");
  description.textContent = `${loadDescription}. Route positions are schematic.`;
  svg.append(title, description);

  const defs = svgElement("defs");
  const marker = svgElement("marker", {
    id: "network-arrowhead",
    markerWidth: 7,
    markerHeight: 7,
    refX: 6,
    refY: 3.5,
    orient: "auto",
    markerUnits: "strokeWidth",
  });
  marker.append(svgElement("path", { class: "network-arrow", d: "M 0 0 L 7 3.5 L 0 7 z" }));
  defs.append(marker);
  svg.append(defs);

  const nodes = projectedNodes(network, width, height);
  const loads = new Map(state.replay.edge_order.map((edge, index) => [edge, values.edgeLoads[index]]));
  const edgeMap = new Map(network.edges.map((edge) => [edge.id, edge]));
  if (!state.selectedEdge || !edgeMap.has(state.selectedEdge)) {
    state.selectedEdge = state.replay.edge_order.reduce((selected, edge) => (
      (loads.get(edge) || 0) > (loads.get(selected) || -1) ? edge : selected
    ), state.replay.edge_order[0]);
  }

  const renderedPaths = [];
  const geometries = new Map();
  for (const edgeId of state.replay.edge_order) {
    const edge = edgeMap.get(edgeId);
    if (!edge) continue;
    const geometry = edgeGeometry(edge, nodes);
    geometries.set(edgeId, geometry);
    const load = loads.get(edgeId) || 0;
    const normalized = network.population > 0 ? load / network.population : 0;
    const base = svgElement("path", {
      class: "network-edge-base",
      d: geometry.d,
      "marker-end": "url(#network-arrowhead)",
    });
    const ribbon = svgElement("path", {
      class: `network-edge-ribbon${load === 0 ? " empty" : ""}${state.replay.tolled && edge.toll_label ? " tolled" : ""}`,
      d: geometry.d,
      "stroke-width": 2 + 11 * normalized,
    });
    const hit = svgElement("path", {
      class: "network-edge-hit",
      d: geometry.d,
      tabindex: 0,
      role: "button",
      "aria-pressed": String(edgeId === state.selectedEdge),
      "aria-label": edgeAriaLabel(edge, load, network.population),
      "data-edge-id": edgeId,
    });
    const focus = svgElement("path", { class: "network-edge-focus", d: geometry.d });
    const choose = () => selectEdge(edgeId, network, values, svg, nodes, geometries, renderedPaths);
    hit.addEventListener("mouseenter", choose);
    hit.addEventListener("focus", choose);
    hit.addEventListener("click", choose);
    hit.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      choose();
    });
    svg.append(base, ribbon, hit, focus);
    renderedPaths.push(base);
  }

  for (const node of nodes.values()) {
    const circle = svgElement("circle", {
      class: "network-node",
      cx: node.x,
      cy: node.y,
      r: state.replay.benchmark === "grid" ? 11 : 14,
      "data-qa-node": node.id,
    });
    const compact = state.replay.benchmark === "grid";
    const nodeLabel = compact ? node.label.replace(/^r(\d+)c(\d+)$/, "$1,$2") : node.label;
    const label = svgText(nodeLabel, {
      class: `network-node-label${compact ? " compact" : ""}`,
      x: node.x,
      y: node.y + 4.5,
      "aria-hidden": "true",
    });
    svg.append(circle, label);
  }

  updateEdgeSelection(network, values, svg, nodes, geometries, renderedPaths);
  renderEdgeTable(network, values);
}

function edgeAriaLabel(edge, load, population) {
  const toll = state.replay.tolled
    ? (edge.toll_label ? "marginal toll active" : "no toll on this edge")
    : "toll policy off";
  return `${edge.id}, ${edge.source} to ${edge.target}, load ${load} of ${population}, latency rule ${edge.latency_label}, ${toll}`;
}

function selectEdge(edgeId, network, values, svg, nodes, geometries, paths) {
  state.selectedEdge = edgeId;
  updateEdgeSelection(network, values, svg, nodes, geometries, paths);
}

function updateEdgeSelection(network, values, svg, nodes, geometries, paths) {
  const edgeId = state.selectedEdge;
  for (const hit of svg.querySelectorAll(".network-edge-hit")) {
    hit.setAttribute("aria-pressed", String(hit.dataset.edgeId === edgeId));
  }
  svg.querySelector(".selected-edge-leader")?.remove();
  svg.querySelector("[data-qa-label]")?.remove();

  const edgeIndex = state.replay.edge_order.indexOf(edgeId);
  const edge = network.edges.find((candidate) => candidate.id === edgeId);
  if (!edge || edgeIndex < 0) return;
  const load = values.edgeLoads[edgeIndex];
  byId("edge-inspector-title").textContent = edge.id;
  byId("edge-load-detail").textContent = `${load} of ${network.population} agents`;
  byId("edge-latency-detail").textContent = edge.latency_label;
  byId("edge-toll-detail").textContent = state.replay.tolled
    ? (edge.toll_label ? "Marginal toll active" : "No toll on this edge")
    : "Policy off";
  byId("edge-help").textContent = `${edge.source} to ${edge.target}. Click, tap, or focus another edge, or open the complete table below.`;
  placeSelectedEdgeLabel(svg, `${edge.id}: load ${load}`, geometries.get(edgeId), nodes, paths);
}

function placeSelectedEdgeLabel(svg, label, geometry, nodes, paths) {
  if (!geometry) return;
  const viewBox = svg.viewBox.baseVal;
  const group = svgElement("g", { "data-qa-label": "selected-edge" });
  const background = svgElement("rect", { class: "selected-edge-label-bg", rx: 0, ry: 0 });
  const text = svgText(label, { class: "selected-edge-text", "dominant-baseline": "middle" });
  group.append(background, text);
  svg.append(group);

  const offset = 31;
  const { midpoint, perpendicular } = geometry;
  text.setAttribute("x", 0);
  text.setAttribute("y", 0);
  const initialTextBox = text.getBBox();
  const railInset = initialTextBox.width / 2 + 10;
  const candidates = [
    { x: midpoint.x + perpendicular.x * offset, y: midpoint.y + perpendicular.y * offset },
    { x: midpoint.x - perpendicular.x * offset, y: midpoint.y - perpendicular.y * offset },
    { x: midpoint.x, y: midpoint.y - 42 },
    { x: midpoint.x, y: midpoint.y + 42 },
    { x: railInset, y: 20 },
    { x: viewBox.width - railInset, y: 20 },
    { x: viewBox.width / 2, y: 20 },
  ];
  const nodeBoxes = [...nodes.values()].map((node) => ({
    x: node.x - 18,
    y: node.y - 18,
    width: 36,
    height: 36,
  }));

  let chosen = candidates[candidates.length - 1];
  for (const candidate of candidates) {
    text.setAttribute("x", candidate.x);
    text.setAttribute("y", candidate.y);
    const textBox = text.getBBox();
    const rect = {
      x: textBox.x - 7,
      y: textBox.y - 4,
      width: textBox.width + 14,
      height: textBox.height + 8,
    };
    if (!rectInside(rect, viewBox, 6)) continue;
    if (nodeBoxes.some((box) => rectanglesIntersect(rect, box))) continue;
    if (paths.some((path) => pathTouchesRect(path, rect))) continue;
    chosen = candidate;
    break;
  }

  text.setAttribute("x", chosen.x);
  text.setAttribute("y", chosen.y);
  const textBox = text.getBBox();
  const labelRect = {
    x: Math.max(6, Math.min(textBox.x - 7, viewBox.width - textBox.width - 20)),
    y: Math.max(6, Math.min(textBox.y - 4, viewBox.height - textBox.height - 14)),
    width: textBox.width + 14,
    height: textBox.height + 8,
  };
  const centerX = labelRect.x + labelRect.width / 2;
  const centerY = labelRect.y + labelRect.height / 2;
  text.setAttribute("x", centerX);
  text.setAttribute("y", centerY);
  background.setAttribute("x", labelRect.x);
  background.setAttribute("y", labelRect.y);
  background.setAttribute("width", labelRect.width);
  background.setAttribute("height", labelRect.height);

  const leader = svgElement("line", {
    class: "selected-edge-leader",
    x1: centerX,
    y1: centerY,
    x2: midpoint.x,
    y2: midpoint.y,
  });
  svg.insertBefore(leader, group);
}

function rectInside(rect, viewBox, padding = 0) {
  return rect.x >= padding
    && rect.y >= padding
    && rect.x + rect.width <= viewBox.width - padding
    && rect.y + rect.height <= viewBox.height - padding;
}

function rectanglesIntersect(a, b, padding = 0) {
  return a.x < b.x + b.width + padding
    && a.x + a.width + padding > b.x
    && a.y < b.y + b.height + padding
    && a.y + a.height + padding > b.y;
}

function pathTouchesRect(path, rect) {
  const length = path.getTotalLength();
  const expanded = { x: rect.x - 4, y: rect.y - 4, width: rect.width + 8, height: rect.height + 8 };
  for (let index = 0; index <= 28; index += 1) {
    const point = path.getPointAtLength((index / 28) * length);
    if (point.x >= expanded.x && point.x <= expanded.x + expanded.width
        && point.y >= expanded.y && point.y <= expanded.y + expanded.height) return true;
  }
  return false;
}

function renderEdgeTable(network, values) {
  const edges = new Map(network.edges.map((edge) => [edge.id, edge]));
  const body = byId("edge-table-body");
  body.replaceChildren(...state.replay.edge_order.map((edgeId, index) => {
    const edge = edges.get(edgeId);
    const row = document.createElement("tr");
    const heading = document.createElement("th");
    heading.scope = "row";
    heading.textContent = edgeId;
    const load = document.createElement("td");
    load.textContent = String(values.edgeLoads[index]);
    const latency = document.createElement("td");
    latency.textContent = edge?.latency_label || "Unknown";
    const toll = document.createElement("td");
    toll.textContent = state.replay.tolled
      ? (edge?.toll_label ? "Marginal" : "None on edge")
      : "Policy off";
    row.append(heading, load, latency, toll);
    return row;
  }));
}

function renderActiveView() {
  if (!state.replay) return;
  if (state.activeTab === "network-tab") renderNetwork(replayNetwork(), currentValues());
  if (state.activeTab === "cost-tab") renderCostChart();
  if (state.activeTab === "learning-tab") renderLearningChart();
}

function chartFrame(svg, titleText, descriptionText, values, yLabel, options = {}) {
  const measured = Math.floor(svg.getBoundingClientRect().width || svg.parentElement?.clientWidth || 700);
  const width = Math.max(320, measured);
  svg.setAttribute("viewBox", `0 0 ${width} ${CHART_HEIGHT}`);
  svg.setAttribute("overflow", "hidden");
  svg.replaceChildren();
  const title = svgElement("title", { id: `${svg.id}-title` });
  title.textContent = titleText;
  const desc = svgElement("desc", { id: `${svg.id}-description` });
  desc.textContent = descriptionText;
  svg.append(title, desc);

  let minY = options.minY ?? Math.min(...values);
  let maxY = options.maxY ?? Math.max(...values);
  if (!Number.isFinite(minY) || !Number.isFinite(maxY)) {
    minY = 0;
    maxY = 1;
  }
  if (Math.abs(maxY - minY) < 1e-12) {
    const spread = Math.max(0.5, Math.abs(maxY) * 0.1);
    minY -= spread;
    maxY += spread;
  } else if (!options.lockDomain) {
    const pad = (maxY - minY) * 0.09;
    minY = Math.max(options.allowNegative ? -Infinity : 0, minY - pad);
    maxY += pad;
  }

  const yTicks = Array.from({ length: 5 }, (_, index) => minY + (index / 4) * (maxY - minY));
  const widest = Math.max(...yTicks.map((tick) => measureSvgText(svg, formatNumber(tick, 2))));
  const margin = { top: 17, right: 18, bottom: 43, left: Math.max(50, Math.ceil(widest) + 26) };
  const plot = {
    left: margin.left,
    right: width - margin.right,
    top: margin.top,
    bottom: CHART_HEIGHT - margin.bottom,
  };
  const x = (value, minX, maxX) => plot.left + ((value - minX) / Math.max(1, maxX - minX)) * (plot.right - plot.left);
  const y = (value) => plot.bottom - ((value - minY) / (maxY - minY)) * (plot.bottom - plot.top);

  for (const tick of yTicks) {
    const yPosition = y(tick);
    svg.append(svgElement("line", { class: "chart-grid", x1: plot.left, y1: yPosition, x2: plot.right, y2: yPosition }));
    svg.append(svgText(formatNumber(tick, 2), { class: "chart-tick y", x: plot.left - 9, y: yPosition + 3.5 }));
  }
  svg.append(svgElement("line", { class: "chart-axis", x1: plot.left, y1: plot.top, x2: plot.left, y2: plot.bottom }));
  svg.append(svgElement("line", { class: "chart-axis", x1: plot.left, y1: plot.bottom, x2: plot.right, y2: plot.bottom }));
  svg.append(svgText("Recorded round", { class: "chart-axis-label", x: (plot.left + plot.right) / 2, y: CHART_HEIGHT - 6 }));
  svg.append(svgText(yLabel, {
    class: "chart-axis-label y-title",
    x: plot.left,
    y: 10,
  }));
  return { svg, width, plot, x, y, minY, maxY };
}

function measureSvgText(svg, value) {
  const text = svgText(value, { class: "chart-tick", x: -1000, y: -1000, opacity: 0 });
  svg.append(text);
  const width = text.getBBox().width;
  text.remove();
  return width;
}

function addXTicks(frame, steps) {
  const minX = steps[0];
  const maxX = steps[steps.length - 1];
  const indices = [...new Set([0, Math.floor((steps.length - 1) / 2), steps.length - 1])];
  for (const index of indices) {
    const xPosition = frame.x(steps[index], minX, maxX);
    frame.svg.append(svgText(String(steps[index]), {
      class: "chart-tick",
      x: xPosition,
      y: frame.plot.bottom + 17,
    }));
  }
}

function polylinePoints(steps, values, frame) {
  const minX = steps[0];
  const maxX = steps[steps.length - 1];
  return steps.map((step, index) => `${frame.x(step, minX, maxX)},${frame.y(values[index])}`).join(" ");
}

function renderCostChart() {
  const svg = byId("trajectory-chart");
  const trajectory = state.replay.trajectory;
  const reference = replayReference();
  const allValues = [
    ...trajectory.social_latency,
    reference.optimal_social_latency,
    reference.worst_equilibrium_social_latency,
  ];
  const frame = chartFrame(
    svg,
    "True social latency through time",
    `Representative seed trajectory with exact optimum ${formatNumber(reference.optimal_social_latency)} and exact worst pure-equilibrium reference ${formatNumber(reference.worst_equilibrium_social_latency)}.`,
    allValues,
    "True social latency",
  );
  addXTicks(frame, trajectory.steps);
  const xStart = frame.plot.left;
  const xEnd = frame.plot.right;
  frame.svg.append(svgElement("line", {
    class: "chart-reference",
    x1: xStart,
    y1: frame.y(reference.optimal_social_latency),
    x2: xEnd,
    y2: frame.y(reference.optimal_social_latency),
  }));
  frame.svg.append(svgElement("line", {
    class: "chart-equilibrium",
    x1: xStart,
    y1: frame.y(reference.worst_equilibrium_social_latency),
    x2: xEnd,
    y2: frame.y(reference.worst_equilibrium_social_latency),
  }));
  frame.svg.append(svgElement("polyline", {
    class: "chart-line",
    points: polylinePoints(trajectory.steps, trajectory.social_latency, frame),
  }));
  const values = currentValues();
  const xCurrent = frame.x(values.step, trajectory.steps[0], trajectory.steps[trajectory.steps.length - 1]);
  frame.svg.append(svgElement("line", {
    class: "chart-current-guide",
    x1: xCurrent,
    y1: frame.plot.top,
    x2: xCurrent,
    y2: frame.plot.bottom,
  }));
  frame.svg.append(svgElement("circle", {
    class: "chart-current-point",
    cx: xCurrent,
    cy: frame.y(values.socialLatency),
    r: 4.2,
  }));
  const legend = byId("cost-chart-legend");
  legend.replaceChildren(
    legendItem("red", "Representative checked seed"),
    legendItem("black dashed", `Exact optimum: ${formatNumber(reference.optimal_social_latency)}`),
    legendItem("gray dotted", `Exact worst PNE: ${formatNumber(reference.worst_equilibrium_social_latency)}`),
  );
}

function legendItem(classes, label) {
  const item = document.createElement("span");
  const sample = document.createElement("i");
  sample.className = `legend-stroke ${classes}`;
  item.append(sample, document.createTextNode(label));
  return item;
}

function profileShareSeries() {
  const network = replayNetwork();
  const names = routeNames(network);
  return names.map((name, action) => ({
    name,
    values: state.replay.trajectory.profiles.map((profile) => (
      profile.filter((selected) => selected === action).length / network.population
    )),
  }));
}

function renderLearningChart() {
  if (state.learningMode === "shares") renderRouteShareChart();
  else renderDeviationChart();
}

function renderRouteShareChart() {
  const svg = byId("learning-chart");
  const trajectory = state.replay.trajectory;
  const series = profileShareSeries();
  const frame = chartFrame(
    svg,
    "Route shares through time",
    "Recorded pure-profile route shares for every available route. The values at each checkpoint sum to one.",
    series.flatMap((route) => route.values),
    "Share of agents",
    { minY: 0, maxY: 1, lockDomain: true },
  );
  addXTicks(frame, trajectory.steps);
  series.forEach((route, index) => {
    frame.svg.append(svgElement("polyline", {
      class: `route-line route-${index}`,
      points: polylinePoints(trajectory.steps, route.values, frame),
    }));
  });
  const current = currentValues();
  const xCurrent = frame.x(current.step, trajectory.steps[0], trajectory.steps[trajectory.steps.length - 1]);
  frame.svg.append(svgElement("line", {
    class: "chart-current-guide",
    x1: xCurrent,
    y1: frame.plot.top,
    x2: xCurrent,
    y2: frame.plot.bottom,
  }));
  byId("learning-chart-legend").replaceChildren(...series.map((route, index) => legendItem(`route-${index}`, route.name)));
  byId("learning-chart-caption").textContent = "Shares describe the recorded pure profiles, not mixed-strategy probabilities. For the grid they aggregate the same path index across the two origin-destination classes.";
}

function renderDeviationChart() {
  const svg = byId("learning-chart");
  const trajectory = state.replay.trajectory;
  const useRegret = state.replay.algorithm === "hedge";
  const values = useRegret ? trajectory.average_external_regret : trajectory.exploitability;
  const title = useRegret ? "Maximum average external regret through time" : "Current-profile exploitability through time";
  const yLabel = useRegret ? "Maximum average regret" : "Exploitability";
  const description = useRegret
    ? "The maximum across agents of signed external regret divided by elapsed rounds; round zero is an initialization marker."
    : "The largest generalized-cost reduction available through one unilateral deviation from each recorded pure profile.";
  const frame = chartFrame(svg, title, description, values, yLabel, { allowNegative: useRegret });
  addXTicks(frame, trajectory.steps);
  frame.svg.append(svgElement("polyline", {
    class: "chart-line",
    points: polylinePoints(trajectory.steps, values, frame),
  }));
  const current = currentValues();
  const xCurrent = frame.x(current.step, trajectory.steps[0], trajectory.steps[trajectory.steps.length - 1]);
  frame.svg.append(svgElement("line", {
    class: "chart-current-guide",
    x1: xCurrent,
    y1: frame.plot.top,
    x2: xCurrent,
    y2: frame.plot.bottom,
  }));
  frame.svg.append(svgElement("circle", {
    class: "chart-current-point",
    cx: xCurrent,
    cy: frame.y(values[current.index]),
    r: 4.2,
  }));
  byId("learning-chart-legend").replaceChildren(
    legendItem("red", useRegret ? "Time-average deviation diagnostic" : "Current-profile deviation diagnostic"),
  );
  byId("learning-chart-caption").textContent = useRegret
    ? "For Hedge, this view emphasizes the time-average object associated with no-regret learning. It does not certify that the final pure profile has settled."
    : "Exploitability is evaluated exactly for each recorded pure profile. Zero means that profile is a pure Nash equilibrium under the active private-cost convention.";
  controls.deviationMode.textContent = useRegret ? "Average regret" : "Exploitability";
}

function pauseReplay() {
  if (state.timer !== null) window.clearInterval(state.timer);
  state.timer = null;
  if (controls.play) {
    controls.play.textContent = "Play";
    controls.play.setAttribute("aria-label", "Play replay");
    controls.play.setAttribute("aria-pressed", "false");
  }
}

function togglePlayback() {
  if (!state.replay) return;
  if (state.timer !== null) {
    pauseReplay();
    return;
  }
  const last = state.replay.trajectory.steps.length - 1;
  if (state.frame >= last) state.frame = 0;
  controls.play.textContent = "Pause";
  controls.play.setAttribute("aria-label", "Pause replay");
  controls.play.setAttribute("aria-pressed", "true");
  state.timer = window.setInterval(() => {
    if (state.frame >= last) {
      pauseReplay();
      return;
    }
    state.frame += 1;
    renderReplay(false);
  }, state.reducedMotion ? 1100 : 650);
}

function resetReplay() {
  pauseReplay();
  state.frame = 0;
  renderReplay(false);
}

function setQuestion(id, text) {
  const article = document.querySelector(`[data-result-question="${id}"]`);
  if (!article) return;
  article.querySelector("p:last-child").innerHTML = text;
}

function renderFindings(findings, exact) {
  assertArtifactMatch(findings, exact, state.explorer);
  state.findings = findings;
  state.exact = exact;
  const evidence = findings.evidence;
  const primaryBenchmarks = new Set(evidence.toll_ablation.pairs.map((pair) => pair.benchmark));
  byId("protocol-summary").textContent = `The full suite contains ${evidence.run_count} primary runs: ${primaryBenchmarks.size} finite synthetic benchmarks, ${evidence.algorithm_summary.length} learning rules, two toll states, ${evidence.seed_count} paired deterministic seeds, and a ${evidence.horizon}-round horizon. Terminal tables report seed means, while exact finite references are identified separately. True social latency excludes toll transfers.`;

  const best = evidence.best_response;
  setQuestion("best-response", `<span class="result-number">${best.pure_nash_endpoints} of ${best.run_count}</span> separate best-response selection runs ended at zero measured exploitability; the largest terminal value was ${formatNumber(best.max_terminal_exploitability)}. This is empirical coverage of the configured runs, consistent with the finite-potential argument.`);

  const selectionDescriptions = best.selection_cells.map((cell) => {
    const label = NETWORKS[cell.benchmark]?.shortLabel || titleCase(cell.benchmark);
    const toll = cell.tolled ? "tolled" : "untolled";
    const latencies = cell.terminal_latencies.map((value) => formatNumber(value)).join(" and ");
    const reference = exact.references[cell.benchmark][String(cell.tolled)];
    return `${label} ${toll}: ${latencies} across seeds (exact optimum ${formatNumber(reference.optimal_social_latency)})`;
  });
  setQuestion("selection", `<span class="result-number">${best.selection_cells.length} condition cells</span> selected more than one terminal welfare level: ${selectionDescriptions.join("; ")}. Reaching a PNE therefore did not identify a unique or always-optimal equilibrium.`);

  const hedge = evidence.hedge;
  const hedgeSummary = evidence.algorithm_summary.find((item) => item.algorithm === "hedge");
  setQuestion("hedge", `From common checkpoint round ${hedge.baseline_round} to round ${evidence.horizon}, mean maximum average external regret fell in <span class="result-number">${hedge.cells_with_lower_final_regret} of ${hedge.cell_count}</span> Hedge condition cells, with a ${formatPercent(hedge.median_regret_reduction_percent)} median reduction. Its final mean gap was ${formatNumber(hedge.mean_final_cce_gap)}, but only ${hedgeSummary.pure_nash_endpoints} of ${hedgeSummary.run_count} final pure profiles were PNE.`);

  const q = evidence.algorithm_summary.find((item) => item.algorithm === "independent_q");
  setQuestion("q-learning", `The evidence is mixed. Q-learning ended at a PNE in <span class="result-number">${q.pure_nash_endpoints} of ${q.run_count}</span> runs and had mean terminal exploitability ${formatNumber(q.mean_terminal_exploitability)}, compared with Hedge's ${hedgeSummary.pure_nash_endpoints} of ${hedgeSummary.run_count} and ${formatNumber(hedgeSummary.mean_terminal_exploitability)}. Yet Q-learning's final mean time-average CCE gap was ${formatNumber(q.mean_final_cce_gap)}, above Hedge's ${formatNumber(hedgeSummary.mean_final_cce_gap)}. These are different diagnostics, not a universal ranking.`);

  const toll = evidence.toll_ablation;
  setQuestion("tolls", `Tolls reduced terminal mean true social latency in <span class="result-number">${toll.improved_cells} of ${toll.cell_count}</span> matched benchmark/algorithm cells; ${toll.unchanged_cells} was unchanged and ${toll.worsened_cells} worsened. The unweighted mean relative change across cells was ${formatPercent(toll.mean_relative_change_percent)}. Revenue was kept separate from latency.`);

  const pigouRows = exact.pigou_scaling;
  const maxPopulation = Math.max(...pigouRows.map((row) => row.population));
  const pigouUntolled = pigouRows.find((row) => row.population === maxPopulation && !row.tolled);
  const pigouTolled = pigouRows.find((row) => row.population === maxPopulation && row.tolled);
  const braess = exact.braess;
  const central = braess["braess-central"];
  const removed = braess["braess-removed"];
  const centralTolled = braess["braess-central-tolled"];
  setQuestion("exact", `Exact symmetry-reduced Pigou analysis at N=${maxPopulation} gives optimum ${formatNumber(pigouUntolled.optimal_social_latency)}, untolled worst PNE ${formatNumber(pigouUntolled.worst_equilibrium_social_latency)}, and PoA ${formatNumber(pigouUntolled.price_of_anarchy, 4)}; tolling changes the worst PNE to ${formatNumber(pigouTolled.worst_equilibrium_social_latency)} and PoA to ${formatNumber(pigouTolled.price_of_anarchy)}. Exact N=8 Braess analysis gives central-edge optimum ${formatNumber(central.optimal_social_latency)} and worst PNE ${formatNumber(central.worst_equilibrium_social_latency)}; removal or tolling lowers the worst PNE to ${formatNumber(removed.worst_equilibrium_social_latency)} and ${formatNumber(centralTolled.worst_equilibrium_social_latency)}.`);

  byId("braess-exact-summary").textContent = `For ${evidence.braess.population} atomic agents, exact enumeration gives true social optimum ${formatNumber(evidence.braess.central_optimum)} and worst central-edge PNE ${formatNumber(evidence.braess.central_worst_equilibrium)}, for PoA ${formatNumber(evidence.braess.central_price_of_anarchy, 4)}. Removing the shortcut or retaining it with marginal tolls gives worst PNE latency ${formatNumber(evidence.braess.removed_worst_equilibrium)} and ${formatNumber(evidence.braess.tolled_worst_equilibrium)}. These are exact finite comparisons, not learned outcomes.`;
  renderTollTable(toll.pairs);

  const status = byId("results-status");
  status.className = "results-status ready";
  status.querySelector("span").textContent = `Generated findings loaded from the full suite; configuration ${findings.config_hash}.`;
}

function renderTollTable(pairs) {
  const body = byId("toll-table").querySelector("tbody");
  body.replaceChildren(...pairs.map((pair) => {
    const row = document.createElement("tr");
    const values = [
      NETWORKS[pair.benchmark]?.shortLabel || titleCase(pair.benchmark),
      ALGORITHMS[pair.algorithm]?.label || titleCase(pair.algorithm),
      formatNumber(pair.untolled_social_latency),
      formatNumber(pair.tolled_social_latency),
      formatPercent(pair.relative_change_percent, 2),
    ];
    values.forEach((value, index) => {
      const cell = document.createElement(index === 0 ? "th" : "td");
      if (index === 0) cell.scope = "row";
      cell.textContent = value;
      row.append(cell);
    });
    return row;
  }));
}

function showReplayError(message) {
  pauseReplay();
  const status = byId("simulation-status");
  status.className = "status-message error";
  const text = document.createElement("span");
  text.textContent = `${message} The checked static Pigou snapshot remains available.`;
  const link = document.createElement("a");
  link.href = "https://github.com/mihirrao-10/learning-efficient-equilibria-in-congestion-games/blob/main/docs/RESULTS.md";
  link.textContent = "Open the generated results report";
  status.replaceChildren(text, link);
}

function showResultsError(message) {
  const status = byId("results-status");
  status.className = "results-status error";
  status.querySelector("span").textContent = `${message} The generated report remains available.`;
}

function renderMath() {
  if (typeof window.renderMathInElement !== "function") return;
  window.renderMathInElement(document.body, {
    delimiters: [
      { left: "\\[", right: "\\]", display: true },
      { left: "\\(", right: "\\)", display: false },
    ],
    ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code"],
    throwOnError: false,
    strict: "warn",
  });
}

function waitForPaint() {
  return new Promise((resolve) => {
    window.requestAnimationFrame(() => window.requestAnimationFrame(resolve));
  });
}

function elementRectIssue(element, label) {
  const rect = element.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return `${label} has zero size`;
  if (rect.left < -1 || rect.right > document.documentElement.clientWidth + 1) return `${label} is clipped horizontally`;
  return null;
}

function visibleSvgIssues(label) {
  const issues = [];
  const panel = byId(controls.tabs.find((tab) => tab.id === state.activeTab).getAttribute("aria-controls"));
  const svg = panel.querySelector("svg.replay-chart, #network-view");
  if (!svg) return [`${label}: visible SVG is missing`];
  const sizeIssue = elementRectIssue(svg, `${label}: SVG`);
  if (sizeIssue) issues.push(sizeIssue);
  const labels = [...svg.querySelectorAll(".chart-tick, .chart-axis-label, .network-node-label, .selected-edge-text")];
  for (const item of labels) {
    const box = item.getBBox();
    const view = svg.viewBox.baseVal;
    if (!rectInside(box, view, -1)) {
      issues.push(`${label}: ${item.getAttribute("class")} outside viewBox (${formatNumber(box.x)},${formatNumber(box.y)},${formatNumber(box.width)},${formatNumber(box.height)} in ${formatNumber(view.width)}x${formatNumber(view.height)})`);
    }
  }
  const chartTicks = [...svg.querySelectorAll(".chart-tick")];
  for (let first = 0; first < chartTicks.length; first += 1) {
    for (let second = first + 1; second < chartTicks.length; second += 1) {
      if (rectanglesIntersect(chartTicks[first].getBBox(), chartTicks[second].getBBox(), -1)) {
        issues.push(`${label}: chart tick labels intersect`);
      }
    }
  }
  const selected = svg.querySelector("[data-qa-label]");
  if (selected) {
    const box = selected.getBBox();
    if (!rectInside(box, svg.viewBox.baseVal, 0)) {
      issues.push(`${label}: selected edge label outside viewBox (${formatNumber(box.x)},${formatNumber(box.y)},${formatNumber(box.width)},${formatNumber(box.height)})`);
    }
    for (const node of svg.querySelectorAll("[data-qa-node]")) {
      const nodeBox = node.getBBox();
      if (rectanglesIntersect(box, nodeBox, 2)) {
        issues.push(`${label}: selected edge label "${selected.textContent}" at ${formatNumber(box.x)},${formatNumber(box.y)},${formatNumber(box.width)},${formatNumber(box.height)} intersects node ${node.dataset.qaNode} at ${formatNumber(nodeBox.x)},${formatNumber(nodeBox.y)},${formatNumber(nodeBox.width)},${formatNumber(nodeBox.height)}`);
      }
    }
    for (const path of svg.querySelectorAll(".network-edge-base")) {
      if (pathTouchesRect(path, box)) issues.push(`${label}: selected edge label intersects a road`);
    }
  }
  return issues;
}

function accessibilityIssues() {
  const issues = [];
  for (const input of [controls.network, controls.algorithm, controls.toll, controls.round]) {
    if (!input.labels || input.labels.length === 0) issues.push(`${input.id} has no semantic label`);
  }
  for (const button of [...controls.tabs, controls.play, controls.reset, controls.shareMode, controls.deviationMode]) {
    if (!(button.textContent.trim() || button.getAttribute("aria-label"))) issues.push(`${button.id} has no accessible name`);
  }
  if (!byId("edge-table-body")?.children.length) issues.push("accessible edge table is empty");
  const hits = byId("network-view").querySelectorAll(".network-edge-hit");
  if (!hits.length || [...hits].some((hit) => hit.getAttribute("tabindex") !== "0" || !hit.getAttribute("aria-label"))) {
    issues.push("network edges are not keyboard accessible");
  }
  const original = state.activeTab;
  activateTab("network-tab", false);
  byId("network-tab").dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
  if (state.activeTab !== "cost-tab") issues.push("arrow-key tab navigation failed");
  activateTab(original, false);
  return issues;
}

async function runMatrixQA() {
  if (!state.explorer) throw new Error("replay data has not loaded");
  pauseReplay();
  const saved = {
    network: controls.network.value,
    algorithm: controls.algorithm.value,
    toll: controls.toll.value,
    frame: state.frame,
    tab: state.activeTab,
    mode: state.learningMode,
  };
  const issues = [];
  let states = 0;
  let views = 0;

  const requestedLimit = Number(new URLSearchParams(window.location.search).get("qaLimit"));
  const replays = Number.isInteger(requestedLimit) && requestedLimit > 0
    ? state.explorer.replays.slice(0, requestedLimit)
    : state.explorer.replays;
  for (const replay of replays) {
    controls.network.value = replay.benchmark;
    controls.algorithm.value = replay.algorithm;
    controls.toll.value = String(replay.tolled);
    selectReplay();
    const last = replay.trajectory.steps.length - 1;
    const frames = [...new Set([0, Math.floor(last / 2), last])];
    for (const frame of frames) {
      state.frame = frame;
      renderReplay(false);
      states += 1;
      const label = `${replay.benchmark}/${replay.algorithm}/${replay.tolled}/frame-${frame}`;
      const modes = [
        ["network-tab", null],
        ["cost-tab", null],
        ["learning-tab", "shares"],
        ["learning-tab", "deviation"],
      ];
      for (const [tab, mode] of modes) {
        if (mode) setLearningMode(mode);
        activateTab(tab, false);
        views += 1;
        issues.push(...visibleSvgIssues(`${label}/${tab}${mode ? `-${mode}` : ""}`));
      }
      if (document.documentElement.scrollWidth > document.documentElement.clientWidth + 1) {
        issues.push(`${label}: horizontal page overflow`);
      }
      for (const control of [controls.network, controls.algorithm, controls.toll, controls.play, controls.reset, controls.round]) {
        const issue = elementRectIssue(control, `${label}: control ${control.id}`);
        if (issue) issues.push(issue);
      }
      const sliderRect = controls.round.getBoundingClientRect();
      const outputRect = controls.roundValue.getBoundingClientRect();
      if (rectanglesIntersect(sliderRect, outputRect, 0)) issues.push(`${label}: timeline slider intersects its value label`);
    }
  }

  issues.push(...accessibilityIssues());

  controls.network.value = saved.network;
  controls.algorithm.value = saved.algorithm;
  controls.toll.value = saved.toll;
  selectReplay();
  state.frame = Math.min(saved.frame, state.replay.trajectory.steps.length - 1);
  setLearningMode(saved.mode);
  activateTab(saved.tab, false);
  renderReplay(false);
  await waitForPaint();
  return {
    conditions: state.explorer.replays.length,
    states,
    views,
    viewport: {
      width: document.documentElement.clientWidth,
      height: window.innerHeight,
    },
    browserErrors: [...browserErrors],
    issues: [...new Set(issues)],
  };
}

window.__congestionQA = { runMatrix: runMatrixQA, errors: browserErrors };

async function publishAutomaticQA() {
  if (new URLSearchParams(window.location.search).get("qa") !== "matrix") return;
  const output = document.createElement("pre");
  output.id = "qa-output";
  output.hidden = true;
  document.body.append(output);
  try {
    const report = await runMatrixQA();
    output.textContent = JSON.stringify(report);
    document.documentElement.dataset.qaComplete = "true";
    document.documentElement.dataset.qaIssueCount = String(report.issues.length + report.browserErrors.length);
  } catch (error) {
    output.textContent = JSON.stringify({ issues: [error.message], browserErrors: [...browserErrors] });
    document.documentElement.dataset.qaComplete = "error";
  }
}

async function initialize() {
  bindControls();
  renderMath();
  const simulateFailure = new URLSearchParams(window.location.search).get("qa") === "data-failure";
  const explorerUrl = simulateFailure
    ? new URL("./missing/explorer.json", document.baseURI)
    : new URL("./data/explorer.json", document.baseURI);
  const findingsUrl = simulateFailure
    ? new URL("./missing/findings.json", document.baseURI)
    : new URL("./data/findings.json", document.baseURI);
  const exactUrl = simulateFailure
    ? new URL("./missing/exact.json", document.baseURI)
    : new URL("./data/exact.json", document.baseURI);
  const [explorerResult, findingsResult, exactResult] = await Promise.allSettled([
    fetchJson(explorerUrl).then(validateExplorer),
    fetchJson(findingsUrl).then(validateFindings),
    fetchJson(exactUrl).then(validateExact),
  ]);

  if (explorerResult.status === "fulfilled") {
    try {
      initializeExplorer(explorerResult.value);
    } catch (error) {
      showReplayError(`Replay validation failed: ${error.message}.`);
    }
  } else {
    showReplayError(`Generated replay data could not load: ${explorerResult.reason.message}.`);
  }

  if (findingsResult.status === "fulfilled" && exactResult.status === "fulfilled") {
    try {
      renderFindings(findingsResult.value, exactResult.value);
    } catch (error) {
      showResultsError(`Generated result validation failed: ${error.message}.`);
    }
  } else {
    const failures = [findingsResult, exactResult]
      .filter((result) => result.status === "rejected")
      .map((result) => result.reason.message)
      .join("; ");
    showResultsError(`Generated findings could not load: ${failures}.`);
  }
  await publishAutomaticQA();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initialize, { once: true });
} else {
  initialize();
}

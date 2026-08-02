"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const EXPECTED_SCHEMA_VERSION = 2;

const NETWORKS = {
  pigou: {
    label: "Pigou: two competing roads",
    shortLabel: "Pigou",
    explanation: "Pigou has two routes. One always costs 1. The other becomes slower as more agents use it.",
    emphasizedRoute: 1,
    routeLabels: ["Constant road", "Congestion road"],
  },
  braess: {
    label: "Braess: the harmful shortcut",
    shortLabel: "Braess",
    explanation: "Braess includes a zero-cost central shortcut. Self-interested use of that edge can raise the delay experienced by every agent.",
    emphasizedRoute: 2,
    routeLabels: ["Upper route", "Lower route", "Shortcut route"],
  },
  parallel_links: {
    label: "Parallel links: load balancing",
    shortLabel: "Parallel links",
    explanation: "Parallel links gives each agent three roads with different load-dependent costs. More than one stable load split can exist.",
    emphasizedRoute: 0,
    routeLabels: ["Link A", "Link B", "Link C"],
  },
  grid: {
    label: "Grid: several route classes",
    shortLabel: "Grid",
    explanation: "The grid has two origin-destination classes and four candidate paths per agent. Shared edges connect one route choice to many local loads.",
    emphasizedRoute: 0,
    routeLabels: ["Route class 1", "Route class 2", "Route class 3", "Route class 4"],
  },
};

const ALGORITHMS = {
  best_response: {
    label: "Best response",
    explanation: "Best response updates one agent at a time. The selected agent moves only when another route lowers its exact current cost.",
  },
  fictitious_play: {
    label: "Fictitious play",
    explanation: "Fictitious play responds to empirical opponent route frequencies using exact expected costs under the model's product beliefs.",
  },
  hedge: {
    label: "Hedge",
    explanation: "Hedge maintains a probability for every route and downweights routes that would have produced larger counterfactual costs.",
  },
  independent_q: {
    label: "Q-learning",
    explanation: "Independent Q-learning updates only the route that an agent selected, using the cost actually experienced in a changing multi-agent environment.",
  },
};

const INCENTIVES = {
  false: "With no tolls, an agent considers route latency but not the delay imposed on others.",
  true: "Marginal-externality tolls add the congestion cost imposed on other agents to the moving agent's perceived cost.",
};

const state = {
  explorer: null,
  replay: null,
  frame: 0,
  timer: null,
  agentPositions: new Map(),
  reducedMotion: window.matchMedia("(prefers-reduced-motion: reduce)").matches,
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
  if (!Number.isFinite(number)) return "Not available";
  return new Intl.NumberFormat("en-US", {
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  }).format(Math.abs(number) < 1e-10 ? 0 : number);
}

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} returned ${response.status}`);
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
    ];
    if (series.some((values) => !Array.isArray(values) || values.length !== trajectory.steps.length)) {
      throw new Error("incomplete replay trajectory");
    }
    expectedKeys.delete(`${replay.benchmark}:${replay.algorithm}:${replay.tolled}`);
  }
  if (expectedKeys.size) throw new Error("missing public replay conditions");
  return payload;
}

function validateFindings(payload) {
  if (!payload || payload.schema_version !== 1 || !Array.isArray(payload.cards)) {
    throw new Error("unsupported findings schema");
  }
  const required = ["best-response", "hedge-regret", "toll-ablation", "exact-interventions"];
  if (required.some((id) => !payload.cards.some((card) => card.id === id))) {
    throw new Error("missing required findings");
  }
  return payload;
}

function bindControls() {
  controls.network = byId("network-control");
  controls.algorithm = byId("algorithm-control");
  controls.toll = byId("toll-control");
  controls.play = byId("play-control");
  controls.reset = byId("reset-control");
  controls.round = byId("round-control");
  controls.roundValue = byId("round-value");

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

  const media = window.matchMedia("(prefers-reduced-motion: reduce)");
  const updateMotionPreference = (event) => {
    state.reducedMotion = event.matches;
    state.agentPositions.clear();
    if (state.replay) renderReplay(false);
  };
  if (typeof media.addEventListener === "function") media.addEventListener("change", updateMotionPreference);
  const mobile = window.matchMedia("(max-width: 520px)");
  const updateMobileView = () => {
    state.agentPositions.clear();
    if (state.replay) renderReplay(false);
  };
  if (typeof mobile.addEventListener === "function") mobile.addEventListener("change", updateMobileView);
}

function fillSelect(select, values, labels) {
  select.replaceChildren(...values.map((value) => {
    const option = document.createElement("option");
    option.value = String(value);
    option.textContent = labels[value] || String(value);
    return option;
  }));
}

function initializeExplorer(payload) {
  const explorer = validateExplorer(payload);
  state.explorer = explorer;
  const preferredNetworks = ["pigou", "braess", "parallel_links", "grid"]
    .filter((value) => explorer.replays.some((replay) => replay.benchmark === value));
  fillSelect(
    controls.network,
    preferredNetworks,
    Object.fromEntries(Object.entries(NETWORKS).map(([key, value]) => [key, value.label])),
  );
  fillSelect(
    controls.algorithm,
    Object.keys(ALGORITHMS).filter((value) => explorer.algorithms.includes(value)),
    Object.fromEntries(Object.entries(ALGORITHMS).map(([key, value]) => [key, value.label])),
  );
  fillSelect(controls.toll, [false, true], {
    false: "No tolls",
    true: "Marginal-externality tolls",
  });

  controls.network.value = "pigou";
  controls.algorithm.value = "best_response";
  controls.toll.value = "false";
  for (const control of Object.values(controls)) {
    if (control instanceof HTMLInputElement || control instanceof HTMLSelectElement || control instanceof HTMLButtonElement) {
      control.disabled = false;
    }
  }
  selectReplay();
  byId("simulation-status").textContent = "Replay ready. Use Play or the round slider to inspect checked snapshots.";
}

function updateSettingExplanation() {
  const network = NETWORKS[controls.network.value];
  const algorithm = ALGORITHMS[controls.algorithm.value];
  const incentives = INCENTIVES[controls.toll.value];
  if (!network || !algorithm || !incentives) return;
  byId("setting-summary").textContent = `${network.explanation} ${algorithm.explanation} ${incentives}`;
}

function selectReplay() {
  updateSettingExplanation();
  if (!state.explorer) return;
  pauseReplay();
  const replay = state.explorer.replays.find((candidate) => (
    candidate.benchmark === controls.network.value
    && candidate.algorithm === controls.algorithm.value
    && String(candidate.tolled) === controls.toll.value
  ));
  if (!replay) {
    byId("simulation-status").textContent = "That checked replay is not present in the generated data.";
    return;
  }
  state.replay = replay;
  state.frame = 0;
  state.agentPositions.clear();
  controls.round.min = "0";
  controls.round.max = String(replay.trajectory.steps.length - 1);
  controls.round.value = "0";
  renderReplay(false);
}

function resetReplay() {
  pauseReplay();
  state.frame = 0;
  state.agentPositions.clear();
  renderReplay(false);
}

function playbackEndFrame() {
  if (!state.replay) return 0;
  const trajectory = state.replay.trajectory;
  if (state.replay.rounds_completed >= state.explorer.horizon) return trajectory.steps.length - 1;
  const frame = trajectory.steps.findIndex((step) => step >= state.replay.rounds_completed);
  return frame < 0 ? trajectory.steps.length - 1 : frame;
}

function togglePlayback() {
  if (state.timer !== null) {
    pauseReplay();
    return;
  }
  if (!state.replay) return;
  const endFrame = playbackEndFrame();
  if (state.frame >= endFrame) {
    state.frame = 0;
    state.agentPositions.clear();
  }
  controls.play.textContent = "Pause";
  controls.play.setAttribute("aria-label", "Pause replay");
  controls.play.setAttribute("aria-pressed", "true");
  const delay = state.reducedMotion ? 900 : 560;
  state.timer = window.setInterval(() => {
    state.frame += 1;
    const finished = state.frame >= endFrame;
    if (finished) state.frame = endFrame;
    renderReplay(!state.reducedMotion);
    if (finished) pauseReplay();
  }, delay);
  renderReplay(false);
}

function pauseReplay() {
  if (state.timer !== null) window.clearInterval(state.timer);
  state.timer = null;
  if (!controls.play) return;
  controls.play.textContent = "Play";
  controls.play.setAttribute("aria-label", "Play replay");
  controls.play.setAttribute("aria-pressed", "false");
}

function networkFor(replay) {
  return state.explorer.replay_networks?.[`${replay.benchmark}:${String(replay.tolled)}`] || replay.network;
}

function referenceFor(replay) {
  return state.explorer.references?.[replay.benchmark]?.[String(replay.tolled)] || replay.reference || null;
}

function renderReplay(animateAgents) {
  if (!state.replay) return;
  const trajectory = state.replay.trajectory;
  state.frame = Math.max(0, Math.min(state.frame, trajectory.steps.length - 1));
  const currentRound = trajectory.steps[state.frame];
  controls.round.value = String(state.frame);
  controls.roundValue.value = String(currentRound);
  controls.roundValue.textContent = String(currentRound);
  controls.round.setAttribute("aria-valuetext", `Round ${currentRound} of ${state.explorer.horizon}`);
  renderNetwork(animateAgents);
  renderLatencyChart();
  renderRouteShareChart();
  renderMetricsAndSummary();
}

function flatNetworkView() {
  return state.reducedMotion || window.matchMedia("(max-width: 520px)").matches;
}

function projectedNodes(network) {
  const flat = flatNetworkView();
  return new Map(network.nodes.map((node) => [node.id, {
    x: flat
      ? 52 + Number(node.x) * 1.08
      : 58 + Number(node.x) * 1.02 + (Number(node.y) - 180) * 0.11,
    y: flat
      ? 48 + Number(node.y) * 0.86
      : 70 + Number(node.y) * 0.72,
  }]));
}

function edgePath(edge, nodes) {
  const source = nodes.get(edge.source);
  const target = nodes.get(edge.target);
  if (!source || !target) return "";
  const offset = Number(edge.offset || 0) * 0.78;
  if (!offset) return `M ${source.x} ${source.y} L ${target.x} ${target.y}`;
  const dx = target.x - source.x;
  const dy = target.y - source.y;
  const length = Math.max(1, Math.hypot(dx, dy));
  const cx = (source.x + target.x) / 2 - (dy / length) * offset;
  const cy = (source.y + target.y) / 2 + (dx / length) * offset;
  return `M ${source.x} ${source.y} Q ${cx} ${cy} ${target.x} ${target.y}`;
}

function pointOnRoute(edgeIds, paths, fraction) {
  const segments = edgeIds
    .map((edgeId) => paths.get(edgeId))
    .filter(Boolean)
    .map((path) => ({ path, length: path.getTotalLength() }));
  const total = segments.reduce((sum, segment) => sum + segment.length, 0);
  if (!segments.length || total <= 0) return null;
  let remaining = total * fraction;
  for (const segment of segments) {
    if (remaining <= segment.length) return segment.path.getPointAtLength(remaining);
    remaining -= segment.length;
  }
  const last = segments.at(-1);
  return last.path.getPointAtLength(last.length);
}

function changedAgents(recordedAgent) {
  if (Number.isInteger(recordedAgent)) return new Set([recordedAgent]);
  return new Set();
}

function routeCounts(profile, network) {
  const counts = Array.from({ length: Math.max(...network.agents.map((agent) => agent.actions.length)) }, () => 0);
  profile.forEach((action) => { counts[action] += 1; });
  return counts;
}

function routeLabel(benchmark, actionIndex) {
  return NETWORKS[benchmark]?.routeLabels[actionIndex] || `Route ${actionIndex + 1}`;
}

function renderNetwork(animateAgents) {
  const replay = state.replay;
  const trajectory = replay.trajectory;
  const network = networkFor(replay);
  const profile = trajectory.profiles[state.frame];
  const loads = trajectory.edge_loads[state.frame];
  const step = trajectory.steps[state.frame];
  const svg = byId("network-view");
  const nodes = projectedNodes(network);
  const loadByEdge = Object.fromEntries(replay.edge_order.map((edge, index) => [edge, Number(loads[index] || 0)]));
  const maximumLoad = Math.max(1, Number(network.population));
  const compactNetworkLabels = window.matchMedia("(max-width: 520px)").matches;
  const compactEdgeSummary = compactNetworkLabels && network.edges.length > 8;

  const title = svgElement("title", { id: "network-view-title" });
  title.textContent = `${NETWORKS[replay.benchmark].shortLabel} checked route profile at round ${step}`;
  const description = svgElement("desc", { id: "network-view-description" });
  const counts = routeCounts(profile, network);
  description.textContent = `${counts.map((count, index) => `${count} agents on ${routeLabel(replay.benchmark, index)}`).join(", ")}. Wider red ribbons show larger checked edge loads.`;
  const defs = svgElement("defs");
  const marker = svgElement("marker", {
    id: "network-arrow",
    viewBox: "0 0 10 10",
    refX: 9,
    refY: 5,
    markerWidth: 5,
    markerHeight: 5,
    orient: "auto-start-reverse",
  });
  marker.append(svgElement("path", { d: "M 0 0 L 10 5 L 0 10 z", class: "network-arrow" }));
  defs.append(marker);
  svg.replaceChildren(title, description, defs);
  svg.append(svgElement("polygon", {
    points: "46,330 588,330 688,405 146,405",
    class: "network-plane",
  }));

  const paths = new Map();
  const compactEdgeLabels = [];
  const labelLimit = compactEdgeSummary ? 2 : 6;
  const labelCandidates = network.edges.length <= 8
    ? new Set(network.edges.map((edge) => edge.id))
    : new Set([...network.edges]
      .sort((left, right) => loadByEdge[right.id] - loadByEdge[left.id])
      .slice(0, labelLimit)
      .map((edge) => edge.id));

  for (const edge of network.edges) {
    const d = edgePath(edge, nodes);
    const load = loadByEdge[edge.id] || 0;
    const width = 2.5 + 13 * (load / maximumLoad);
    const shadow = svgElement("path", {
      d,
      class: "network-ribbon-shadow",
      "stroke-width": width,
      transform: "translate(0 8)",
    });
    const base = svgElement("path", {
      d,
      class: "network-edge-base",
      "marker-end": "url(#network-arrow)",
    });
    const ribbon = svgElement("path", {
      d,
      class: load > 0
        ? `network-ribbon${edge.toll_label ? " tolled" : ""}`
        : "network-ribbon empty",
      "stroke-width": width,
    });
    const ribbonTitle = svgElement("title");
    ribbonTitle.textContent = `${edge.id}: checked load ${formatNumber(load)}, latency function ${edge.latency_label}${edge.toll_label ? ", marginal toll active" : ""}`;
    ribbon.append(ribbonTitle);
    svg.append(shadow, base, ribbon);
    paths.set(edge.id, ribbon);

    if (labelCandidates.has(edge.id)) {
      const middle = ribbon.getPointAtLength(ribbon.getTotalLength() * 0.5);
      const edgeLabel = `c=${edge.latency_label} · load ${formatNumber(load)}`;
      if (compactEdgeSummary) {
        compactEdgeLabels.push(edgeLabel);
      } else {
        svg.append(svgText(edgeLabel, {
          x: middle.x,
          y: middle.y - 12,
          class: "network-edge-label",
        }));
      }
      if (edge.toll_label && !compactNetworkLabels) {
        svg.append(svgText("marginal toll active", {
          x: middle.x,
          y: middle.y + 7,
          class: "network-toll-label",
        }));
      }
    }
  }

  if (compactNetworkLabels && network.edges.some((edge) => edge.toll_label)) {
    svg.append(svgText("Dashed ribbons: marginal toll active", {
      x: 360,
      y: 22,
      class: "network-toll-label network-toll-summary",
    }));
  }

  if (compactEdgeLabels.length) {
    const firstLabelY = network.edges.some((edge) => edge.toll_label) ? 54 : 30;
    compactEdgeLabels.forEach((edgeLabel, index) => {
      svg.append(svgText(edgeLabel, {
        x: 360,
        y: firstLabelY + index * 30,
        class: "network-edge-label network-edge-summary",
      }));
    });
  }

  for (const node of network.nodes) {
    const point = nodes.get(node.id);
    svg.append(
      svgElement("ellipse", {
        cx: point.x,
        cy: point.y + 8,
        rx: node.kind === "internal" ? 15 : 19,
        ry: 7,
        class: "network-node-shadow",
      }),
      svgElement("circle", {
        cx: point.x,
        cy: point.y,
        r: node.kind === "internal" ? 15 : 19,
        class: "network-node",
      }),
      svgText(String(node.label).toUpperCase(), {
        x: point.x,
        y: point.y + 5,
        class: "network-node-label",
      }),
    );
  }

  const recordedAgent = trajectory.updated_agents[state.frame];
  const updated = changedAgents(recordedAgent);
  const nextPositions = new Map();
  network.agents.forEach((agent, agentIndex) => {
    const action = agent.actions[profile[agentIndex]];
    const stableFraction = 0.12 + 0.76 * ((agentIndex + 1) / (network.agents.length + 1));
    const point = pointOnRoute(action.edges, paths, stableFraction);
    if (!point) return;
    nextPositions.set(agentIndex, { x: point.x, y: point.y });
    const previousPoint = state.agentPositions.get(agentIndex);
    const isUpdated = updated.has(agentIndex);
    const agentRadius = flatNetworkView()
      ? (isUpdated ? 9 : 7)
      : (isUpdated ? 6.5 : 4.5);
    const circle = svgElement("circle", {
      cx: previousPoint && animateAgents ? previousPoint.x : point.x,
      cy: previousPoint && animateAgents ? previousPoint.y : point.y,
      r: agentRadius,
      class: isUpdated ? "network-agent updated" : "network-agent",
    });
    const agentTitle = svgElement("title");
    const changed = trajectory.action_changed?.[state.frame];
    const updateText = isUpdated
      ? changed === true
        ? "; selected updater and changed route at this recorded checkpoint"
        : "; selected updater and kept its route at this recorded checkpoint"
      : "";
    agentTitle.textContent = `${agent.id}: ${routeLabel(replay.benchmark, profile[agentIndex])}${updateText}`;
    circle.append(agentTitle);
    if (previousPoint && animateAgents && (previousPoint.x !== point.x || previousPoint.y !== point.y)) {
      circle.append(
        svgElement("animate", {
          attributeName: "cx",
          from: previousPoint.x,
          to: point.x,
          dur: "0.34s",
          fill: "freeze",
        }),
        svgElement("animate", {
          attributeName: "cy",
          from: previousPoint.y,
          to: point.y,
          dur: "0.34s",
          fill: "freeze",
        }),
      );
    }
    svg.append(circle);
  });
  state.agentPositions = nextPositions;
}

function chartScale(domainStart, domainEnd, rangeStart, rangeEnd) {
  const span = domainEnd - domainStart || 1;
  return (value) => rangeStart + ((value - domainStart) / span) * (rangeEnd - rangeStart);
}

function appendChartFrame(svg, { titleText, descriptionText, yMin, yMax, yFormatter }) {
  const left = 57;
  const right = 500;
  const top = 34;
  const bottom = 225;
  const title = svgElement("title", { id: svg.id === "trajectory-chart" ? "trajectory-chart-title" : "route-chart-title" });
  title.textContent = titleText;
  const description = svgElement("desc", { id: svg.id === "trajectory-chart" ? "trajectory-chart-description" : "route-chart-description" });
  description.textContent = descriptionText;
  svg.replaceChildren(title, description);
  svg.append(
    svgElement("line", { x1: left, y1: top, x2: left, y2: bottom, class: "chart-axis" }),
    svgElement("line", { x1: left, y1: bottom, x2: right, y2: bottom, class: "chart-axis" }),
  );
  const y = chartScale(yMin, yMax, bottom, top);
  for (let index = 0; index <= 2; index += 1) {
    const value = yMin + (index / 2) * (yMax - yMin);
    const position = y(value);
    svg.append(
      svgElement("line", { x1: left, y1: position, x2: right, y2: position, class: "chart-grid" }),
      svgText(yFormatter(value), { x: left - 9, y: position + 4, class: "chart-tick y-tick" }),
    );
  }
  return { left, right, top, bottom, y };
}

function appendTimeAxis(svg, trajectory, frame) {
  const left = 57;
  const right = 500;
  const bottom = 225;
  const steps = trajectory.steps;
  const x = chartScale(steps[0], steps.at(-1), left, right);
  for (const value of [steps[0], Math.round(steps.at(-1) / 2), steps.at(-1)]) {
    svg.append(svgText(String(value), { x: x(value), y: bottom + 20, class: "chart-tick" }));
  }
  svg.append(
    svgText("Round", { x: (left + right) / 2, y: 265, class: "chart-axis-label" }),
    svgElement("line", {
      x1: x(steps[frame]),
      y1: 34,
      x2: x(steps[frame]),
      y2: bottom,
      class: "chart-current-guide",
    }),
  );
  return x;
}

function renderLatencyChart() {
  const replay = state.replay;
  const trajectory = replay.trajectory;
  const reference = referenceFor(replay);
  const optimum = Number(reference?.optimal_social_latency);
  const worstEquilibrium = Number(reference?.worst_equilibrium_social_latency);
  const values = trajectory.social_latency.filter(Number.isFinite);
  if (Number.isFinite(optimum)) values.push(optimum);
  if (Number.isFinite(worstEquilibrium)) values.push(worstEquilibrium);
  const rawMin = Math.min(...values);
  const rawMax = Math.max(...values);
  const padding = Math.max((rawMax - rawMin) * 0.12, Math.abs(rawMax) * 0.025, 0.1);
  const yMin = Math.max(0, rawMin - padding);
  const yMax = rawMax + padding;
  const svg = byId("trajectory-chart");
  const frame = appendChartFrame(svg, {
    titleText: `True social latency for the checked ${NETWORKS[replay.benchmark].shortLabel} replay`,
    descriptionText: `A red line shows representative seed ${replay.seed}. Black marks the exact optimum. A vertical cursor marks round ${trajectory.steps[state.frame]}.`,
    yMin,
    yMax,
    yFormatter: (value) => formatNumber(value, 2),
  });
  const x = appendTimeAxis(svg, trajectory, state.frame);

  if (Number.isFinite(worstEquilibrium) && Math.abs(worstEquilibrium - optimum) > 1e-9) {
    const position = frame.y(worstEquilibrium);
    svg.append(
      svgElement("line", { x1: frame.left, y1: position, x2: frame.right, y2: position, class: "chart-equilibrium" }),
      svgText(`Worst equilibrium ${formatNumber(worstEquilibrium)}`, { x: frame.right - 3, y: position - 6, class: "chart-equilibrium-label" }),
    );
  }
  if (Number.isFinite(optimum)) {
    const position = frame.y(optimum);
    svg.append(
      svgElement("line", { x1: frame.left, y1: position, x2: frame.right, y2: position, class: "chart-reference" }),
      svgText(`Optimum ${formatNumber(optimum)}`, { x: frame.right - 3, y: position - 6, class: "chart-reference-label" }),
    );
  }
  svg.append(
    svgElement("polyline", {
      points: trajectory.steps.map((step, index) => `${x(step)},${frame.y(trajectory.social_latency[index])}`).join(" "),
      class: "chart-trajectory",
    }),
    svgElement("circle", {
      cx: x(trajectory.steps[state.frame]),
      cy: frame.y(trajectory.social_latency[state.frame]),
      r: 4.8,
      class: "chart-current-point",
    }),
  );
}

function routeShareSeries(replay, network) {
  const actionCount = Math.max(...network.agents.map((agent) => agent.actions.length));
  return Array.from({ length: actionCount }, (_, action) => replay.trajectory.profiles.map((profile) => (
    profile.filter((selected) => selected === action).length / network.population
  )));
}

function renderRouteShareChart() {
  const replay = state.replay;
  const trajectory = replay.trajectory;
  const network = networkFor(replay);
  const series = routeShareSeries(replay, network);
  const emphasized = NETWORKS[replay.benchmark].emphasizedRoute;
  const currentShares = series.map((values) => values[state.frame]);
  const svg = byId("route-share-chart");
  const frame = appendChartFrame(svg, {
    titleText: `Route shares for the checked ${NETWORKS[replay.benchmark].shortLabel} replay`,
    descriptionText: `${currentShares.map((share, index) => `${routeLabel(replay.benchmark, index)} ${formatNumber(share * 100, 0)} percent`).join(", ")}. A vertical cursor marks round ${trajectory.steps[state.frame]}.`,
    yMin: 0,
    yMax: 1,
    yFormatter: (value) => `${Math.round(value * 100)}%`,
  });
  const x = appendTimeAxis(svg, trajectory, state.frame);
  series.forEach((values, index) => {
    const className = index === emphasized
      ? "route-share-line emphasized"
      : `route-share-line secondary route-${index}`;
    svg.append(svgElement("polyline", {
      points: trajectory.steps.map((step, point) => `${x(step)},${frame.y(values[point])}`).join(" "),
      class: className,
    }));
  });

  let legendX = frame.left;
  series.forEach((_values, index) => {
    const label = routeLabel(replay.benchmark, index);
    const className = index === emphasized
      ? "route-share-key emphasized"
      : `route-share-key secondary route-${index}`;
    svg.append(
      svgElement("line", { x1: legendX, y1: 15, x2: legendX + 20, y2: 15, class: className }),
      svgText(label, { x: legendX + 25, y: 19, class: "route-share-label" }),
    );
    legendX += Math.min(145, 42 + label.length * 6.2);
  });
}

function renderMetricsAndSummary() {
  const replay = state.replay;
  const trajectory = replay.trajectory;
  const network = networkFor(replay);
  const reference = referenceFor(replay);
  const profile = trajectory.profiles[state.frame];
  const step = trajectory.steps[state.frame];
  const useRegret = replay.algorithm === "hedge";
  const deviation = useRegret
    ? trajectory.average_external_regret[state.frame]
    : trajectory.exploitability[state.frame];
  byId("current-latency").textContent = formatNumber(trajectory.social_latency[state.frame]);
  byId("optimum-reference").textContent = formatNumber(reference?.optimal_social_latency);
  byId("deviation-label").textContent = useRegret ? "Average external regret" : "Exploitability";
  byId("current-deviation").textContent = formatNumber(deviation);

  const definition = byId("deviation-definition");
  const term = document.createElement("strong");
  term.textContent = useRegret ? "Average external regret" : "Exploitability";
  const explanation = useRegret
    ? " is the largest average saving an agent could have obtained by committing to its best single route in hindsight. It is more informative for Hedge than the exploitability of one sampled profile."
    : " is the largest current cost reduction available to one agent through a unilateral route change.";
  definition.replaceChildren(term, document.createTextNode(explanation));

  const counts = routeCounts(profile, network);
  const routes = counts
    .map((count, index) => `${count} on ${routeLabel(replay.benchmark, index)}`)
    .join(", ");
  const metric = useRegret ? "average external regret" : "exploitability";
  byId("simulation-summary").textContent = `Round ${step}: ${routes}. True social latency is ${formatNumber(trajectory.social_latency[state.frame])}; ${metric} is ${formatNumber(deviation)}.`;

  let completion = `The replay contains ${trajectory.steps.length} checked snapshots through round ${state.explorer.horizon}.`;
  if (replay.rounds_completed < state.explorer.horizon) {
    completion = replay.rounds_completed === 0
      ? `The initial profile was already a pure equilibrium and is held through round ${state.explorer.horizon}.`
      : `Best response stopped at a pure equilibrium in round ${replay.rounds_completed}; later checkpoints hold that terminal profile.`;
  }
  byId("simulation-caption").textContent = `Representative seed ${replay.seed} from the ${state.explorer.source_suite} suite. ${completion} Every route assignment and metric comes from generated experiment data. Brief screen motion only interpolates between checked snapshots and adds no decisions.`;
}

function renderFindings(payload) {
  const findings = validateFindings(payload);
  const selectedIds = ["best-response", "hedge-regret", "toll-ablation", "exact-interventions"];
  const selected = selectedIds.map((id) => findings.cards.find((card) => card.id === id));
  const list = byId("findings-list");
  list.replaceChildren(...selected.map((finding) => {
    const article = document.createElement("article");
    article.className = "result-row";
    const value = document.createElement("p");
    value.className = "result-value";
    value.textContent = finding.value
      .replace(" PNE", "")
      .replace(" median drop", "")
      .replace(" → ", " to ");
    const copy = document.createElement("div");
    const heading = document.createElement("h3");
    heading.textContent = finding.title;
    const text = document.createElement("p");
    text.textContent = finding.text;
    copy.append(heading, text);
    article.append(value, copy);
    return article;
  }));
}

async function loadSite() {
  bindControls();
  const [explorerResult, findingsResult] = await Promise.allSettled([
    fetchJson("data/explorer.json"),
    fetchJson("data/findings.json"),
  ]);
  if (findingsResult.status === "fulfilled") {
    try {
      renderFindings(findingsResult.value);
    } catch (_error) {
      // Keep the measured-results documentation fallback in the page.
    }
  }
  if (explorerResult.status === "fulfilled") {
    try {
      initializeExplorer(explorerResult.value);
      return;
    } catch (_error) {
      // Keep the meaningful static example below.
    }
  }
  byId("simulation-status").textContent = "The checked replay could not be read. The static Pigou example, definitions, and documentation links remain available.";
}

loadSite();

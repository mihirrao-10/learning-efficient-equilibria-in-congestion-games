"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";
const NETWORK_LABELS = {
  "braess-central": "Braess",
  braess: "Braess",
  pigou: "Pigou",
  parallel_links: "Parallel links",
  grid: "Grid",
};
const ALGORITHM_LABELS = {
  best_response: "Best response",
  fictitious_play: "Fictitious play",
  hedge: "Hedge",
  independent_q: "Independent Q-learning",
};

const state = {
  explorer: null,
  findings: null,
  replay: null,
  frame: 0,
  timer: null,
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

function svgText(text, attributes = {}) {
  const element = svgElement("text", attributes);
  element.textContent = text;
  return element;
}

function formatNumber(value, digits = 3) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return new Intl.NumberFormat("en-US", {
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  }).format(Math.abs(number) < 1e-10 ? 0 : number);
}

function ratioLabel(value) {
  const number = Number(value);
  if (Math.abs(number - 4 / 3) < 1e-7) return "4/3";
  return formatNumber(number, 2);
}

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} returned ${response.status}`);
  return response.json();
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
    renderReplay();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pauseReplay();
  });
}

function fillSelect(select, values, labels) {
  select.replaceChildren(...values.map((value) => {
    const option = document.createElement("option");
    option.value = String(value);
    option.textContent = labels[value] || value;
    return option;
  }));
}

function initializeExplorer(explorer) {
  if (explorer.schema_version !== 2 || !Array.isArray(explorer.replays) || !explorer.replays.length) {
    throw new Error("unsupported replay payload");
  }
  state.explorer = explorer;
  const replayBenchmarks = [...new Set(explorer.replays.map((item) => item.benchmark))];
  const preferredOrder = ["braess", "pigou", "parallel_links", "grid"];
  replayBenchmarks.sort((left, right) => preferredOrder.indexOf(left) - preferredOrder.indexOf(right));
  fillSelect(controls.network, replayBenchmarks, NETWORK_LABELS);
  fillSelect(controls.algorithm, explorer.algorithms, ALGORITHM_LABELS);
  controls.toll.replaceChildren(
    Object.assign(document.createElement("option"), { value: "false", textContent: "Untolled" }),
    Object.assign(document.createElement("option"), {
      value: "true",
      textContent: "Marginal-externality tolls",
    }),
  );

  controls.network.value = replayBenchmarks.includes("braess")
    ? "braess"
    : replayBenchmarks[0];
  controls.algorithm.value = explorer.algorithms.includes("best_response")
    ? "best_response"
    : explorer.algorithms[0];
  controls.toll.value = "false";
  for (const control of [
    controls.network,
    controls.algorithm,
    controls.toll,
    controls.play,
    controls.reset,
    controls.round,
  ]) control.disabled = false;
  selectReplay();
  const status = byId("simulation-status");
  document.querySelectorAll(".simulation-shell [data-fallback]").forEach((element) => {
    if (element === status) element.removeAttribute("data-fallback");
    else element.remove();
  });
  status.textContent = "Replay ready. Use Play or the round slider to inspect the generated checkpoints.";
}

function selectReplay() {
  if (!state.explorer) return;
  pauseReplay();
  const selected = state.explorer.replays.find((replay) =>
    replay.benchmark === controls.network.value
      && replay.algorithm === controls.algorithm.value
      && String(replay.tolled) === controls.toll.value);
  if (!selected) {
    byId("simulation-status").textContent = "That replay is not present in the generated data.";
    return;
  }
  state.replay = selected;
  state.frame = 0;
  const steps = selected.trajectory.steps;
  controls.round.min = "0";
  controls.round.max = String(steps.length - 1);
  controls.round.step = "1";
  controls.round.value = "0";
  renderReplay();
}

function resetReplay() {
  pauseReplay();
  state.frame = 0;
  renderReplay();
}

function playbackEndFrame() {
  const trajectory = state.replay.trajectory;
  if (state.replay.rounds_completed >= state.explorer.horizon) {
    return trajectory.steps.length - 1;
  }
  const terminalFrame = trajectory.steps.findIndex(
    (step) => step >= state.replay.rounds_completed,
  );
  return terminalFrame < 0 ? trajectory.steps.length - 1 : terminalFrame;
}

function togglePlayback() {
  if (state.timer !== null) {
    pauseReplay();
    return;
  }
  if (!state.replay) return;
  const endFrame = playbackEndFrame();
  if (state.frame >= endFrame) state.frame = 0;
  controls.play.textContent = "Pause";
  controls.play.setAttribute("aria-label", "Pause replay");
  controls.play.setAttribute("aria-pressed", "true");
  const delay = state.reducedMotion ? 900 : 480;
  state.timer = window.setInterval(() => {
    state.frame += 1;
    if (state.frame >= endFrame) {
      state.frame = endFrame;
      renderReplay();
      pauseReplay();
      return;
    }
    renderReplay();
  }, delay);
  renderReplay();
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
  const key = `${replay.benchmark}:${String(replay.tolled)}`;
  return state.explorer.replay_networks?.[key] || replay.network;
}

function referenceFor(replay) {
  const byBenchmark = state.explorer.references?.[replay.benchmark];
  return byBenchmark?.[String(replay.tolled)] || replay.reference || null;
}

function renderReplay() {
  if (!state.replay) return;
  const trajectory = state.replay.trajectory;
  state.frame = Math.max(0, Math.min(state.frame, trajectory.steps.length - 1));
  controls.round.value = String(state.frame);
  const currentRound = trajectory.steps[state.frame];
  controls.roundValue.value = String(currentRound);
  controls.roundValue.textContent = String(currentRound);
  controls.round.setAttribute("aria-valuetext", `Round ${currentRound} of ${state.explorer.horizon}`);
  renderNetwork();
  renderTrajectoryChart();
  renderMetricsAndSummary();
}

function edgePath(edge, nodes) {
  const source = nodes.get(edge.source);
  const target = nodes.get(edge.target);
  if (!source || !target) return "";
  const offset = Number(edge.offset || 0);
  if (!offset) return `M ${source.x} ${source.y} L ${target.x} ${target.y}`;
  const dx = target.x - source.x;
  const dy = target.y - source.y;
  const length = Math.max(1, Math.hypot(dx, dy));
  const controlX = (source.x + target.x) / 2 - (dy / length) * offset;
  const controlY = (source.y + target.y) / 2 + (dx / length) * offset;
  return `M ${source.x} ${source.y} Q ${controlX} ${controlY} ${target.x} ${target.y}`;
}

function edgeLabelPoint(edge, nodes) {
  const source = nodes.get(edge.source);
  const target = nodes.get(edge.target);
  if (!source || !target) return { x: 0, y: 0 };
  const offset = Number(edge.offset || 0);
  const dx = target.x - source.x;
  const dy = target.y - source.y;
  const length = Math.max(1, Math.hypot(dx, dy));
  return {
    x: (source.x + target.x) / 2 - (dy / length) * offset * 0.5,
    y: (source.y + target.y) / 2 + (dx / length) * offset * 0.5,
  };
}

function pointOnRoute(edgeIds, edgePaths, fraction) {
  const segments = edgeIds
    .map((edgeId) => edgePaths.get(edgeId))
    .filter(Boolean)
    .map((path) => ({ path, length: path.getTotalLength() }));
  const total = segments.reduce((sum, segment) => sum + segment.length, 0);
  if (!segments.length || total <= 0) return null;
  let target = total * fraction;
  for (const segment of segments) {
    if (target <= segment.length) return segment.path.getPointAtLength(target);
    target -= segment.length;
  }
  return segments.at(-1).path.getPointAtLength(segments.at(-1).length);
}

function changedAgents(profile, previous, updatedAgent) {
  if (Number.isInteger(updatedAgent)) return new Set([updatedAgent]);
  if (!previous) return new Set();
  return new Set(profile.flatMap((action, index) => action !== previous[index] ? [index] : []));
}

function renderNetwork() {
  const replay = state.replay;
  const network = networkFor(replay);
  const trajectory = replay.trajectory;
  const svg = byId("network-view");
  svg.replaceChildren();
  svg.setAttribute("viewBox", "0 0 620 360");
  const step = trajectory.steps[state.frame];
  const profile = trajectory.profiles[state.frame];
  const previous = state.frame > 0 ? trajectory.profiles[state.frame - 1] : null;
  const loads = trajectory.edge_loads[state.frame];
  const nodes = new Map(network.nodes.map((node) => [node.id, node]));
  const loadByEdge = Object.fromEntries(replay.edge_order.map((edge, index) => [edge, loads[index]]));
  const maximumLoad = Math.max(1, Number(network.population) || Math.max(...loads));

  const title = svgElement("title", { id: "network-view-title" });
  title.textContent = `${NETWORK_LABELS[replay.benchmark]} network at round ${step}`;
  const description = svgElement("desc", { id: "network-view-description" });
  description.textContent = "White nodes and gray directed edges form the network. Wider red overlays encode larger edge loads. Agent points are placed schematically along their generated route choices.";
  svg.append(title, description);

  const defs = svgElement("defs");
  const marker = svgElement("marker", {
    id: "edge-arrow",
    viewBox: "0 0 10 10",
    refX: 9,
    refY: 5,
    markerWidth: 6,
    markerHeight: 6,
    orient: "auto-start-reverse",
  });
  marker.append(svgElement("path", { d: "M 0 0 L 10 5 L 0 10 z", class: "edge-arrow" }));
  defs.append(marker);
  svg.append(defs);

  const edgePaths = new Map();
  for (const edge of network.edges) {
    const d = edgePath(edge, nodes);
    const base = svgElement("path", {
      d,
      class: "network-edge-base",
      "marker-end": "url(#edge-arrow)",
    });
    const edgeLoad = Number(loadByEdge[edge.id] || 0);
    const overlay = svgElement("path", {
      d,
      class: edge.toll_label ? "network-edge-load tolled" : "network-edge-load",
      "stroke-width": 1.5 + 7.5 * (edgeLoad / maximumLoad),
      opacity: edgeLoad > 0 ? 0.28 + 0.62 * (edgeLoad / maximumLoad) : 0,
    });
    const edgeTitle = svgElement("title");
    edgeTitle.textContent = `${edge.id}: load ${formatNumber(loadByEdge[edge.id] || 0)}, latency ${edge.latency_label}${edge.toll_label ? ", marginal-externality toll active" : ""}`;
    overlay.append(edgeTitle);
    svg.append(base, overlay);
    edgePaths.set(edge.id, overlay);

    if (network.edges.length <= 8) {
      const point = edgeLabelPoint(edge, nodes);
      const label = svgText(`load ${formatNumber(loadByEdge[edge.id] || 0)} · c=${edge.latency_label}`, {
        x: point.x,
        y: point.y - 8,
        class: "network-edge-label",
      });
      svg.append(label);
      if (edge.toll_label) {
        svg.append(svgText("τ marginal", {
          x: point.x,
          y: point.y + 10,
          class: "network-toll-label",
        }));
      }
    }
  }

  for (const node of network.nodes) {
    const circle = svgElement("circle", {
      cx: node.x,
      cy: node.y,
      r: node.kind === "internal" ? 15 : 19,
      class: "network-node",
    });
    const label = svgText(node.label.toUpperCase(), {
      x: node.x,
      y: Number(node.y) + 5,
      class: "network-node-label",
    });
    svg.append(circle, label);
  }

  const updated = changedAgents(profile, previous, trajectory.updated_agents[state.frame]);
  const groups = new Map();
  network.agents.forEach((agent, agentIndex) => {
    const action = agent.actions[profile[agentIndex]];
    const key = action.edges.join("|");
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push({ agent, agentIndex, action });
  });
  for (const group of groups.values()) {
    group.forEach((choice, rank) => {
      const point = pointOnRoute(choice.action.edges, edgePaths, (rank + 1) / (group.length + 1));
      if (!point) return;
      const isUpdated = updated.has(choice.agentIndex);
      const dot = svgElement("circle", {
        cx: point.x,
        cy: point.y,
        r: isUpdated ? 7 : 4.5,
        class: isUpdated ? "network-agent updated" : "network-agent",
      });
      const dotTitle = svgElement("title");
      dotTitle.textContent = `${choice.agent.id}: ${choice.action.name}${isUpdated ? "; changed or updated at this checkpoint" : ""}`;
      dot.append(dotTitle);
      svg.append(dot);
    });
  }
}

function chartScale(domainStart, domainEnd, rangeStart, rangeEnd) {
  const span = domainEnd - domainStart || 1;
  return (value) => rangeStart + ((value - domainStart) / span) * (rangeEnd - rangeStart);
}

function renderTrajectoryChart() {
  const replay = state.replay;
  const trajectory = replay.trajectory;
  const reference = referenceFor(replay);
  const optimum = Number(reference?.optimal_social_latency);
  const svg = byId("trajectory-chart");
  svg.replaceChildren();
  svg.setAttribute("viewBox", "0 0 520 340");
  const title = svgElement("title", { id: "trajectory-chart-title" });
  title.textContent = `True social latency for the selected ${NETWORK_LABELS[replay.benchmark]} replay`;
  const description = svgElement("desc", { id: "trajectory-chart-description" });
  description.textContent = `A red line shows seed ${replay.seed} through round ${trajectory.steps.at(-1)}. A dashed black line marks the exact optimum when available.`;
  svg.append(title, description);

  const left = 55;
  const right = 500;
  const top = 22;
  const bottom = 286;
  const finiteValues = trajectory.social_latency.filter(Number.isFinite);
  if (Number.isFinite(optimum)) finiteValues.push(optimum);
  const rawMin = Math.min(...finiteValues);
  const rawMax = Math.max(...finiteValues);
  const padding = Math.max((rawMax - rawMin) * 0.12, Math.abs(rawMax) * 0.025, 0.1);
  const yMin = Math.max(0, rawMin - padding);
  const yMax = rawMax + padding;
  const x = chartScale(trajectory.steps[0], trajectory.steps.at(-1), left, right);
  const y = chartScale(yMin, yMax, bottom, top);

  for (let index = 0; index < 4; index += 1) {
    const value = yMin + (index / 3) * (yMax - yMin);
    const position = y(value);
    svg.append(
      svgElement("line", { x1: left, y1: position, x2: right, y2: position, class: "chart-grid" }),
      svgText(formatNumber(value, 2), { x: left - 9, y: position + 4, class: "chart-tick y-tick" }),
    );
  }
  svg.append(
    svgElement("line", { x1: left, y1: top, x2: left, y2: bottom, class: "chart-axis" }),
    svgElement("line", { x1: left, y1: bottom, x2: right, y2: bottom, class: "chart-axis" }),
  );
  for (const value of [trajectory.steps[0], Math.round(trajectory.steps.at(-1) / 2), trajectory.steps.at(-1)]) {
    svg.append(svgText(String(value), { x: x(value), y: bottom + 22, class: "chart-tick" }));
  }
  svg.append(svgText("Round", { x: (left + right) / 2, y: 329, class: "chart-axis-label" }));

  if (Number.isFinite(optimum)) {
    const position = y(optimum);
    svg.append(
      svgElement("line", { x1: left, y1: position, x2: right, y2: position, class: "chart-reference" }),
      svgText(`Optimum ${formatNumber(optimum)}`, { x: right - 4, y: position - 7, class: "chart-reference-label" }),
    );
  }

  const points = trajectory.steps
    .map((step, index) => `${x(step)},${y(trajectory.social_latency[index])}`)
    .join(" ");
  svg.append(svgElement("polyline", { points, class: "chart-trajectory" }));
  const currentStep = trajectory.steps[state.frame];
  const currentLatency = trajectory.social_latency[state.frame];
  svg.append(
    svgElement("line", {
      x1: x(currentStep),
      y1: top,
      x2: x(currentStep),
      y2: bottom,
      class: "chart-current-guide",
    }),
    svgElement("circle", {
      cx: x(currentStep),
      cy: y(currentLatency),
      r: 5.5,
      class: "chart-current-point",
    }),
  );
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
  const definedTerm = document.createElement("strong");
  definedTerm.textContent = useRegret ? "Average external regret" : "Exploitability";
  const definitionText = useRegret
    ? " is how much an agent could have reduced its average cost by committing to its best single route in hindsight."
    : " is the largest cost reduction currently available to one agent by switching routes alone.";
  definition.replaceChildren(definedTerm, document.createTextNode(definitionText));

  const routeCounts = new Map();
  network.agents.forEach((agent, index) => {
    const name = agent.actions[profile[index]].name;
    routeCounts.set(name, (routeCounts.get(name) || 0) + 1);
  });
  const routes = [...routeCounts.entries()].map(([name, count]) => `${count} on ${name}`).join(", ");
  const metricText = useRegret
    ? `maximum average external regret ${formatNumber(deviation)}`
    : `exploitability ${formatNumber(deviation)}`;
  byId("simulation-summary").textContent = `Round ${step}: ${routes}. True social latency is ${formatNumber(trajectory.social_latency[state.frame])}; ${metricText}.`;
  let completionNote = `The ${trajectory.steps.length} checkpoints are downsampled from actual action profiles through round ${state.explorer.horizon}.`;
  if (replay.rounds_completed < state.explorer.horizon) {
    completionNote = replay.termination_reason === "pure_nash_initial"
      ? `The initial profile was already a pure equilibrium, so it is held at later checkpoints through round ${state.explorer.horizon}.`
      : `Best response reached a pure equilibrium at round ${replay.rounds_completed}; that terminal profile is held at later checkpoints through round ${state.explorer.horizon}.`;
  }
  byId("simulation-caption").textContent = `This is a precomputed, downsampled replay of representative seed ${replay.seed} from the ${state.explorer.source_suite} suite, not a live stochastic rerun. ${completionNote} Agent points are spaced schematically along the routes they selected. The black line is an exact finite-game optimum.`;
}

function renderFindings(findings) {
  state.findings = findings;
  const selectedIds = ["best-response", "hedge-regret", "toll-ablation", "exact-interventions"];
  const selected = selectedIds.map((id) => findings.cards.find((card) => card.id === id)).filter(Boolean);
  const pigou = findings.case_study_evidence?.pigou?.values;
  const braess = findings.case_study_evidence?.braess?.values;
  const list = byId("findings-list");
  list.replaceChildren(...selected.map((finding) => {
    const article = document.createElement("article");
    article.className = "finding";
    const value = document.createElement("p");
    value.className = "finding-value";
    value.textContent = finding.value.replace(" PNE", "").replace(" median drop", "");
    const copy = document.createElement("div");
    const heading = document.createElement("h3");
    heading.textContent = finding.title;
    const text = document.createElement("p");
    text.textContent = finding.text;
    copy.append(heading, text);
    article.append(value, copy);
    return article;
  }));
  renderResultsChart(pigou, braess);
}

function renderResultsChart(pigou, braess) {
  if (!pigou || !braess) return;
  const svg = byId("results-chart");
  svg.replaceChildren();
  const title = svgElement("title", { id: "results-chart-title" });
  title.textContent = "Exact inefficiency before and after intervention";
  const description = svgElement("desc", { id: "results-chart-description" });
  description.textContent = `Pigou changes from ${ratioLabel(pigou.untolled_price_of_anarchy)} to ${ratioLabel(pigou.tolled_price_of_anarchy)}, and Braess changes from ${ratioLabel(braess.central_price_of_anarchy)} to ${ratioLabel(braess.tolled_price_of_anarchy)}. Black circles mark the original network and red squares mark the intervention.`;
  svg.append(title, description);
  const left = 150;
  const right = 660;
  const top = 50;
  const bottom = 235;
  const x = chartScale(0.98, 1.37, left, right);
  const rows = [
    { label: "Pigou", before: pigou.untolled_price_of_anarchy, after: pigou.tolled_price_of_anarchy },
    { label: "Braess", before: braess.central_price_of_anarchy, after: braess.tolled_price_of_anarchy },
  ];
  for (const [index, value] of [1, 1.1, 1.2, 4 / 3].entries()) {
    const position = x(value);
    svg.append(
      svgElement("line", { x1: position, y1: top, x2: position, y2: bottom, class: "results-grid" }),
      svgText(ratioLabel(value), { x: position, y: bottom + 25, class: "chart-tick" }),
    );
  }
  rows.forEach((row, index) => {
    const y = 95 + index * 90;
    svg.append(
      svgText(row.label, { x: left - 28, y: y + 5, class: "results-row-label" }),
      svgElement("line", { x1: x(row.after), y1: y, x2: x(row.before), y2: y, class: "results-connector" }),
      svgElement("circle", { cx: x(row.before), cy: y, r: 7, class: "results-before" }),
      svgElement("rect", { x: x(row.after) - 7, y: y - 7, width: 14, height: 14, class: "results-after" }),
      svgText(ratioLabel(row.before), { x: x(row.before), y: y - 15, class: "results-value-label" }),
      svgText(ratioLabel(row.after), { x: x(row.after), y: y - 15, class: "results-value-label after" }),
    );
  });
  svg.append(
    svgElement("circle", { cx: left, cy: 20, r: 5.5, class: "results-before" }),
    svgText("Before", { x: left + 12, y: 24, class: "results-legend" }),
    svgElement("rect", { x: left + 90, y: 14.5, width: 11, height: 11, class: "results-after" }),
    svgText("After intervention", { x: left + 108, y: 24, class: "results-legend" }),
    svgText("Exact worst-equilibrium / optimum ratio", { x: (left + right) / 2, y: 292, class: "chart-axis-label" }),
  );
  byId("results-caption").textContent = "Exact symmetry-reduced finite-game comparisons from findings.json. The after point uses marginal tolls for Pigou and Braess; removing the Braess edge gives the same ratio as the tolled Braess case.";
}

async function loadSite() {
  bindControls();
  const [explorerResult, findingsResult] = await Promise.allSettled([
    fetchJson("data/explorer.json"),
    fetchJson("data/findings.json"),
  ]);
  if (findingsResult.status === "fulfilled") renderFindings(findingsResult.value);
  if (explorerResult.status === "fulfilled") {
    try {
      initializeExplorer(explorerResult.value);
      return;
    } catch (_error) {
      // Keep the meaningful static fallback below.
    }
  }
  byId("simulation-status").textContent = "The generated replay could not be loaded. The static topology and documentation links remain available.";
}

loadSite();

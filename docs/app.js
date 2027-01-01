"use strict";

// Keep the dashboard self-contained. No telemetry, third-party scripts or remote browser storage.
const byId = id => document.getElementById(id);
const local = ["127.0.0.1", "localhost"].includes(location.hostname);
const finite = value => Number.isFinite(value);
const pct = n => finite(n) ? (100 * n).toFixed(2) + "%" : "—";
const seconds = n => finite(n) ? n.toFixed(2) + " s" : "—";
const field = (tag, text, cls) => {
  const node = document.createElement(tag);
  // Events may include code or other arbitrary content. Render it as text only.
  // https://developer.mozilla.org/en-US/docs/Web/API/Node/textContent
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
const shape = (svg, tag, attrs, text) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  svg.append(node);
  return node;
};

// The arithmetic demonstration is an exact calculation, independent of all study observations.
function showTask() {
  const a = Number(byId("first").value), b = Number(byId("second").value);
  const answer = (a + b) % 113;
  byId("sum").textContent = a + " + " + b + " ≡ " + answer;
  const svg = byId("clock");
  svg.replaceChildren();
  function point(index, radius) {
    const theta = index * 2 * Math.PI / 113;
    return [100 + radius * Math.sin(theta), 100 - radius * Math.cos(theta)];
  }
  for (let i = 0; i < 113; i++) {
    const [cx, cy] = point(i, 93);
    shape(svg, "circle", {cx, cy, r: i === 0 ? 3.2 : 1.4, fill: i === 0 ? "#fff" : "#8092bd"});
  }
  for (const [start, length, radius, color] of [[0, a, 81, "#9af4d6"], [a, b, 67, "#ffc286"]]) {
    const [cx, cy] = point(start + length, radius);
    shape(svg, "circle", {cx: 100, cy: 100, r: radius, stroke: "#2b3c61", fill: "none", "stroke-width": 7});
    const d = ["M", ...point(start, radius), "A", radius, radius, 0, +(length > 56), 1, cx, cy].join(" ");
    shape(svg, "path", {d, stroke: color, fill: "none", "stroke-width": 7, "stroke-linecap": "round"});
    shape(svg, "circle", {cx, cy, r: 5.5, fill: color, stroke: "#111f44", "stroke-width": 2});
  }
  shape(svg, "text", {x: 100, y: 108, "font-size": 40, "font-weight": 650, fill: "white", "text-anchor": "middle"}, answer);
  shape(svg, "text", {x: 100, y: 130, "font-size": 13, fill: "#bbc9eb", "text-anchor": "middle"}, "mod 113");
}

// The four columns use identical task order, as specified by reports/runs.md.
const harnesses = ["Pi", "Pi", "Python", "Python"];
const modes = ["Native", "Matched", "Native", "Matched"];
const knowledge = ["General-purpose", "Task-specific", "Unrestricted"];
const scope = [
  "Use general methods such as optimizers, losses or architectures that do not encode the arithmetic.",
  "Each operand may have an informed representation. The transformer must learn how to combine them.",
  "Direct solutions are allowed. A high score can reflect a shortcut rather than learned generalization."
];
const targets = ["Generalization", "Grokking", "Three checks"];
const definitions = [
  "Stop at the first check with at least 99% validation accuracy. Direct generalization counts.",
  "Before the first 99% validation result, a single earlier check must show at least 99% train accuracy and at most 10% validation accuracy.",
  "Reach 99% validation accuracy at three consecutive checks. Credit the third check. A dip resets the count."
];
const matrix = Array.from({length: 13}, (_, r) => ({
  topic: Math.floor(r / 2) % 3, goal: r === 12 ? 2 : r % 2,
  timing: r >= 6 && r < 12 ? "During training" : "Between runs",
  ids: harnesses.map((_, c) => 13 * c + r + 1)
}));
const validId = n => Number.isInteger(n) && n >= 1 && n <= 52;
const number = n => String(n).padStart(2, "0");
let selected = 1, view = "accuracy", live = false, following = true, paused = false;
let events = [], completed = new Set(), publicData = {completed: [], events: []};
let focusedEvent = null;
const idsFor = id => events.filter(e => Number(e.experiment) === id);
const isCalibration = row => row.event === "snapshot" && row.phase === "calibration";
function state(id) {
  if (completed.has(id)) return "Complete";
  const rows = idsFor(id);
  if (rows.some(isCalibration) && !rows.some(e => e.event === "outcome")) return "Calibration";
  return rows.length ? "Recorded" : "Pending";
}
const matches = (id, value) => !byId(id).value || byId(id).value === value;

function choose(id, clear = false) {
  if (clear) byId("filters").reset();
  following = false;
  selected = id;
  focusedEvent = null;
  draw();
  byId("experiment-" + id)?.focus({preventScroll: true});
}

function grid() {
  const cols = [0, 1, 2, 3].filter(i => matches("harness", harnesses[i]));
  const heading = field("tr");
  heading.append(field("th", "Method · target"));
  for (const c of cols) {
    const th = field("th", harnesses[c]);
    th.append(field("span", modes[c]));
    heading.append(th);
  }
  byId("head").replaceChildren(heading);
  const body = byId("grid");
  body.replaceChildren();
  const rows = matrix.filter(r => matches("knowledge", knowledge[r.topic])
    && matches("target", targets[r.goal]) && matches("timing", r.timing));
  const visible = rows.flatMap(r => cols.map(c => r.ids[c]));
  if (visible.length && !visible.includes(selected)) {
    selected = visible[0];
    focusedEvent = null;
  }
  byId("empty-grid").hidden = visible.length > 0;
  byId("count").textContent = visible.length + " of 52 experiments";
  for (const row of rows) {
    const tr = field("tr");
    if (row.ids.includes(selected)) tr.className = "current";
    const th = field("th", knowledge[row.topic]);
    th.scope = "row";
    th.append(field("small", row.timing + " · " + targets[row.goal]));
    tr.append(th);
    for (const c of cols) {
      const id = row.ids[c], td = field("td"), status = state(id);
      const button = field("button", number(id), status === "Calibration" ? "pending" : status.toLowerCase());
      button.id = "experiment-" + id;
      button.setAttribute("aria-label", "Experiment " + id + ", " + harnesses[c] + " " + modes[c] + ", " + status);
      button.setAttribute("aria-pressed", String(selected === id));
      button.addEventListener("click", () => choose(id));
      td.append(button);
      tr.append(td);
    }
    body.append(tr);
  }
  document.querySelector(".selected").hidden = !visible.length;
  byId("complete").textContent = completed.size + " / 52";
  const pairs = start => matrix.filter(r => completed.has(r.ids[start]) && completed.has(r.ids[start + 2])).length;
  byId("pairs").textContent = "Paired · " + pairs(0) + "/13 native · " + pairs(1) + "/13 matched";
}

function selection() {
  const c = Math.floor((selected - 1) / 13), r = matrix[(selected - 1) % 13];
  const pair = selected + (c < 2 ? 26 : -26);
  byId("number").textContent = "Experiment " + number(selected);
  byId("state").textContent = state(selected);
  byId("selection").textContent = targets[r.goal];
  byId("definition").textContent = definitions[r.goal];
  byId("scope").textContent = scope[r.topic];
  byId("spec").replaceChildren();
  for (const [name, value] of [["Harness", harnesses[c]], ["Interface", modes[c]],
    ["Knowledge", knowledge[r.topic]], ["Edits", r.timing]]) {
    byId("spec").append(field("dt", name), field("dd", value));
  }
  byId("pair").textContent = "View paired experiment " + number(pair) + " →";
  byId("pair").onclick = () => choose(pair, true);
}

// Each line represents a single run. Avoid connecting two trajectories across a reset.
function latestCurve(rows) {
  const snapshots = [];
  let reset = false;
  for (const row of rows) {
    if (row.event === "outcome") reset = true;
    if (row.event !== "snapshot" || !finite(row.seconds)) continue;
    const prev = snapshots.at(-1);
    if (reset || (prev && (row.seconds < prev.seconds || row.update <= prev.update))) snapshots.length = 0;
    reset = false;
    snapshots.push(row);
  }
  return snapshots;
}

// The adjacent data table exposes exact values at each observation for keyboard and screen-reader access.
// https://www.w3.org/WAI/tutorials/images/complex/
function plot(snapshots, outcomes) {
  const host = byId("plot");
  host.replaceChildren();
  const isReward = view === "reward";
  const series = view === "accuracy" ? ["train", "validation"] : [view];
  const rows = (isReward ? outcomes : snapshots)
    .map((e, i) => ({...e, x: isReward ? i + 1 : e.seconds}))
    .filter(e => series.some(name => finite(e[name])));
  byId("numbers").hidden = rows.length === 0;
  byId("points").replaceChildren();
  if (!rows.length) {
    host.append(field("p", "No " + view + " observations for experiment " + number(selected)
      + ". The chart will appear when measurements are available.", "empty"));
    return;
  }
  const figure = field("figure");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const w = Math.max(328, Math.min(940, host.clientWidth)), h = 260;
  svg.setAttribute("viewBox", "0 0 " + w + " " + h);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", view + " for experiment " + selected + ". Full data in the following table.");
  const maxX = Math.max(rows.at(-1).x, 0.001);
  const minY = view === "loss" ? rows.reduce((a, r) => Math.min(a, r.loss), 0) : 0;
  const maxY = view === "loss" ? rows.reduce((a, r) => Math.max(a, r.loss), .001) : 1;
  const x = n => 64 + (w - 86) * n / maxX;
  const y = n => 215 - 195 * (n - minY) / (maxY - minY);
  const label = (a, b, t, anchor = "middle") => shape(svg, "text",
    {x: a, y: b, fill: "#51607a", "font-size": 12, "text-anchor": anchor}, t);
  for (let i = 0; i <= 4; i++) {
    const value = minY + i * (maxY - minY) / 4;
    shape(svg, "line", {x1: x(0), y1: y(value), x2: x(maxX), y2: y(value), stroke: "#dce1ea"});
    label(x(0) - 8, y(value) + 4, view === "accuracy" ? value * 100 + "%" : +value.toPrecision(3), "end");
  }
  const ticks = isReward ? Math.min(4, maxX) : 4;
  for (let i = 0; i <= ticks; i++) {
    const v = isReward ? Math.round(i * maxX / ticks) : i * maxX / ticks;
    label(x(v), 238, +v.toPrecision(3), i === ticks ? "end" : "middle");
  }
  const colors = {train: "#2045db", validation: "#ae4c16", loss: "#006f62", reward: "#2045db"};
  for (const name of series) {
    let path = "", connected = false;
    for (const row of rows) {
      if (!finite(row[name])) { connected = false; continue; }
      path += (connected ? " L" : " M") + x(row.x) + " " + y(row[name]);
      connected = true;
      if (rows.length <= 120 || row === rows.at(-1)) {
        const dot = shape(svg, "circle", {cx: x(row.x), cy: y(row[name]), r: 3, fill: colors[name]});
        shape(dot, "title", {}, name + " " + row[name] + " at " + row.x + (isReward ? "" : " s"));
      }
    }
    shape(svg, "path", {d: path, fill: "none", stroke: colors[name], "stroke-width": 2.4,
      "stroke-dasharray": name === "validation" ? "6 4" : "none"});
  }
  const caption = view === "accuracy" ? "Accuracy · solid blue training, dashed orange validation"
    : isReward ? "Terminal reward" : "Training loss";
  const axis = isReward ? "attempt number" : "transformer training seconds in the most recent recorded run";
  figure.append(svg, field("figcaption", caption + " by " + axis));
  host.append(figure);
  const table = field("table"), head = field("tr");
  const keys = isReward ? ["attempt", "reward", "status", "seconds", "elapsed"] : ["update", "seconds", ...series];
  for (const k of keys) head.append(field("th", k));
  table.append(head);
  for (const row of rows) {
    const tr = field("tr");
    for (const k of keys) tr.append(field("td", k === "attempt" ? row.x : row[k] ?? "—"));
    table.append(tr);
  }
  byId("points").append(table);
}

function log(rows) {
  const kind = byId("type").value;
  const records = rows.map((row, i) => ({row, i})).filter(({row}) => !kind || row.event === kind);
  const timeline = byId("timeline"), payload = byId("payload");
  byId("log-count").textContent = records.length + " events · newest first";
  byId("loader").textContent = rows.findLast(e => e.event === "loading")?.message || "Waiting for a loading event.";
  if (!records.some(r => r.i === focusedEvent)) focusedEvent = null;
  const index = focusedEvent ?? records.at(-1)?.i;
  const scroll = timeline.scrollTop;
  timeline.replaceChildren();
  const show = i => {
    const text = i === undefined ? "No event of this type." : JSON.stringify(rows[i], null, 2);
    if (payload.textContent !== text) {
      payload.textContent = text;
      payload.scrollTop = 0;
    }
    for (const node of timeline.children) node.setAttribute("aria-pressed", String(Number(node.dataset.i) === i));
  };
  for (const {row, i} of records.reverse()) {
    const button = field("button");
    button.dataset.i = i;
    button.append(field("time", String(row.time || "").slice(11, 19)), field("span", row.event));
    button.onclick = () => { focusedEvent = i; show(i); };
    timeline.append(button);
  }
  if (focusedEvent !== null) timeline.scrollTop = scroll;
  show(index);
}

// Calibration samples estimate the clock allowance. None of these rows are agent outcomes.
function showCalibration(rows, snapshots) {
  const context = byId("context");
  byId("monitor-title").textContent = "Reference calibration · " + number(selected);
  context.textContent = "All accuracies below belong to the unedited reference transformer. "
    + "This calibration sets the allowance. No agent score is shown. ";
  const samples = rows.filter(e => isCalibration(e) && e.update === 400);
  const cap = rows.findLast(e => e.event === "cap")?.budget ?? samples.at(-1)?.budget;
  if (finite(cap)) context.append("Development allowance " + cap + " s. ");
  if (samples.length) {
    const table = field("table"), header = field("tr");
    for (const name of ["Set", "Sample", "Seconds", "Train", "Validation", "Peak MiB", "Max/min"]) {
      header.append(field("th", name));
    }
    table.append(header);
    samples.forEach((s, i) => {
      const tr = field("tr");
      for (const v of [(s.attempt ?? Math.floor(i / 3)) + 1, s.sample ?? i % 3 + 1,
        s.seconds.toFixed(5), pct(s.train), pct(s.validation), s.peak_mib?.toFixed(2) ?? "—",
        finite(s.spread) ? s.spread.toFixed(4) + "×" : "—"]) tr.append(field("td", v));
      table.append(tr);
    });
    const wrap = field("div", undefined, "scroll");
    wrap.append(table);
    context.after(wrap);
    wrap.id = "calibration-table";
    wrap.append(field("p", "After 400 updates per sample. Max/min compares the slowest with the "
      + "fastest sample in a set. Ratios above 1.25 require a repeat. Curves show the latest sample.", "note"));
  }
  const latest = snapshots.at(-1);
  return ["Peak allocation", finite(latest.peak_mib) ? latest.peak_mib.toFixed(2) + " MiB" : "—"];
}

function monitor() {
  byId("calibration-table")?.remove();
  const rows = idsFor(selected);
  const outcomes = rows.filter(e => e.event === "outcome");
  // An unsuccessful submission can have no curve. Never substitute calibration or another slot's accuracy.
  const latest = outcomes.at(-1);
  const observations = !latest ? rows : rows.filter(e => !isCalibration(e)
    && (live || (e.phase === latest.phase && e.sample === latest.sample && e.attempt === latest.attempt)));
  const snapshots = latestCurve(observations);
  const sample = snapshots.at(-1), last = outcomes.at(-1);
  const phase = !live && last?.phase === "score"
    ? " · Development pilot · Latest slot " + (last.attempt * 4 + last.sample - 1)
    : sample?.phase ? " · Latest curve " + sample.phase : "";
  const status = "Experiment " + number(selected) + " · " + outcomes.length + " outcomes · ";
  byId("monitor-title").textContent = "Measurements · " + number(selected);
  byId("context").textContent = status + (live ? "Local session" : "Published data") + phase
    + (last ? " · Last outcome " + last.status : "")
    + (finite(last?.elapsed) ? " · Total elapsed " + seconds(last.elapsed) : "");
  const metrics = byId("metrics");
  metrics.replaceChildren();
  const calibration = sample && isCalibration(sample) && !outcomes.length;
  const right = calibration ? showCalibration(rows, snapshots)
    : ["Last reward", finite(last?.reward) ? last.reward.toFixed(4) : "—"];
  for (const [name, value] of [["Train accuracy", pct(sample?.train)], ["Validation", pct(sample?.validation)],
    ["Training time", seconds(sample?.seconds ?? last?.seconds)], right]) {
    const div = field("div");
    div.append(field("span", name), field("strong", value));
    metrics.append(div);
  }
  document.querySelector('[data-chart="reward"]').hidden = Boolean(calibration);
  if (calibration && view === "reward") {
    view = "accuracy";
    for (const tab of document.querySelectorAll("[data-chart]")) {
      tab.setAttribute("aria-pressed", String(tab.dataset.chart === view));
    }
  }
  plot(snapshots, outcomes);
  byId("stream").hidden = !live;
  if (live) log(rows);
}

function draw() {
  const current = document.activeElement?.id;
  grid();
  selection();
  monitor();
  if (current?.startsWith("experiment-")) byId(current)?.focus({preventScroll: true});
}

function display(rows, fromLocal) {
  live = fromLocal;
  events = rows.filter(e => e && validId(Number(e.experiment)) && typeof e.event === "string");
  completed = new Set(publicData.completed.filter(validId));
  if (live) for (const e of events) if (e.event === "experiment_complete") completed.add(Number(e.experiment));
  if (live && following && events.length) selected = Number(events.at(-1).experiment);
  byId("pause").hidden = byId("follow").hidden = !live;
  byId("source").classList.toggle("live", live);
  byId("source").textContent = live ? "Local monitor" : "Public study";
  draw();
}

// Only loopback pages request private data. Relative static paths also work under GitHub project Pages.
// https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API/Using_Fetch
async function read(path) {
  const response = await fetch(path, {cache: "no-store", mode: "same-origin", redirect: "error"});
  if (!response.ok) throw new Error("Unavailable");
  return response.json();
}

let lastBatch = null;
async function poll() {
  if (!paused) {
    try {
      const rows = await read("/events");
      if (!Array.isArray(rows)) throw new Error("Invalid feed");
      const batch = JSON.stringify(rows);
      if (!paused && (lastBatch !== batch || !live)) {
        if (events[0]?.time !== rows[0]?.time) focusedEvent = null;
        lastBatch = batch;
        display(rows, true);
      }
      byId("warning").hidden = true;
    } catch {
      if (live) {
        byId("warning").textContent = "Monitor disconnected. Showing the last received records. Retrying locally.";
        byId("warning").hidden = false;
      } else {
        display(publicData.events, false);
        return;
      }
    }
  }
  window.setTimeout(poll, 3000);
}

async function start() {
  showTask();
  draw();
  byId("first").oninput = byId("second").oninput = showTask;
  byId("filters").onchange = () => { following = false; focusedEvent = null; draw(); };
  byId("reset").onclick = () => { byId("filters").reset(); draw(); };
  byId("follow").onclick = () => {
    byId("filters").reset();
    focusedEvent = null;
    following = true;
    selected = Number(events.at(-1)?.experiment ?? selected);
    draw();
  };
  byId("pause").onclick = () => {
    paused = !paused;
    byId("pause").textContent = paused ? "Resume updates" : "Pause updates";
    byId("source").textContent = paused ? "Local · paused" : "Local monitor";
  };
  byId("type").onchange = () => { focusedEvent = null; log(idsFor(selected)); };
  for (const button of document.querySelectorAll("[data-chart]")) {
    button.onclick = () => {
      view = button.dataset.chart;
      for (const tab of document.querySelectorAll("[data-chart]")) tab.setAttribute("aria-pressed", String(tab === button));
      monitor();
    };
  }
  try {
    const data = await read("data.json");
    if (!Array.isArray(data.events) || !Array.isArray(data.completed)) throw new Error("Invalid publication");
    publicData = data;
  } catch {
    byId("warning").hidden = false;
    byId("warning").textContent = "Published observations are unavailable. Showing the study design only.";
  }
  display(publicData.events, false);
  if (local) poll();
}

start();

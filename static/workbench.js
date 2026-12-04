"use strict";

const get = id => document.getElementById(id);
const model = { methods: [], scenes: [], originals: [], measurement: null, finding: null, mask: false };
const show = (id, condition) => { get(id).hidden = !condition; };

async function api(path, options = {}) {
  const reply = await fetch(path, options);
  let result;
  try { result = await reply.json(); } catch { throw new Error("The local workstation did not provide a readable response."); }
  if (!reply.ok) throw new Error(result.error || "The workstation could not complete this request.");
  return result;
}

const post = (path, object) => api(path, { method: "POST", body: JSON.stringify(object),
  headers: { "Content-Type": "application/json" } });

let closeNotice;
function announce(message, error = false) {
  const status = get("status");
  status.textContent = message;
  status.classList.toggle("error", error);
  show("status", true);
  clearTimeout(closeNotice);
  closeNotice = setTimeout(() => show("status", false), error ? 8500 : 4500);
}

function listen(id, event, callback) {
  get(id).addEventListener(event, async e => {
    try { await callback(e); } catch (error) { announce(error.message, true); }
  });
}

function addOption(container, value, text) {
  const item = document.createElement("option");
  item.value = value;
  item.textContent = text;
  container.append(item);
  return item;
}

function installOptions() {
  for (const scene of model.scenes) addOption(get("demo"), scene.id, scene.title);
  const groups = new Map();
  for (const method of model.methods) {
    if (!groups.has(method.group)) {
      const group = document.createElement("optgroup");
      group.label = method.group;
      groups.set(method.group, group);
      get("operation").append(group);
    }
    addOption(groups.get(method.group), method.id, method.title);
  }
  methodChanged();
}

const selectedOperation = () => model.methods.find(op => op.id === get("operation").value);
const comparison = () => Boolean(selectedOperation()?.requires_return);
const selectedSource = () => model.originals.find(item => item.id === get("primary").value);

function methodChanged() {
  const method = selectedOperation();
  get("method-description").textContent = method?.description || "";
  get("returned").disabled = !comparison();
}

async function refreshOriginals(keepPrimary, keepReturn) {
  const { sources } = await api("/api/captures");
  const oldPrimary = keepPrimary ?? get("primary").value;
  const oldReturn = keepReturn ?? get("returned").value;
  model.originals = sources;
  const primary = get("primary");
  const returned = get("returned");
  primary.replaceChildren();
  returned.replaceChildren();
  addOption(primary, "", "Choose a loaded original");
  addOption(returned, "", "Choose a separate original");
  for (const item of sources) {
    addOption(primary, item.id, item.title);
    addOption(returned, item.id, item.title);
  }
  primary.value = oldPrimary || (sources.length ? sources[0].id : "");
  returned.value = oldReturn || "";
  await originalChanged(false);
}

async function originalChanged(reset) {
  if (reset) {
    get("echo").value = "0";
    get("coil").value = "0";
  }
  const item = selectedSource();
  if (!item) {
    show("source-original", false);
    get("source-summary").textContent = "";
    return;
  }
  get("source-original").href = `/api/captures/${item.id}/original`;
  show("source-original", true);
  const { source } = await api(`/api/captures/${item.id}`);
  get("echo").max = source.echo_count - 1;
  get("coil").max = source.coil_count - 1;
  const text = `${source.provenance}. ${source.shape[2]} × ${source.shape[3]} phase/readout matrix, ${source.coil_count} receivers, ${source.echo_count} measured echoes.`;
  get("source-summary").textContent = text;
  if (!model.measurement) get("dataset-title").textContent = source.title;
}

function readSettings() {
  let values;
  try { values = JSON.parse(get("options").value || "{}"); }
  catch { throw new Error("Physical settings must be a valid JSON object."); }
  if (!values || Array.isArray(values) || typeof values !== "object") throw new Error("Physical settings must be a JSON object.");
  return { echo: Number(get("echo").value), coil: Number(get("coil").value), ...values };
}

const number = value => Number.isFinite(value) ? new Intl.NumberFormat("en-US", {
  maximumFractionDigits: Math.abs(value) < 1 ? 5 : 3
}).format(value) : "—";

const fixed = (value, digits = 4) => Number.isFinite(value) ? value.toFixed(digits) : "—";
const signed = value => Number.isFinite(value) ? (value >= 0 ? "+" : "") + value.toFixed(4) : "—";

function cell(row, text, head = false) {
  const item = document.createElement(head ? "th" : "td");
  item.textContent = text;
  row.append(item);
  return item;
}

function makeTable(head, rows) {
  const table = document.createElement("table");
  const top = document.createElement("tr");
  for (const name of head) cell(top, name, true);
  table.append(top);
  for (const values of rows) {
    const line = document.createElement("tr");
    for (const value of values) cell(line, value);
    table.append(line);
  }
  return table;
}

function chamberCard(title, labelled) {
  const card = document.createElement("div");
  card.className = "chamber-card";
  const heading = document.createElement("h3");
  heading.textContent = title;
  if (labelled !== undefined) {
    heading.append(" ");
    const tag = document.createElement("span");
    tag.className = labelled ? "outcome-label" : "outcome-held";
    tag.textContent = labelled ? "LABEL" : "HOLD";
    heading.append(tag);
  }
  card.append(heading);
  return card;
}

function note(card, text) {
  const line = document.createElement("p");
  line.className = "chamber-note";
  line.textContent = text;
  card.append(line);
}

function renderMainChambers(panel, dual) {
  const title = document.createElement("h2");
  title.textContent = "Dual-chamber work-card reading";
  panel.append(title);
  for (const [name, chamber] of Object.entries(dual.chambers)) {
    const card = chamberCard(`Chamber ${name} · ${chamber.region.pixels} px · field ${chamber.work_card_field_hz[0]}…${chamber.work_card_field_hz[1]} Hz · R ${chamber.reference_rate_s_inv} s⁻¹`);
    const rows = chamber.branches.map(branch => [
      `${fixed(branch.field_hz_start, 0)}…${fixed(branch.field_hz_end, 0)}`,
      fixed(branch.b_fraction_at_best),
      `${fixed(branch.b_fraction_range[0], 3)}…${fixed(branch.b_fraction_range[1], 3)}`,
      fixed(branch.min_relative_residual, 4)]);
    card.append(makeTable(["branch field Hz", "B fraction", "fraction range", "min residual"], rows));
    note(card, `${chamber.compatible_branch_count} branch(es) of the six echoes within relative residual ≤ ${dual.chambers[name].relative_residual_tolerance}.`);
    panel.append(card);
  }
  const foot = document.createElement("p");
  foot.className = "chamber-note";
  foot.textContent = dual.reading_note;
  panel.append(foot);
}

const OUTCOME_TEXT = {
  label: "unique composition label",
  two_explanations: "two explanations remain",
  echoes_unreadable: "witness echoes unreadable",
  no_compatible_branch: "no compatible branch",
  not_evaluated: "not evaluated",
};

function renderWitnessChambers(panel, review) {
  const title = document.createElement("h2");
  const seconds = review.witness.echo_seconds.map(s => (s * 1e3).toFixed(2)).join("/");
  title.textContent = review.pairing === "paired"
    ? `Two-echo witness review · batch ${review.batch} · timing ${review.witness.receive_timing} at ${seconds} ms`
    : `Two-echo witness review held · ${review.suspend_reason}`;
  panel.append(title);
  for (const [name, chamber] of Object.entries(review.chambers)) {
    const labelled = chamber.outcome === "label";
    const card = chamberCard(`Chamber ${name} — ${OUTCOME_TEXT[chamber.outcome] || chamber.outcome}`, labelled);
    if (chamber.outcome === "not_evaluated") {
      note(card, review.suspend_detail || "The pairing was suspended before chamber reading.");
      panel.append(card);
      continue;
    }
    if (labelled) note(card, `B fraction label ${fixed(chamber.label_b_fraction)} · field ${fixed(chamber.label_field_hz, 0)} Hz`);
    note(card, `observed Δφ ${signed(chamber.observed_phase_difference_rad)} rad · echo medians ${chamber.witness_median_magnitude_per_echo.map(v => fixed(v, 3)).join(" / ")} (floor ${chamber.witness_median_floor})`);
    const rows = (chamber.branches || []).map(branch => [
      `${fixed(branch.best_field_hz, 0)} Hz`,
      fixed(branch.b_fraction_at_best),
      signed(branch.replayed_phase_difference_rad),
      signed(branch.circular_phase_difference_rad),
      branch.compatible === undefined ? "—" : (branch.compatible ? "kept" : "eliminated")]);
    if (rows.length) card.append(makeTable(["branch", "B fraction", "replayed Δφ", "Δ diff rad", "decision"], rows));
    if (chamber.explanation) note(card, chamber.explanation);
    panel.append(card);
  }
  for (const line of review.handover || []) {
    const item = document.createElement("p");
    item.className = "chamber-note";
    item.textContent = line;
    panel.append(item);
  }
}

function renderChambers(details) {
  const panel = get("chambers");
  panel.replaceChildren();
  if (details.dual_chamber) renderMainChambers(panel, details.dual_chamber);
  if (details.dual_chamber_witness) renderWitnessChambers(panel, details.dual_chamber_witness);
}

function renderShiftReview(result) {
  const panel = get("shift-result");
  panel.replaceChildren();
  const title = document.createElement("h2");
  title.textContent = `Off-shift timing review · batch ${result.batch} · main scan ${result.main_scan.visit}`;
  panel.append(title);
  for (const timing of result.timings) {
    const seconds = timing.echo_seconds.map(s => (s * 1e3).toFixed(2)).join("/");
    const card = chamberCard(`${timing.receive_timing} at ${seconds} ms · ${timing.visit}`);
    for (const [name, chamber] of Object.entries(timing.chambers)) {
      const label = chamber.outcome === "label" ? ` — label B fraction ${fixed(chamber.label_b_fraction)}` : "";
      note(card, `chamber ${name}: ${OUTCOME_TEXT[chamber.outcome] || chamber.outcome}${label}`);
    }
    panel.append(card);
  }
  if (result.timings_not_in_library.length) {
    const missing = document.createElement("p");
    missing.className = "chamber-note";
    missing.textContent = `Listed timing(s) not in the library: ${result.timings_not_in_library.join(", ")}.`;
    panel.append(missing);
  }
  const foot = document.createElement("p");
  foot.className = "chamber-note";
  foot.textContent = "Only the adopted pair can certify this batch off-shift; the unselected listed timing pair cannot substitute.";
  panel.append(foot);
}

function renderAliquot(result) {
  const panel = get("aliquot-result");
  panel.replaceChildren();
  const verdict = document.createElement("div");
  verdict.className = `verdict ${result.verdict}`;
  verdict.textContent = `${result.verdict.toUpperCase()} — ${result.reason}`;
  panel.append(verdict);
  const rows = Object.entries(result.portions).map(([name, portion]) => [
    name,
    portion.status,
    portion.b_fraction === undefined ? "—" : fixed(portion.b_fraction),
    portion.difference_from_label === undefined ? "—" : signed(portion.difference_from_label)]);
  panel.append(makeTable(["portion", "status", "B fraction", "Δ from label"], rows));
  const provenance = document.createElement("p");
  provenance.className = "chamber-note";
  provenance.textContent = `label ${fixed(result.label_b_fraction)} ± ${result.tolerance} · chamber ${result.chamber} · batch ${result.batch} · ` +
    `reads ${result.provenance.scan_group ?? "?"}/${result.provenance.port ?? "?"} · ` +
    `batch match ${result.provenance.matches_label_batch ? "yes" : "no"} · chamber match ${result.provenance.matches_label_chamber ? "yes" : "no"}`;
  panel.append(provenance);
}


function renderFacts(details) {
  const list = get("facts");
  list.replaceChildren();
  const values = Object.entries(details).filter(([,data]) => ["number","boolean"].includes(typeof data)).slice(0, 9);
  for (const [name, data] of values) {
    const entry = document.createElement("div");
    entry.className = "fact";
    const key = document.createElement("span");
    key.textContent = name.replaceAll("_", " ");
    const score = document.createElement("strong");
    score.textContent = typeof data === "boolean" ? (data ? "Yes" : "No") : number(data);
    entry.append(score, key);
    list.append(entry);
  }
}

function display(result) {
  model.measurement = result;
  model.finding = null;
  model.mask = false;
  const summary = result.result;
  const source = model.originals.find(item => item.id === result.request.source_id);
  get("dataset-title").textContent = source?.title || "Stored observation";
  get("measurement-title").textContent = summary.operation.title;
  get("metric-value").textContent = number(summary.metric.value);
  get("metric-units").textContent = summary.metric.unit;
  show("metric", true);
  get("layer").replaceChildren();
  for (const layer of summary.layers) addOption(get("layer"), layer.id, layer.title);
  show("layer-tools", true);
  show("save-form", true);
  show("saved-actions", false);
  show("aliquot-panel", false);
  get("aliquot-result").replaceChildren();
  get("shift-result").replaceChildren();
  get("finding-name").value = summary.operation.title;
  const report = get("report");
  report.href = `/api/results/${result.id}/report.json`;
  show("report", true);
  renderFacts(summary.details);
  renderChambers(summary.details);
  selectLayer();
}

function selectLayer() {
  if (!model.measurement) return;
  const layer = model.measurement.result.layers.find(x => x.id === get("layer").value);
  if (!layer) return;
  const base = `/api/results/${model.measurement.id}/layers/${layer.id}`;
  const preview = get("preview");
  preview.src = base + (model.mask ? "/support.png" : "/preview.png");
  preview.alt = model.mask ? `Supported pixels for ${layer.title}` : layer.title;
  get("mask-toggle").setAttribute("aria-pressed", model.mask ? "true" : "false");
  get("axes").textContent = `${layer.axis_x.name} (${layer.axis_x.unit}) · ${layer.axis_y.name} (${layer.axis_y.unit}) · ${layer.statistics.qualified_pixels.toLocaleString()} valid cells`;
  get("point").textContent = "Click a grid sample to read its numeric value.";
  get("numeric").href = base + "/numeric.zip";
  get("table").href = base + "/numeric.csv";
  get("chart").href = base + "/chart.png";
  const request = model.measurement.request;
  get("native-window").href = `/api/captures/${request.source_id}/native-window.zip?echo=${request.options.echo ?? 0}&coil=${request.options.coil ?? 0}`;
  show("preview", true);
  show("blank", false);
  show("downloads", true);
}

async function run() {
  const original = get("primary").value;
  const returned = get("returned").value;
  const method = selectedOperation();
  if (!original || !method) throw new Error("Select a primary original and an operation.");
  if (comparison() && (!returned || returned === original)) throw new Error("Select a genuinely separate original for this operation.");
  const button = get("run");
  button.disabled = true;
  try {
    const settings = readSettings();
    const request = { operation: method.id, source_id: original, options: settings };
    if (comparison()) request.return_id = returned;
    const { measurement } = await post("/api/measure", request);
    display(measurement);
    announce("Measurement ready.");
  } finally { button.disabled = false; }
}

function setFinding(finding) {
  model.finding = finding;
  get("evidence").href = `/api/findings/${finding.id}/evidence.zip`;
  show("saved-actions", true);
  const labelled = Boolean(model.measurement?.result?.details?.dual_chamber_witness);
  show("aliquot-panel", labelled);
  get("aliquot-result").replaceChildren();
}

async function loadFinding(id) {
  const { finding } = await api(`/api/findings/${id}`);
  const prior = finding.measurement.request;
  await refreshOriginals(prior.source_id, prior.return_id);
  get("operation").value = prior.operation;
  get("options").value = JSON.stringify(prior.options, null, 2);
  get("echo").value = prior.options.echo || 0;
  get("coil").value = prior.options.coil || 0;
  methodChanged();
  display(finding.measurement);
  get("finding-name").value = finding.title;
  setFinding(finding);
  if (get("library").open) get("library").close();
}

async function openLocalFindings() {
  const { findings } = await api("/api/findings");
  const list = get("local-findings");
  list.replaceChildren();
  if (!findings.length) {
    list.textContent = "No findings saved in this library.";
    return;
  }
  for (const row of findings) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = row.title;
    button.className = "secondary";
    button.addEventListener("click", () => loadFinding(row.id).catch(e => announce(e.message, true)));
    list.append(button);
  }
}

listen("operation", "change", methodChanged);
listen("primary", "change", () => originalChanged(true));
listen("layer", "change", selectLayer);
listen("mask-toggle", "click", () => { model.mask = !model.mask; selectLayer(); });
listen("open-demo", "click", async () => {
  const { source } = await api(`/api/teaching/${get("demo").value}`, { method: "POST" });
  await refreshOriginals(source.id);
  announce(`${source.title} opened.`);
});
listen("source-upload", "submit", async e => {
  e.preventDefault();
  const { source } = await api("/api/captures", { method: "POST", body: new FormData(e.target) });
  await refreshOriginals(source.id);
  announce("Native original uploaded and retained.");
});
listen("run", "click", run);
listen("preview", "click", async e => {
  const layer = model.measurement.result.layers.find(x => x.id === get("layer").value);
  if (!layer) return;
  const rect = get("preview").getBoundingClientRect();
  const row = Math.min(layer.shape[0] - 1, Math.max(0, Math.floor((e.clientY - rect.top) / rect.height * layer.shape[0])));
  const column = Math.min(layer.shape[1] - 1, Math.max(0, Math.floor((e.clientX - rect.left) / rect.width * layer.shape[1])));
  const { point } = await api(`/api/results/${model.measurement.id}/layers/${layer.id}/point?row=${row}&column=${column}`);
  get("point").textContent = `Row ${row}, column ${column} · x ${number(point.x)}, y ${number(point.y)} · ${point.qualified ? `${number(point.value)} ${point.unit}` : "Unsupported original or derived sample"}`;
  if (layer.id.startsWith("native-")) {
    const r = model.measurement.request;
    const origin = `/api/captures/${r.source_id}`;
    const sample = `row=${row}&channel=${column}&echo=${r.options.echo ?? 0}&coil=${r.options.coil ?? 0}`;
    const { point: original } = await api(`${origin}/native-point?${sample}`);
    get("native-window").href = `${origin}/native-window.zip?${sample}`;
    const receipt = original.original_sample_supported ? "Supported original" : "Unsupported original; stored codes retained";
    get("point").textContent = `${receipt} · Row ${row}, column ${column} · I ${number(original.real_receiver_units)}, Q ${number(original.imaginary_receiver_units)} · kx ${number(original.read_cycles_per_mm)}, ky ${number(original.phase_cycles_per_mm)} cycles/mm · ${number(original.row_trigger_seconds)} s`;
  }
});
listen("save-form", "submit", async e => {
  e.preventDefault();
  const { finding } = await post("/api/findings", { result_id: model.measurement.id, title: get("finding-name").value });
  setFinding(finding);
  announce("Finding saved.");
});
listen("recompute", "click", async () => {
  const { verified, fingerprint } = await post(`/api/findings/${model.finding.id}/reproduce`, {});
  if (!verified) throw new Error("The finding did not reproduce.");
  announce(`Reproduced on the original arrays · ${fingerprint.slice(0, 12)}.`);
});
listen("library-open", "click", async () => {
  await openLocalFindings();
  get("library").showModal();
});
listen("shift-review", "click", async () => {
  const original = get("primary").value;
  if (!original) throw new Error("Select the FV19 six-echo main scan first.");
  const result = await post("/api/shift-review", { source_id: original });
  renderShiftReview(result);
  announce("Off-shift timing review ready.");
});
listen("aliquot-check", "click", async () => {
  if (!model.finding) throw new Error("Save the witness finding before checking repackaged portions.");
  const manual = get("aliquot-reads").value.trim();
  let body;
  if (manual) {
    try { body = JSON.parse(manual); } catch { throw new Error("Raw reads must be a valid JSON object with scan_group, port and reads."); }
  } else {
    body = { packet: get("aliquot-packet").value };
  }
  const result = await post(`/api/findings/${model.finding.id}/aliquot-check`, body);
  renderAliquot(result);
});

async function loadPackets() {
  const select = get("aliquot-packet");
  select.replaceChildren();
  try {
    const data = await api("/api/aliquot-packets");
    for (const packet of data.packets) addOption(select, packet.packet, `${packet.packet} · ${packet.scan_group}`);
    if (!data.packets.length) addOption(select, "", "No packet list — enter raw reads");
  } catch { addOption(select, "", "Packet list unavailable"); }
}
listen("restore-form", "submit", async e => {
  e.preventDefault();
  const action = e.submitter.id === "restore-exchange" ? "restore" : "check";
  const response = await api(`/api/exchange/${action}`, { method: "POST", body: new FormData(e.target) });
  get("exchange-result").textContent = `Verified ${response.exchange.independent_member_digest_verifications} saved evidence members.`;
  if (response.finding) await loadFinding(response.finding.id);
});

(async function start() {
  try {
    const [ready, found, material] = await Promise.all([api("/health"),api("/api/methods"),api("/api/teaching")]);
    get("health").textContent = ready.ready ? "Local library ready" : "Local library unavailable";
    model.methods = found.methods;
    model.scenes = material.observations;
    installOptions();
    await refreshOriginals();
    await loadPackets();
  } catch (error) { announce(error.message, true); }
})();

const $ = (id) => document.getElementById(id);
const ICONS = { SUPPORTED: "✓", CONTRADICTED: "✕", INSUFFICIENT_EVIDENCE: "?", OUT_OF_SCOPE: "–" };
const LABELS = { SUPPORTED: "Supported", CONTRADICTED: "Contradicted", INSUFFICIENT_EVIDENCE: "Not enough evidence", OUT_OF_SCOPE: "Not visual" };
const percent = (x, digits = 1) => (100 * x).toFixed(digits) + "%";

/** Build an element. Text always goes through textContent, so model output cannot inject markup. */
function el(tag, attributes = {}, ...children) {
  const svg = ["svg", "g", "line", "rect", "circle", "text", "title"].includes(tag);
  const node = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}
const verdict = (v) => el("span", { class: `verdict ${v}`, "data-icon": ICONS[v] }, LABELS[v]);

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`);
  return body;
}

// ---------------------------------------------------------------- check a response

let current = { sample: null, file: null };

function choose({ sample = null, file = null, src }) {
  current = { sample, file };
  $("photo").src = src;
  $("boxes").replaceChildren();
  $("output").hidden = true;
  $("status").textContent = "";
  for (const b of $("samples").children) b.setAttribute("aria-pressed", String(b.dataset.file === sample));
}

/** The photo is letterboxed inside its frame, so the overlay has to follow it. */
function alignBoxes() {
  const img = $("photo");
  if (!img.naturalWidth) return;
  const scale = Math.min(img.clientWidth / img.naturalWidth, img.clientHeight / img.naturalHeight);
  const w = img.naturalWidth * scale, h = img.naturalHeight * scale;
  Object.assign($("boxes").style, { width: `${w}px`, height: `${h}px`, left: `${(img.clientWidth - w) / 2}px`, top: `${(img.clientHeight - h) / 2}px` });
}

function drawBoxes(claim) {
  const color = { SUPPORTED: "var(--good)", CONTRADICTED: "var(--critical)" }[claim.verdict] || "var(--warning)";
  const seen = new Set();
  $("boxes").replaceChildren(...claim.evidence.flatMap((e) => e.detections).filter((d) => !seen.has(String(d.box)) && seen.add(String(d.box))).map((d) => {
    const [x1, y1, x2, y2] = d.box;
    return el("rect", { x: x1, y: y1, width: x2 - x1, height: y2 - y1, style: `stroke: ${color}` });
  }));
  alignBoxes();
}

function renderClaim(result) {
  const p = result.probability == null ? "" : `P(true) ${result.probability.toFixed(2)}`;
  const details = el("details", { name: "claim" },
    el("summary", {}, el("span", {}, result.claim.text, " ", el("small", {}, p)), verdict(result.verdict)),
    el("div", { class: "evidence" },
      ...(result.explanation.startsWith("Limited by") ? [el("p", {}, result.explanation.split(/(?<=\))\. /)[0] + ".")] : []),
      ...result.evidence.map((e) => el("p", {}, el("b", {}, e.source.replace("_", " ")), ` ${e.reasoning}`)),
      ...(result.fusion ? [el("p", {}, el("code", {}, result.fusion.formula))] : [el("p", {}, result.explanation)])));
  details.addEventListener("toggle", () => details.open && drawBoxes(result));
  return el("li", {}, details);
}

function render(result) {
  const summary = [verdict(result.verdict)];
  if (!result.claims.length) summary.push(el("p", {}, "No checkable claims were found in this text."));
  if (result.repaired) {
    const again = result.repaired.reverified_verdict;
    summary.push(el("div", { class: "repair" }, el("b", {}, "Repaired: "), result.repaired.text || "Nothing in the response survived.",
      ...(result.repaired.unverified.length ? [el("p", { class: "hint" }, `Kept but not verified: ${result.repaired.unverified.join(" ")}`)] : []),
      ...(again ? [el("p", { class: "hint" }, `Checked again after the repair: ${LABELS[again].toLowerCase()}.`)] : [])));
  }
  $("summary").replaceChildren(...summary);
  $("claims").replaceChildren(...result.claims.map(renderClaim));
  $("output").hidden = false;
  const worst = result.claims.find((c) => c.verdict === "CONTRADICTED") || result.claims[0];
  if (worst) $("claims").children[result.claims.indexOf(worst)].firstChild.open = true;
}

async function run() {
  const form = new FormData();
  form.append("text", $("text").value);
  if (current.file) form.append("image", current.file); else form.append("sample", current.sample);
  $("run").disabled = true;
  $("status").textContent = "Running the models. The first check also loads them, which can take a minute.";
  try {
    render(await api("/api/analyze", { method: "POST", body: form }));
    $("status").textContent = "";
  } catch (error) {
    $("status").textContent = error.message;
  } finally {
    $("run").disabled = false;
  }
}

// ---------------------------------------------------------------- benchmark

function table(head, rows, ours) {
  return el("div", { class: "scroll" }, el("table", {},
    el("thead", {}, el("tr", {}, ...head.map((h) => el("th", {}, h)))),
    el("tbody", {}, ...rows.map((r) => el("tr", r[0] === ours ? { class: "ours" } : {}, ...r.map((c) => el("td", {}, String(c))))))));
}

/** Accuracy with its 95% interval per method, on a shared axis from chance to perfect. */
function accuracyChart(methods) {
  const names = Object.keys(methods), row = 34, left = 190, width = 720, right = 60, top = 8;
  const x = (v) => left + (v - 0.5) / 0.5 * (width - left - right);
  const height = top + names.length * row + 24;
  const svg = el("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Accuracy of each method with 95% intervals; the same numbers are in the table below." });
  for (const v of [0.5, 0.6, 0.7, 0.8, 0.9, 1]) {
    svg.append(el("line", { class: "grid", x1: x(v), x2: x(v), y1: top, y2: height - 22 }), el("text", { x: x(v), y: height - 6, "text-anchor": "middle" }, percent(v, 0)));
  }
  names.forEach((name, i) => {
    const m = methods[name], y = top + i * row + row / 2, color = name === "VisionGuard" ? "var(--accent)" : "var(--other)";
    svg.append(el("g", {},
      el("title", {}, `${name}: ${percent(m.accuracy)} (95% interval ${percent(m.accuracy_ci[0])} to ${percent(m.accuracy_ci[1])})`),
      el("rect", { class: "hit", x: 0, y: y - row / 2, width, height: row }),
      el("text", { class: "label", x: left - 12, y: y + 4, "text-anchor": "end" }, name),
      el("line", { class: "interval", x1: x(m.accuracy_ci[0]), x2: x(m.accuracy_ci[1]), y1: y, y2: y, style: `stroke: ${color}` }),
      el("circle", { cx: x(m.accuracy), cy: y, r: 5, style: `fill: ${color}; stroke: var(--surface); stroke-width: 2` }),
      el("text", { class: "label", x: width - 4, y: y + 4, "text-anchor": "end" }, percent(m.accuracy))));
  });
  return svg;
}

const tile = (value, label) => el("div", { class: "tile" }, el("strong", {}, value), el("span", {}, label));
const words = (s) => s.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());

function renderBenchmark(r) {
  const names = Object.keys(r.methods).reverse(), all = { ...r.methods, ...r.ablations };
  $("benchmark").replaceChildren(
    el("section", {},
      el("h2", { style: "margin-top: 0" }, `${r.claims} claims about ${r.photos} COCO photos held out from calibration`),
      el("p", { class: "hint" }, `${percent(r.share_true, 0)} of the claims are true, so guessing scores about 50%. Labels come from COCO's human annotations.`),
      el("div", { class: "tiles" },
        tile(percent(r.methods.VisionGuard.accuracy), "of claims judged correctly"),
        tile(percent(r.with_abstention.accuracy_when_answered), `when it may abstain (answers ${percent(r.with_abstention.answered, 0)})`),
        tile(percent(r.responses.false_claims_removed), "of planted false claims removed by repair"),
        tile(percent(r.responses.true_claims_kept), "of true claims kept by repair"))),
    el("section", {}, el("h2", { style: "margin-top: 0" }, "Accuracy by method"), accuracyChart(r.methods),
      table(["Method", "Accuracy", "95% interval", "AUROC", "F1 (false claims)", "Calibration error"],
        Object.entries(all).map(([n, m]) => [n, percent(m.accuracy), `${percent(m.accuracy_ci[0])} to ${percent(m.accuracy_ci[1])}`, m.auroc.toFixed(3), m.hallucination_f1.toFixed(3), m.calibration_error.toFixed(3)]), "VisionGuard")),
    el("section", {}, el("h2", { style: "margin-top: 0" }, "Accuracy by claim type"),
      table(["Claim type", "Claims", ...names], Object.entries(r.accuracy_by_type).map(([t, m]) => [words(t), m.n, ...names.map((n) => percent(m[n]))]))),
    el("section", {}, el("h2", { style: "margin-top: 0" }, "False claims caught, by how they were made"),
      table(["Change", "Claims", "Caught"], Object.entries(r.false_claims_caught).map(([k, m]) => [words(k), m.n, percent(m.recall)]))));
}

// ---------------------------------------------------------------- start

for (const tab of document.querySelectorAll("[role=tab]")) {
  tab.addEventListener("click", async () => {
    for (const t of document.querySelectorAll("[role=tab]")) {
      t.setAttribute("aria-selected", String(t === tab));
      $(t.dataset.tab).hidden = t !== tab;
    }
    if (tab.dataset.tab === "benchmark" && !$("benchmark").children.length) {
      try { renderBenchmark(await api("/api/results")); } catch (error) { $("benchmark").textContent = error.message; }
    }
  });
}
$("run").addEventListener("click", run);
$("photo").addEventListener("load", alignBoxes);
window.addEventListener("resize", alignBoxes);
$("file").addEventListener("change", () => {
  const file = $("file").files[0];
  if (file) choose({ file, src: URL.createObjectURL(file) });
});
api("/api/samples").then((samples) => {
  $("samples").append(...samples.map((s) => {
    const button = el("button", { "data-file": s.file, "aria-pressed": "false", title: s.file }, el("img", { src: `/samples/${s.file}`, alt: s.file.replace(/\.jpg$/, "").replace("_", " ") }));
    button.addEventListener("click", () => { $("file").value = ""; $("text").value = s.response; choose({ sample: s.file, src: `/samples/${s.file}` }); });
    return button;
  }));
  $("samples").firstChild.click();
});

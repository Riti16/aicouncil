// AI Council interface: one event stream drives everything, live or replayed.

const $ = (sel, el = document) => el.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => `${Math.round((x ?? 0) * 100)}%`;

const STANCES = ["oppose", "lean_oppose", "conditional", "lean_support", "support"];
const STANCE_LABEL = { oppose: "Oppose", lean_oppose: "Lean oppose", conditional: "Conditional", lean_support: "Lean support", support: "Support" };
const VERDICT_LABEL = { go: "GO", conditional_go: "CONDITIONAL GO", no_go: "NO GO", insufficient_information: "NEED MORE INFORMATION" };
const RESPONSE_VERB = { concede: "concedes", partially_concede: "partially concedes", rebut: "rebuts" };
const ARMS = ["single", "deliberate", "council_no_debate", "council"];
const ARM_LABEL = { single: "Single call", deliberate: "Single call, deliberate", council_no_debate: "Council, no debate", council: "Council with debate" };
const STEPS = ["frame", "research", "opening", "cross", "revise", "judge"];

let members = [];
let stream = null;
let state = fresh();

function fresh() {
  return { question: "", replay: null, rounds: null, frame: null, evidence: [], researchNote: null, positions: {}, challenges: [], responses: {}, verdict: null, done: null, status: {}, step: null, finished: false };
}

const memberIndex = (id) => Math.max(0, members.findIndex((m) => m.id === id));
const memberColor = (id) => `var(--s${(memberIndex(id) % 4) + 1})`;
const memberName = (id) => members.find((m) => m.id === id)?.name ?? id;
const ownerOfClaim = (cid) => members.find((m) => cid?.startsWith(m.prefix + "-"))?.id;

// ---------------------------------------------------------------- theme
(function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("ai-council-theme"); } catch { /* storage unavailable */ }
  if (saved) document.documentElement.dataset.theme = saved;
  $("#theme-toggle").addEventListener("click", () => {
    const current = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("ai-council-theme", next); } catch { /* storage unavailable */ }
  });
})();

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tab").forEach((tab) =>
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => { t.classList.toggle("active", t === tab); t.setAttribute("aria-selected", t === tab); });
    $("#tab-council").hidden = tab.dataset.tab !== "council";
    $("#tab-evaluation").hidden = tab.dataset.tab !== "evaluation";
    if (tab.dataset.tab === "evaluation") loadEvals();
  })
);

// ---------------------------------------------------------------- expandable text
document.addEventListener("click", (e) => {
  const el = e.target.closest(".clamp");
  if (el && !e.target.closest("a")) el.classList.toggle("open");
});

// ---------------------------------------------------------------- tooltip
const tip = $("#tooltip");
document.addEventListener("mouseover", (e) => {
  const el = e.target.closest("[data-tip]");
  if (!el) { tip.hidden = true; return; }
  tip.textContent = el.dataset.tip;
  tip.hidden = false;
});
document.addEventListener("mousemove", (e) => {
  if (tip.hidden) return;
  const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8);
  tip.style.left = `${x}px`;
  tip.style.top = `${e.clientY + 16}px`;
});

// ---------------------------------------------------------------- API keys
const KEY_LABEL = { openrouter: "OpenRouter", gemini: "Gemini (research)" };

function showKeys(open) {
  $("#keys-card").hidden = !open;
  $("#keys-toggle").setAttribute("aria-expanded", String(open));
  if (open) $("#key-input").focus();
}
$("#keys-toggle").addEventListener("click", () => showKeys($("#keys-card").hidden));
$("#status-chip").addEventListener("click", () => showKeys(true));

function renderKeyList(keys) {
  $("#key-list").innerHTML = ["openrouter", "gemini"].map((p) => {
    const source = keys[p];
    const text = source === "page" ? "set from this page" : source === "environment" ? "set in the environment" : "not set";
    const forget = source === "page" ? `<button data-forget="${p}">Forget</button>` : "";
    return `<li><b>${esc(KEY_LABEL[p])}:</b> ${esc(text)}${forget}</li>`;
  }).join("");
}

$("#key-list").addEventListener("click", async (e) => {
  const provider = e.target.dataset?.forget;
  if (!provider) return;
  await fetch(`/api/keys/${provider}`, { method: "DELETE" });
  loadStatus();
});

$("#key-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const message = $("#key-message");
  message.className = "small";
  message.textContent = "Checking the key…";
  $("#key-save").disabled = true;
  try {
    const res = await fetch("/api/keys", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider: $("#key-provider").value, key: $("#key-input").value }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "That does not look like a valid key.");
    $("#key-input").value = "";
    message.className = "small ok";
    message.textContent = "Key saved. You can convene the council.";
    await loadStatus();
  } catch (err) {
    message.className = "small error";
    message.textContent = err.message;
  } finally {
    $("#key-save").disabled = false;
  }
});

// ---------------------------------------------------------------- status & saved sessions
async function loadStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    members = s.members;
    renderKeyList(s.keys || {});
    const chip = $("#status-chip");
    chip.classList.add("clickable");
    if (!s.model) {
      chip.textContent = "No API key: replay only";
      chip.title = "Click to add a free key";
      $("#convene").disabled = true;
      $("#budget-note").textContent = "Add a free OpenRouter key (API keys, top right) to run live sessions.";
      if (!loadStatus.prompted) { showKeys(true); loadStatus.prompted = true; }
    } else {
      const left = s.free_requests_left != null ? ` · ${s.free_requests_left} free requests left today` : "";
      chip.textContent = `${s.provider} · ${s.model}${left}`;
      chip.title = s.research_model ? `Research: ${s.research_model}` : "";
      $("#convene").disabled = s.busy;
      $("#budget-note").textContent = s.free_requests_left != null ? "A session with 1 debate round uses up to 14 requests." : "";
    }
  } catch {
    $("#status-chip").textContent = "Server unreachable";
  }
}

async function loadSaved() {
  const select = $("#saved-select");
  try {
    const items = await (await fetch("/api/saved")).json();
    select.innerHTML = items.length
      ? items.map((i) => `<option value="${esc(i.name)}">${i.sample ? "Sample: " : ""}${esc(i.question)} — ${esc(VERDICT_LABEL[i.verdict] ?? i.verdict)}${i.sample ? "" : ` (${new Date(i.modified * 1000).toLocaleDateString()})`}</option>`).join("")
      : `<option value="">No saved sessions yet</option>`;
    $("#replay").disabled = !items.length;
  } catch {
    select.innerHTML = `<option value="">Could not load saved sessions</option>`;
  }
}

// ---------------------------------------------------------------- starting sessions
function busy(on) {
  $("#convene").disabled = on;
  $("#replay").disabled = on;
  $("#convene").textContent = on ? "Council in session…" : "Convene the council";
}

function listen(url) {
  if (stream) stream.close();
  stream = new EventSource(url);
  stream.onmessage = (msg) => handle(JSON.parse(msg.data));
  stream.onerror = () => {
    if (!state.finished) showError("Lost the connection to the server.");
    stream.close();
    busy(false);
  };
}

$("#ask-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  hideError();
  busy(true);
  const body = {
    question: $("#question").value.trim(),
    context: $("#context").value.trim() || null,
    rounds: Number($("#rounds").value),
    research: $("#research").checked,
  };
  try {
    const res = await fetch("/api/runs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    listen(`/api/runs/${data.id}/events`);
  } catch (err) {
    showError(err.message);
    busy(false);
  }
});

$("#replay").addEventListener("click", () => {
  const name = $("#saved-select").value;
  if (!name) return;
  hideError();
  busy(true);
  listen(`/api/saved/${encodeURIComponent(name)}/events?speed=${$("#replay-speed").value}`);
});

function showError(message) { const b = $("#error-banner"); b.textContent = message; b.hidden = false; }
function hideError() { $("#error-banner").hidden = true; }

// ---------------------------------------------------------------- event handling
function handle(ev) {
  switch (ev.type) {
    case "started":
      state = fresh();
      state.question = ev.question;
      state.replay = ev.replay ?? null;
      state.rounds = ev.rounds ?? null;
      members.forEach((m) => (state.status[m.id] = { text: "Waiting for the question to be framed", thinking: false }));
      $("#session").hidden = false;
      $("#session-kind").textContent = state.replay ? `Replay · ${(ev.models || []).join(", ")}` : `Live session · ${(ev.models || []).join(", ")}`;
      $("#session-title").textContent = ev.question;
      $("#frame-statement").textContent = "";
      $("#frame-details").hidden = true;
      $("#verdict").hidden = true;
      $("#session-stats").innerHTML = "";
      setStep("frame", "Framing the decision…");
      renderAll();
      $("#session").scrollIntoView({ behavior: "smooth", block: "start" });
      break;
    case "frame":
      state.frame = ev.frame;
      $("#frame-statement").textContent = ev.frame.decision_statement;
      renderFrame();
      setStep("research", "Gathering evidence…");
      break;
    case "research":
      state.evidence = ev.evidence;
      state.researchNote = ev.note;
      renderEvidence();
      setStep("opening", "Members are writing their opening statements independently…");
      members.forEach((m) => (state.status[m.id] = { text: "Writing opening statement", thinking: true }));
      renderChamber();
      break;
    case "position": {
      const a = ev.assessment;
      (state.positions[a.agent_id] ||= {})[a.round] = a;
      state.status[a.agent_id] = a.round === 0
        ? { text: "Opening statement given", thinking: false }
        : { text: a.revision_note?.startsWith("No challenges") ? "Not challenged; position unchanged" : "Revised position", thinking: false };
      renderMember(a.agent_id);
      renderTracker();
      break;
    }
    case "round_closed":
      if (ev.round === 0 && state.rounds !== 0) {
        setStep("cross", "Members are cross-examining each other's claims…");
        members.forEach((m) => (state.status[m.id] = { text: "Cross-examining", thinking: true }));
        renderChamber();
      } else {
        setStep("judge", "The Judge is weighing the arguments and evidence…");
      }
      break;
    case "challenges":
      state.challenges.push(...ev.challenges);
      if (state.step !== "cross") setStep("cross", "Members are cross-examining each other's claims…");
      if (ev.challenger) {
        const n = ev.challenges.length;
        state.status[ev.challenger] = { text: n ? `Raised ${n} challenge${n > 1 ? "s" : ""}` : "Raised no challenges", thinking: false };
      }
      renderChamber();
      renderDebate();
      break;
    case "responses":
      ev.responses.forEach((r) => (state.responses[r.challenge_id] = r));
      setStep("revise", "Members are answering the challenges against them…");
      state.status[ev.responder] = { text: "Answered challenges", thinking: true };
      renderMember(ev.responder);
      renderDebate();
      break;
    case "verdict":
      state.verdict = ev.verdict;
      setStep("judge", "The Judge has ruled.");
      renderVerdict();
      break;
    case "done":
      state.done = ev;
      state.finished = true;
      finishSteps();
      renderStats();
      renderDebate();
      renderTrackerNotes();
      stream?.close();
      busy(false);
      loadSaved();
      loadStatus();
      break;
    case "error":
      state.finished = true;
      showError(ev.message);
      $("#activity").textContent = "The session stopped.";
      stream?.close();
      busy(false);
      loadStatus();
      break;
    case "log":
      $("#activity").textContent = ev.message;
      break;
  }
}

function setStep(step, activity) {
  state.step = step;
  const idx = STEPS.indexOf(step);
  document.querySelectorAll("#stepper li").forEach((li) => {
    const i = STEPS.indexOf(li.dataset.step);
    li.classList.toggle("active", i === idx);
    li.classList.toggle("done", i < idx);
    li.classList.toggle("skipped", i < idx && (li.dataset.step === "cross" || li.dataset.step === "revise") && !state.challenges.length && step === "judge");
  });
  if (activity) $("#activity").textContent = activity;
}

function finishSteps() {
  document.querySelectorAll("#stepper li").forEach((li) => {
    li.classList.remove("active");
    const debateStep = li.dataset.step === "cross" || li.dataset.step === "revise";
    li.classList.toggle("skipped", debateStep && !state.challenges.length);
    li.classList.toggle("done", !(debateStep && !state.challenges.length));
  });
  $("#activity").textContent = state.replay ? "Replay finished." : "Session finished and saved.";
}

// ---------------------------------------------------------------- rendering
function renderAll() { renderChamber(); renderTracker(); renderDebate(); }

function renderFrame() {
  const f = state.frame;
  const block = (title, items) => `<div><h3>${esc(title)}</h3><ul>${items.map((i) => `<li>${esc(i)}</li>`).join("")}</ul></div>`;
  $("#frame-body").innerHTML =
    block("Options", f.options) + block("Assumptions hidden in the question", f.embedded_assumptions) +
    block("Key questions", f.key_questions) + block("Missing information", f.information_gaps);
  $("#frame-details").hidden = false;
}

function renderEvidence() {
  $("#evidence-count").textContent = state.evidence.length ? `${state.evidence.length} items from web search` : "none";
  $("#evidence-body").innerHTML = state.evidence.length
    ? `<ul class="evidence-list">${state.evidence.map((e) => `<li><span class="cid">${esc(e.id)}</span> ${esc(e.statement)} ${e.sources.map((s) => `<a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${esc(s.title)}</a>`).join(", ")}</li>`).join("")}</ul>`
    : `<p class="muted small">${esc(state.researchNote || "No web research for this session.")}</p>`;
}

function latest(id) {
  const rounds = state.positions[id];
  if (!rounds) return null;
  return rounds[Math.max(...Object.keys(rounds).map(Number))];
}

function renderChamber() {
  $("#chamber").innerHTML = members.map((m) => `<div id="member-${esc(m.id)}"></div>`).join("");
  members.forEach((m) => renderMember(m.id));
}

function renderMember(id) {
  const slot = $(`#member-${CSS.escape(id)}`);
  if (!slot) return;
  const m = members.find((x) => x.id === id);
  const a = latest(id);
  const opening = state.positions[id]?.[0];
  const status = state.status[id] || { text: "" };
  const challengedIds = new Set(state.challenges.map((c) => c.target_claim_id));
  const initials = m.name.replace(/^The /, "").slice(0, 1);

  let body = `<p class="muted small">${esc(m.objective)}</p>`;
  if (a) {
    const moved = opening && a.round > 0 && (opening.stance !== a.stance || opening.confidence !== a.confidence)
      ? `<span class="moved">${opening.stance !== a.stance ? `was ${esc(STANCE_LABEL[opening.stance])} (${opening.confidence.toFixed(2)})` : `confidence was ${opening.confidence.toFixed(2)}`}</span>` : "";
    const withdrawn = (a.withdrawn_claim_ids || []).map((cid) => findClaim(id, cid)).filter(Boolean);
    const claimItem = (c, gone) => `<li class="claim${gone ? " withdrawn" : ""}${challengedIds.has(c.id) && !gone ? " challenged" : ""}" data-tip="${esc(c.basis)}">
        <span class="cid">${esc(c.id)}</span><span class="ctype">${esc(c.claim_type)}</span>${esc(c.statement)}
        ${c.amended_round ? `<span class="tag">amended</span>` : ""}${gone ? `<span class="tag">withdrawn</span>` : ""}${c.evidence_ids?.length ? `<span class="tag">${esc(c.evidence_ids.join(", "))}</span>` : ""}</li>`;
    const claims = [...a.claims.map((c) => claimItem(c, false)), ...withdrawn.map((c) => claimItem(c, true))];
    body = `
      <div class="stance-row"><span class="stance">${esc(STANCE_LABEL[a.stance])}</span>${moved}</div>
      <div class="confidence">confidence <span class="meter"><span style="width:${pct(a.confidence)}"></span></span> ${a.confidence.toFixed(2)}</div>
      <p class="thesis clamp" title="Click to expand">${esc(a.thesis)}</p>
      <details ${claims.length <= 3 ? "open" : ""}><summary>${a.claims.length} claims${withdrawn.length ? `, ${withdrawn.length} withdrawn` : ""}</summary><ul class="claims">${claims.join("")}</ul></details>
      ${a.revision_note && a.round > 0 ? `<p class="small clamp" title="Click to expand"><b>What changed:</b> ${esc(a.revision_note)}</p>` : ""}
      <p class="recommends clamp" title="Click to expand"><b>Recommends:</b> ${esc(a.recommendation)}</p>`;
  }
  slot.outerHTML = `<article id="member-${esc(id)}" class="card member" style="--member:${memberColor(id)}">
      <div class="member-head"><span class="avatar" aria-hidden="true">${esc(initials)}</span>
        <div><div class="member-name">${esc(m.name)}</div><div class="member-title">${esc(m.title)}</div></div></div>
      <div class="member-status${status.thinking ? " thinking" : ""}">${esc(status.text)}</div>
      ${body}
    </article>`;
}

function findClaim(agentId, claimId) {
  const rounds = state.positions[agentId] || {};
  for (const r of Object.keys(rounds).map(Number).sort((x, y) => y - x)) {
    const c = rounds[r].claims.find((x) => x.id === claimId);
    if (c) return c;
  }
  return null;
}

function renderTracker() {
  const W = 440, left = 96, right = 410, top = 34, row = 44;
  const H = top + members.length * row + 6;
  const x = (stance) => left + (STANCES.indexOf(stance) / (STANCES.length - 1)) * (right - left);
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Each member's stance, opening and latest">`;
  STANCES.forEach((s) => {
    svg += `<line class="tick" x1="${x(s)}" x2="${x(s)}" y1="${top - 6}" y2="${H - 6}" stroke-dasharray="0" opacity="0.5"/>`;
    svg += `<text class="axis-label" x="${x(s)}" y="${top - 14}" text-anchor="middle">${esc(STANCE_LABEL[s])}</text>`;
  });
  members.forEach((m, i) => {
    const y = top + i * row + row / 2;
    const color = memberColor(m.id);
    svg += `<line class="track" x1="${left}" x2="${right}" y1="${y}" y2="${y}"/>`;
    svg += `<text x="0" y="${y + 4}">${esc(m.name.replace(/^The /, ""))}</text>`;
    const opening = state.positions[m.id]?.[0];
    const now = latest(m.id);
    if (!opening) return;
    const tipText = `${m.name}: opening ${STANCE_LABEL[opening.stance]} (${opening.confidence.toFixed(2)})` +
      (now && now.round > 0 ? `; now ${STANCE_LABEL[now.stance]} (${now.confidence.toFixed(2)})` : "");
    if (now && now.round > 0 && now.stance !== opening.stance) {
      svg += `<line x1="${x(opening.stance)}" x2="${x(now.stance)}" y1="${y}" y2="${y}" stroke="${color}" stroke-width="2" opacity="0.6" stroke-linecap="round"/>`;
      svg += `<circle cx="${x(opening.stance)}" cy="${y}" r="6" fill="var(--surface)" stroke="${color}" stroke-width="2" data-tip="${esc(tipText)}"/>`;
    }
    const at = now ?? opening;
    svg += `<circle cx="${x(at.stance)}" cy="${y}" r="7" fill="${color}" stroke="var(--surface)" stroke-width="2" data-tip="${esc(tipText)}"/>`;
    svg += `<circle cx="${x(at.stance)}" cy="${y}" r="14" fill="transparent" data-tip="${esc(tipText)}"/>`;
  });
  svg += "</svg>";
  $("#tracker").innerHTML = svg;
  renderTrackerNotes();
}

// One plain-language line per member: unchanged, changed, or opening only.
function renderTrackerNotes() {
  const debated = members.some((m) => (latest(m.id)?.round ?? 0) > 0);
  $("#tracker-notes").innerHTML = members.map((m) => {
    const opening = state.positions[m.id]?.[0];
    if (!opening) return "";
    const now = latest(m.id);
    const conf = (a) => a.confidence.toFixed(2);
    let text;
    if (!now || now.round === 0) {
      text = `${STANCE_LABEL[opening.stance]} (${conf(opening)})` +
        (state.finished && !debated ? ", no debate in this session" : debated ? "" : ", opening statement");
    } else if (now.stance === opening.stance) {
      text = `${STANCE_LABEL[now.stance]}, <b>unchanged</b> by the debate (confidence ${conf(opening)} → ${conf(now)})`;
    } else {
      text = `<b>changed</b> from ${STANCE_LABEL[opening.stance]} (${conf(opening)}) to ${STANCE_LABEL[now.stance]} (${conf(now)})`;
    }
    return `<li style="--member:${memberColor(m.id)}"><span class="dot"></span><b>${esc(m.name.replace(/^The /, ""))}:</b> ${text}</li>`;
  }).join("");
}

function renderDebate() {
  const box = $("#debate");
  if (!state.challenges.length) {
    box.innerHTML = state.finished && state.rounds === 0
      ? `<p class="muted small">This session had no debate rounds.</p>`
      : `<p class="muted small">Challenges appear here once the members cross-examine each other.</p>`;
    return;
  }
  const rounds = [...new Set(state.challenges.map((c) => c.round))].sort();
  box.innerHTML = rounds.map((r) => `<div class="round-label">Round ${r}</div>` + state.challenges.filter((c) => c.round === r).map(renderExchange).join("")).join("");
}

function renderExchange(c) {
  const target = ownerOfClaim(c.target_claim_id) ?? c.target_agent;
  const r = state.responses[c.id];
  const reply = r
    ? `<div class="response clamp" title="Click to expand"><b>${esc(memberName(r.responder))} ${esc(RESPONSE_VERB[r.response] ?? r.response)}:</b> ${esc(r.reasoning)}</div>`
    : `<div class="pending">${state.finished ? "No reply." : "Awaiting reply…"}</div>`;
  return `<div class="exchange" style="--member:${memberColor(c.challenger)}">
      <div class="exchange-head"><span class="who"><span class="dot"></span>${esc(memberName(c.challenger))}</span>
        <span class="muted">challenges</span>
        <span class="who" style="--member:${memberColor(target)}"><span class="dot"></span>${esc(memberName(target))}</span>
        <span class="target" data-tip="${esc(findClaim(target, c.target_claim_id)?.statement ?? "")}">${esc(c.target_claim_id)}</span>
        <span class="kind">· ${esc(c.kind.replaceAll("_", " "))}</span>
        <span class="sev ${esc(c.severity)}">${esc(c.severity)}</span></div>
      <div class="argument clamp" title="Click to expand">${esc(c.argument)}</div>${reply}</div>`;
}

function renderVerdict() {
  const v = state.verdict;
  const list = (title, items) => items?.length ? `<div><h3>${esc(title)}</h3><ul>${items.map((i) => `<li>${esc(i)}</li>`).join("")}</ul></div>` : "";
  const risks = v.key_risks?.length
    ? `<div><h3>Key risks</h3><ul>${v.key_risks.map((r) => `<li><span class="sev ${esc(r.severity)}">${esc(r.severity)}</span> ${esc(r.risk)} <span class="muted">— ${esc(r.mitigation)}</span></li>`).join("")}</ul></div>` : "";
  const evals = (v.argument_evaluations || []).map((e) => `<div class="eval-card" style="--member:${memberColor(e.agent_id)}">
      <b>${esc(memberName(e.agent_id))}</b> <span class="muted">· ${esc(e.strength)} argument</span>
      <p class="small"><b>Best:</b> ${esc(e.best_point)}</p><p class="small muted"><b>Weakest:</b> ${esc(e.weakest_point)}</p></div>`).join("");
  const rulings = (v.claim_rulings || []).map((r) => `<span class="ruling ${esc(r.ruling)}" data-tip="${esc(r.reason)}"><b>${esc(r.claim_id)}</b> ${esc(r.ruling)}</span>`).join("");
  const el = $("#verdict");
  el.innerHTML = `
    <div class="verdict-head"><span class="eyebrow">The Judge rules</span>
      <span class="verdict-label ${esc(v.label)}">${esc(VERDICT_LABEL[v.label] ?? v.label)}</span>
      <span class="muted">confidence ${v.confidence.toFixed(2)}</span></div>
    <h2>${esc(v.recommendation)}</h2>
    <p>${esc(v.rationale)}</p>
    ${v.debate_summary ? `<p class="small"><b>What the debate changed:</b> ${esc(v.debate_summary)}</p>` : ""}
    ${evals ? `<div><h3 class="eyebrow">How each argument was weighed</h3><div class="evals">${evals}</div></div>` : ""}
    ${rulings ? `<div><h3 class="eyebrow">Claim rulings <span class="muted small">(hover for the reason)</span></h3><div class="rulings">${rulings}</div></div>` : ""}
    <div class="verdict-grid">${risks}${list("Next steps", v.next_steps)}${list("The verdict would change if", v.verdict_would_change_if)}${list("Unresolved disagreements", v.unresolved_disagreements)}${list("Trade-offs", v.trade_offs)}${list("Uncertainties", v.uncertainties)}</div>`;
  el.hidden = false;
}

function renderStats() {
  const d = state.done?.debate, m = state.done?.metrics;
  if (!d || !m) return;
  const items = [
    `${m.llm_calls} model calls`, `${(m.input_tokens + m.output_tokens).toLocaleString()} tokens`,
    `${m.wall_time_s.toFixed(0)} s`, `$${m.cost_usd.toFixed(4)}`,
    `${d.challenges} challenges`, `${d.concessions} conceded`, `${d.rebuttals} rebutted`, `${d.claims_withdrawn} claims withdrawn`, `${d.stance_changes} stance changes`,
  ];
  $("#session-stats").innerHTML = items.map((i) => `<span>${esc(i)}</span>`).join("");
}

// ---------------------------------------------------------------- evaluation tab
let evalsLoaded = false;
async function loadEvals() {
  const select = $("#eval-select");
  if (!evalsLoaded) {
    const names = await (await fetch("/api/evals")).json();
    select.innerHTML = names.map((n) => `<option>${esc(n)}</option>`).join("");
    select.onchange = () => renderEval(select.value);
    evalsLoaded = true;
    if (!names.length) {
      $("#eval-body").innerHTML = `<div class="card empty muted">No evaluations yet. Run <code>ai-council-eval run --name pilot</code> to create one.</div>`;
      return;
    }
  }
  if (select.value) renderEval(select.value);
}

const armColor = (arm) => `var(--s${ARMS.indexOf(arm) + 1})`;

async function renderEval(name) {
  const data = await (await fetch(`/api/evals/${encodeURIComponent(name)}`)).json();
  const s = data.summary;
  const arms = ARMS.filter((a) => s.arms[a]);
  const caveats = [];
  if (s.scenarios_reviewed < s.scenarios_total) caveats.push(`${s.scenarios_total - s.scenarios_reviewed} of ${s.scenarios_total} scenario checklists have not been reviewed by a person yet.`);
  const pairedN = Math.max(0, ...Object.values(s.paired_vs_baseline).flatMap((m) => Object.values(m).map((d) => d.n)));
  if (pairedN < 10) caveats.push(`Only ${pairedN} scenario${pairedN === 1 ? "" : "s"} graded so far: differences between systems are not conclusive yet.`);

  const quality = [
    ["risk_recall", "Risks and considerations covered", "share of the reference checklist (0–1)", 1, (v) => v.toFixed(2)],
    ["trap_detection", "Caught the planted flaw", "share of trap scenarios (0–1)", 1, (v) => v.toFixed(2)],
    ["reasoning_quality", "Reasoning quality", "grader score, 1–5", 5, (v) => v.toFixed(1)],
    ["decision_usefulness", "Usefulness to the decision-maker", "grader score, 1–5", 5, (v) => v.toFixed(1)],
  ];
  const cost = [
    ["calls_per_run", "Model calls per decision", "count", null, (v) => v.toFixed(0)],
    ["tokens_per_run", "Tokens per decision", "input + output", null, (v) => Math.round(v).toLocaleString()],
    ["seconds_per_run", "Time per decision", "seconds", null, (v) => v.toFixed(0)],
  ];
  const chart = ([key, title, sub, max, fmt]) => hbar(title, sub, arms.map((a) => ({ arm: a, value: s.arms[a][key] })), max, fmt);

  const metricRows = [
    ["Scenarios", "scenarios"], ["Failure rate", "failure_rate"], ["Risk recall", "risk_recall"], ["Trap detection", "trap_detection"],
    ["Acceptable verdict", "label_acceptable"], ["Reasoning (1–5)", "reasoning_quality"], ["Usefulness (1–5)", "decision_usefulness"],
    ["Facts flagged likely false", "facts_likely_false_rate"], ["Verdict consistency", "label_consistency"], ["Calls per run", "calls_per_run"],
    ["Tokens per run", "tokens_per_run"], ["Seconds per run", "seconds_per_run"], ["Cost per run (USD)", "cost_per_run_usd"],
    ["Decision length (words)", "decision_words"], ["Concession rate", "concession_rate"],
  ];
  const COUNTS = new Set(["scenarios", "calls_per_run", "tokens_per_run", "decision_words"]);
  const fmtCell = (v, key) => v == null ? "–" : typeof v === "number" ? (COUNTS.has(key) ? Math.round(v).toLocaleString() : key === "cost_per_run_usd" ? `$${v.toFixed(4)}` : v.toFixed(2)) : esc(v);
  const table = `<table><thead><tr><th>Metric</th>${arms.map((a) => `<th class="num">${esc(ARM_LABEL[a])}</th>`).join("")}</tr></thead><tbody>
    ${metricRows.map(([label, key]) => `<tr><td>${esc(label)}</td>${arms.map((a) => `<td class="num">${fmtCell(s.arms[a][key], key)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;

  const h2h = Object.entries(s.head_to_head).map(([pair, tally]) =>
    `<li>${esc(pair.replace(/\w+/g, (w) => ARM_LABEL[w] ?? w))}: ${Object.entries(tally).map(([k, v]) => `${esc(ARM_LABEL[k] ?? k)} ${v}`).join(", ")}</li>`).join("");

  const scenarioTable = `<table><thead><tr><th>Scenario</th>${arms.map((a) => `<th class="num">${esc(ARM_LABEL[a])}</th>`).join("")}</tr></thead><tbody>
    ${data.scenarios.map((sc) => `<tr><td>${esc(sc.question)}${sc.traps.length ? ` <span class="tag">trap: ${esc(sc.traps.join(", ").replaceAll("_", " "))}</span>` : ""}</td>
      ${arms.map((a) => { const g = sc.arms[a]; return `<td class="num">${g ? `${g.risk_recall.toFixed(2)}${g.trap_detected === true ? " ✓" : g.trap_detected === false ? " ✗" : ""}<br><span class="muted small">${esc(VERDICT_LABEL[g.label] ?? g.label ?? "")}</span>` : "–"}</td>`; }).join("")}</tr>`).join("")}
    </tbody></table>`;

  $("#eval-body").innerHTML = `
    ${caveats.length ? `<div class="caveat">${caveats.map(esc).join(" ")}</div>` : ""}
    <div class="legend">${arms.map((a) => `<span><i class="swatch" style="background:${armColor(a)}"></i>${esc(ARM_LABEL[a])}</span>`).join("")}</div>
    <h2 class="section-title">Decision quality</h2>
    <div class="multiples">${quality.map((q) => `<section class="card chart">${chart(q)}</section>`).join("")}</div>
    <h2 class="section-title">What it costs</h2>
    <div class="multiples">${cost.map((q) => `<section class="card chart">${chart(q)}</section>`).join("")}</div>
    ${h2h ? `<h2 class="section-title">Head to head (blind, asked in both orders)</h2><div class="card"><ul>${h2h}</ul></div>` : ""}
    <h2 class="section-title">Per scenario <span class="muted small">risk recall, ✓/✗ planted flaw caught, verdict</span></h2>
    <div class="card table-wrap">${scenarioTable}</div>
    <h2 class="section-title">All metrics</h2>
    <div class="card table-wrap">${table}</div>`;
}

function hbar(title, sub, rows, max, fmt) {
  const shown = rows.filter((r) => r.value != null);
  if (!shown.length) return `<h3>${esc(title)}</h3><p class="sub">${esc(sub)}</p><p class="muted small">Not graded yet.</p>`;
  const top = max ?? (Math.max(...shown.map((r) => r.value)) * 1.1 || 1);
  const bars = rows.map((r) => {
    const width = r.value == null ? 0 : Math.max(0, Math.min(100, (r.value / top) * 100));
    const value = r.value == null ? "–" : fmt(r.value);
    return `<div class="hrow" data-tip="${esc(`${ARM_LABEL[r.arm]}: ${value}`)}">
        <span class="hlabel">${esc(ARM_LABEL[r.arm])}</span>
        <span class="htrack"><span class="hbar" style="width:${width}%;background:${armColor(r.arm)}"></span><span class="hval" style="left:${width}%">${esc(value)}</span></span>
      </div>`;
  }).join("");
  return `<h3>${esc(title)}</h3><p class="sub">${esc(sub)}</p><div class="hbars" role="img" aria-label="${esc(title)}">${bars}</div>`;
}

// ---------------------------------------------------------------- boot
loadStatus().then(() => { renderChamber(); });
loadSaved();

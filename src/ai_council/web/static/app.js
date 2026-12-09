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
  return {
    question: "", replay: null, rounds: null, frame: null, evidence: [], facts: [], numbers: null, researchNote: null, positions: {}, challenges: [], responses: {}, verdict: null, done: null, status: {}, step: null, finished: false,
    // progress: research finished, challengers heard per round, last closed round, round being revised, timing
    researched: false, crossed: {}, closed: -1, revising: 0, startedAt: null, endedAt: null, failed: false,
  };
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

// The progress bar sticks just below the top bar, whatever height the top bar wraps to.
const setTopbarHeight = () => document.documentElement.style.setProperty("--topbar-h", `${$(".topbar").offsetHeight}px`);
setTopbarHeight();
addEventListener("resize", setTopbarHeight);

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
    if (!state.finished) { showError("Lost the connection to the server."); stopProgress(true); }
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
      state.startedAt = Date.now();
      clearInterval(ticker);
      ticker = setInterval(renderProgress, 1000);
      members.forEach((m) => (state.status[m.id] = { text: "Waiting for the question to be framed", thinking: false }));
      $("#session").hidden = false;
      $("#session-kind").textContent = state.replay ? `Replay · ${(ev.models || []).join(", ")}` : `Live session · ${(ev.models || []).join(", ")}`;
      $("#session-title").textContent = ev.question;
      $("#frame-statement").textContent = "";
      $("#frame-details").hidden = true;
      $("#verdict").hidden = true;
      $("#numbers").hidden = true;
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
      state.researched = true;
      renderEvidence();
      setStep("opening", "Members are writing their opening statements independently…");
      members.forEach((m) => (state.status[m.id] = { text: "Writing opening statement", thinking: true }));
      renderChamber();
      break;
    case "numbers":
      state.numbers = ev.numbers;
      for (const f of ev.facts || []) if (!state.facts.some((x) => x.id === f.id)) state.facts.push(f);
      renderNumbers();
      renderEvidence();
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
      state.closed = ev.round;
      if (ev.round < (state.rounds ?? 1)) {
        setStep("cross", "Members are cross-examining each other's claims…");
        members.forEach((m) => (state.status[m.id] = { text: "Cross-examining", thinking: true }));
        renderChamber();
      } else {
        setStep("judge", "The Judge is weighing the arguments and evidence…");
      }
      break;
    case "challenges":
      state.challenges.push(...ev.challenges);
      (state.crossed[state.closed + 1] ||= new Set()).add(ev.challenger ?? `unnamed-${state.challenges.length}`);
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
      state.revising = state.closed + 1;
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
      stopProgress(false);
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
      stopProgress(true);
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
  renderProgress();
}

// ---------------------------------------------------------------- progress bar
// One step is one model request: framing, research, each opening statement, each
// cross-examination, each revision, and the ruling. Debate steps drop out of the
// total when the debate is off or ends early.
let ticker = null;
const clock = (ms) => { const s = Math.max(0, Math.floor(ms / 1000)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };

function stopProgress(failed) {
  state.finished = true;
  state.failed = failed;
  state.endedAt = Date.now();
  clearInterval(ticker);
  renderProgress();
}

function progress() {
  const n = members.length || 1;
  const judging = state.step === "judge" || !!state.verdict;
  const count = (round) => members.filter((m) => state.positions[m.id]?.[round]).length;
  const opened = state.closed >= 0 ? n : count(0);
  let done = (state.frame ? 1 : 0) + (state.researched ? 1 : 0) + opened + (state.verdict ? 1 : 0);
  let total = 3 + n;
  let label = !state.frame ? "Framing the decision"
    : !state.researched ? "Gathering evidence"
    : state.closed < 0 ? `Opening statements · ${opened} of ${n} given`
    : state.verdict ? "The Judge has ruled"
    : "The Judge is weighing the arguments and evidence";
  for (let r = 1; r <= (state.rounds ?? 1); r++) {
    if (judging && r > state.closed) break; // the debate stopped before this round
    const revised = state.closed >= r ? n : count(r);
    const crossed = revised || state.revising >= r ? n : Math.min(n, state.crossed[r]?.size ?? 0);
    done += crossed + revised;
    total += 2 * n;
    if (!judging && state.closed === r - 1) {
      label = state.revising >= r || crossed === n ? `Answering challenges · ${revised} of ${n} done` : `Cross-examination · ${crossed} of ${n} done`;
    }
  }
  if (state.failed) label = "Session stopped";
  else if (state.finished) label = state.replay ? "Replay finished" : "Finished";
  return { done: Math.min(done, total), total, label };
}

function renderProgress() {
  const box = $("#progress");
  if (!state.startedAt) return;
  const { done, total, label } = progress();
  const share = state.finished && !state.failed ? 100 : Math.round((done / total) * 100);
  const elapsed = clock((state.endedAt ?? Date.now()) - state.startedAt);
  box.classList.toggle("running", !state.finished);
  box.classList.toggle("ended", state.finished);
  box.classList.toggle("failed", state.failed);
  $("#progress-label").textContent = label;
  $("#progress-meta").textContent = state.finished && !state.failed
    ? `${total} steps in ${elapsed}`
    : `${done} of ${total} steps · ${elapsed}`;
  $("#progress-fill").style.width = `${share}%`;
  const track = $("#progress-track");
  track.setAttribute("aria-valuenow", String(share));
  track.setAttribute("aria-valuetext", `${label}, ${done} of ${total} steps`);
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
  const web = state.evidence, computed = state.facts;
  const parts = [web.length ? `${web.length} from web search` : "", computed.length ? `${computed.length} computed` : ""].filter(Boolean);
  $("#evidence-count").textContent = parts.join(", ") || "none";
  const item = (e) => `<li><span class="cid">${esc(e.id)}</span> ${e.computed ? `<span class="tag">computed</span> ` : ""}${esc(e.statement)} ${e.computed ? "" : e.sources.map((s) => `<a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${esc(s.title)}</a>`).join(", ")}</li>`;
  $("#evidence-body").innerHTML =
    (web.length ? "" : `<p class="muted small">${esc(state.researchNote || "No web research for this session.")}</p>`) +
    (web.length || computed.length ? `<ul class="evidence-list">${[...web, ...computed].map(item).join("")}</ul>` : "");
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

// ---- claim, challenge and evidence ids, shown as hover markers instead of raw text
const ID = "(?:CH\\d+-[A-Z]{2,4}-\\d+|[A-Z]{2,4}-\\d+|[EN]-\\d+)";
const ID_GROUP_SRC = `\\s?\\(\\s*${ID}(?:\\s*(?:,|;|/|–|—|-|and|to)\\s*${ID})*\\s*\\)`;
const ID_ONE = new RegExp(`\\b${ID}\\b`, "g");
// One pass: a parenthesised list of ids, or else a single id (the list is tried first).
const ID_ANY = new RegExp(`(${ID_GROUP_SRC})|\\b${ID}\\b`, "g");

function describeRef(id) {
  if (id.startsWith("CH")) {
    const c = state.challenges.find((x) => x.id === id);
    return c ? `${memberName(c.challenger)} challenged ${memberName(ownerOfClaim(c.target_claim_id) ?? c.target_agent)}: ${c.argument}` : id;
  }
  if (/^E-\d+$/.test(id)) return state.evidence.find((e) => e.id === id)?.statement ?? id;
  if (/^N-\d+$/.test(id)) return state.facts.find((e) => e.id === id)?.statement ?? id;
  const owner = ownerOfClaim(id);
  const claim = owner && findClaim(owner, id);
  return claim ? `${memberName(owner)}: ${claim.statement}` : id;
}

const shorten = (s, n = 220) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

// Escape model text, then turn id lists like "(OPT-2, CH1-SKE-1)" into one small ⓘ marker
// and any remaining single ids into quiet chips; hovering either shows what they refer to.
function humanize(text) {
  return esc(text ?? "").replace(ID_ANY, (match, group) => {
    if (group) {
      const ids = [...new Set(group.match(ID_ONE) || [])];
      const tip = ids.map((id) => `${id} · ${shorten(describeRef(id), 160)}`).join("\n");
      return `<span class="refs" data-tip="${esc(tip)}" aria-label="sources">ⓘ</span>`;
    }
    return `<span class="ref" data-tip="${esc(shorten(describeRef(match)))}">${match}</span>`;
  });
}

function firstSentences(text, n) {
  const parts = (text || "").match(/[^.!?]+[.!?]+["”’)]?(\s|$)/g) || [text || ""];
  return parts.slice(0, n).join("").trim();
}

const RULING_LABEL = { decisive: "Decisive", accepted: "Accepted", discounted: "Discounted", rejected: "Rejected" };
const STRENGTH_LABEL = { strong: "Strong", moderate: "Moderate", weak: "Weak" };
const fold = (title, hint, body) => body
  ? `<details class="fold"><summary><span class="fold-title">${esc(title)}</span><span class="fold-hint">${esc(hint)}</span></summary><div class="fold-body">${body}</div></details>`
  : "";
// Models sometimes number or bullet their own list items ("1. …", ". …", "- …"); the list does that.
const cleanItem = (s) => String(s ?? "").replace(/^\s*(?:\(?\d+[.)]|[.\-•*–])\s*/, "");
const listOf = (items, ordered = false) => items?.length
  ? `<${ordered ? "ol" : "ul"} class="plain-list">${items.map((i) => `<li>${humanize(cleanItem(i))}</li>`).join("")}</${ordered ? "ol" : "ul"}>` : "";
const who = (id) => `<span class="who" style="--member:${memberColor(id)}"><span class="dot"></span>${esc(memberName(id).replace(/^The /, ""))}</span>`;

function renderVerdict() {
  const v = state.verdict;
  const summary = v.plain_summary || firstSentences(v.rationale, 2);
  const confidence = `${Math.round(v.confidence * 100)}% confident`;

  const risks = v.key_risks || [];
  const riskRows = (rs) => rs.map((r) => `<tr><td>${humanize(r.risk)}</td><td><span class="sev ${esc(r.severity)}">${esc(r.severity)}</span></td><td>${humanize(r.mitigation)}</td></tr>`).join("");
  const riskTable = (rs) => rs.length ? `<div class="table-wrap"><table class="vtable"><thead><tr><th>Risk</th><th>Severity</th><th>How to reduce it</th></tr></thead><tbody>${riskRows(rs)}</tbody></table></div>` : "";

  const weighed = (v.argument_evaluations || []).length
    ? `<div class="table-wrap"><table class="vtable"><thead><tr><th>Member</th><th>Argument</th><th>Strongest point</th><th>Weakest point</th></tr></thead><tbody>${
        v.argument_evaluations.map((e) => `<tr><td>${who(e.agent_id)}</td><td><span class="pill ${esc(e.strength)}">${esc(STRENGTH_LABEL[e.strength] ?? e.strength)}</span></td><td>${humanize(e.best_point)}</td><td>${humanize(e.weakest_point)}</td></tr>`).join("")
      }</tbody></table></div>` : "";

  const changed = state.challenges.length ? debateChangeTable() + (v.debate_summary ? `<p class="judge-note"><b>The Judge's view:</b> ${humanize(v.debate_summary)}</p>` : "") : "";

  const rulings = (v.claim_rulings || []).length
    ? `<div class="table-wrap"><table class="vtable"><thead><tr><th>Claim</th><th>From</th><th>Ruling</th><th>Why</th></tr></thead><tbody>${
        v.claim_rulings.map((r) => {
          const owner = ownerOfClaim(r.claim_id);
          const claim = owner && findClaim(owner, r.claim_id);
          const text = claim ? claim.statement : r.claim_id;
          return `<tr><td data-tip="${esc(text)}">${esc(shorten(text, 140))}</td><td>${owner ? who(owner) : ""}</td><td><span class="pill ${esc(r.ruling)}">${esc(RULING_LABEL[r.ruling] ?? r.ruling)}</span></td><td>${humanize(r.reason)}</td></tr>`;
        }).join("")
      }</tbody></table></div>` : "";

  const more = [
    ["The verdict would change if", v.verdict_would_change_if],
    ["Unresolved disagreements", v.unresolved_disagreements],
    ["Trade-offs", v.trade_offs],
    ["Uncertainties", v.uncertainties],
  ].filter(([, items]) => items?.length).map(([title, items]) => `<h4>${esc(title)}</h4>${listOf(items)}`).join("")
    + (risks.length > 3 ? `<h4>All risks</h4>${riskTable(risks)}` : "");

  const el = $("#verdict");
  el.innerHTML = `
    <div class="verdict-head"><span class="eyebrow">The Judge rules</span>
      <span class="verdict-label ${esc(v.label)}">${esc(VERDICT_LABEL[v.label] ?? v.label)}</span>
      <span class="muted">${esc(confidence)}</span></div>
    <h2>${humanize(v.recommendation)}</h2>
    <p class="verdict-summary">${humanize(summary)}</p>
    <div class="verdict-columns">
      ${v.next_steps?.length ? `<section><h3>Next steps</h3>${listOf(v.next_steps.slice(0, 5), true)}</section>` : ""}
      ${risks.length ? `<section><h3>Main risks</h3>${riskTable(risks.slice(0, 3))}</section>` : ""}
    </div>
    <div class="folds">
      ${fold("Why the Judge decided this", "the full reasoning", `<p>${humanize(v.rationale)}</p>`)}
      ${fold("How each member's argument was weighed", "strongest and weakest points", weighed)}
      ${fold("What the debate changed", "stances, concessions, withdrawn claims", changed)}
      ${fold("Rulings on individual claims", `${(v.claim_rulings || []).length} claims`, rulings)}
      ${fold("More details", "what would change the verdict, trade-offs, uncertainties", more)}
    </div>
    <p class="small muted">Hover <span class="refs">ⓘ</span> or a grey tag like <span class="ref">OPT-2</span> to see the claim it refers to.</p>`;
  el.hidden = false;
}

// Per-member summary of the debate, from the record rather than the Judge's prose.
function debateChangeTable() {
  const rows = members.map((m) => {
    const opening = state.positions[m.id]?.[0];
    const now = latest(m.id);
    if (!opening || !now) return "";
    const against = state.challenges.filter((c) => (ownerOfClaim(c.target_claim_id) ?? c.target_agent) === m.id);
    const replies = against.map((c) => state.responses[c.id]?.response);
    const count = (kind) => replies.filter((r) => r === kind).length;
    const stance = opening.stance === now.stance
      ? `${STANCE_LABEL[now.stance]} <span class="muted">(unchanged)</span>`
      : `${STANCE_LABEL[opening.stance]} → <b>${STANCE_LABEL[now.stance]}</b>`;
    const withdrawn = (now.withdrawn_claim_ids || []).map((id) => findClaim(m.id, id)?.statement || id);
    const replied = against.length
      ? [count("concede") && `${count("concede")} conceded`, count("partially_concede") && `${count("partially_concede")} partly conceded`, count("rebut") && `${count("rebut")} rebutted`].filter(Boolean).join(", ") || "no reply"
      : "not challenged";
    return `<tr><td>${who(m.id)}</td><td>${stance}</td><td>${opening.confidence.toFixed(2)} → ${now.confidence.toFixed(2)}</td><td>${against.length ? `${against.length}: ${esc(replied)}` : esc(replied)}</td>
      <td>${withdrawn.length ? `<span data-tip="${esc(withdrawn.join("\n"))}">${withdrawn.length}</span>` : "0"}</td></tr>`;
  }).join("");
  return `<div class="table-wrap"><table class="vtable"><thead><tr><th>Member</th><th>Stance</th><th>Confidence</th><th>Challenges received</th><th>Claims withdrawn</th></tr></thead><tbody>${rows}</tbody></table></div>`;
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


// ---------------------------------------------------------------- the numbers (statistical tools)
// Short, readable numbers, matching the server's wording: 1.25M, 48.3k, 950, 3.2, 0.031.
function fmtNum(x, unit = "") {
  if (x == null || !isFinite(x)) return "n/a";
  const a = Math.abs(x);
  let s;
  if (a >= 1e9) s = `${(x / 1e9).toFixed(2)}B`;
  else if (a >= 1e6) s = `${(x / 1e6).toFixed(2)}M`;
  else if (a >= 1e4) s = `${(x / 1e3).toFixed(1)}k`;
  else if (a >= 100) s = Math.round(x).toLocaleString("en-US");
  else if (a >= 1 || a === 0) s = String(Number(x.toFixed(2)));
  else s = String(Number(x.toPrecision(3)));
  const u = (unit || "").trim();
  if (!u || ["fraction", "ratio", "share", "proportion", "rate"].includes(u.toLowerCase())) return s;
  if (u === "USD" || u === "$") return s.startsWith("-") ? `-$${s.slice(1)}` : `$${s}`;
  return `${s} ${u}`;
}
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);
const pct0 = (x) => `${Math.round(x * 100)}%`;
const unitOf = (m, name) => m.variables.find((v) => v.name === name)?.unit || "";

function renderNumbers() {
  const n = state.numbers, box = $("#numbers");
  if (!n) { box.hidden = true; return; }
  box.hidden = false;
  const m = n.model;
  const head = `<div class="numbers-head"><h2 class="card-title">The numbers</h2>
    <span class="muted small">Worked out by code from the members' own estimates, not by an AI model. The same inputs always give the same results.</span></div>`;
  if (!m && !n.data_checks.length) {
    box.innerHTML = head + `<p class="muted small">Nothing to calculate for this question: ${esc(n.note || "no numbers were given")}.</p>`;
    return;
  }
  let html = head;
  if (m) {
    const rounds = n.rounds || [];
    const last = rounds[rounds.length - 1];
    html += `<p class="model-line"><b>${esc(cap(m.outcome))}</b> <span class="muted">=</span> <code>${esc(m.formula)}</code>
      <span class="muted small">· it pays off at ${esc(fmtNum(m.threshold, m.unit))} or more</span></p>`;
    if (!last) {
      html += `<p class="muted small">Waiting for the members' estimates…</p>`;
    } else {
      html += `<div class="numbers-grid">
          <div>${chanceBlock(rounds, m)}${histogramSvg(last, m)}</div>
          <div>${memberChances(rounds)}</div>
        </div>
        <h3 class="numbers-h">What moves the outcome most</h3>
        <p class="sub">Each input is moved from the lowest to the highest value any member gave, with the others at their middle values. Long bars are the numbers worth arguing about, or measuring.</p>
        ${tornadoSvg(last, m)}
        <div class="folds">${fold("Each member's estimates", "low / likely / high for every input", estimatesTable(m))}</div>`;
    }
  }
  if (n.data_checks.length) {
    html += `<h3 class="numbers-h">Can the data be trusted?</h3><p class="sub">Numbers you gave that came from a sample, checked with standard statistics.</p>${dataChecksTable(n.data_checks)}`;
  }
  box.innerHTML = html;
}

function chanceBlock(rounds, m) {
  const last = rounds[rounds.length - 1], first = rounds[0];
  const now = last.combined.chance_meets_threshold;
  const was = rounds.length > 1 ? ` <span class="muted small">(${pct0(first.combined.chance_meets_threshold)} before the debate)</span>` : "";
  return `<div class="chance"><span class="chance-value">${pct0(now)}</span>
      <span class="chance-label">chance it pays off${was}<br><span class="muted small">share of ${last.combined.scenarios.toLocaleString("en-US")} simulated scenarios where ${esc(m.outcome)} reaches ${esc(fmtNum(m.threshold, m.unit))}</span></span></div>`;
}

function histogramSvg(r, m) {
  const { edges, counts } = r.histogram;
  if (!counts.length) return "";
  const W = 460, H = 150, padL = 8, padR = 8, top = 10, base = 112;
  const lo = edges[0], hi = edges[edges.length - 1], span = hi - lo || 1;
  const x = (v) => padL + ((v - lo) / span) * (W - padL - padR);
  const maxC = Math.max(...counts) || 1;
  const bw = (W - padL - padR) / counts.length;
  let svg = `<svg class="hist" viewBox="0 0 ${W} ${H}" role="img" aria-label="Spread of simulated outcomes">`;
  counts.forEach((c, i) => {
    const mid = (edges[i] + edges[i + 1]) / 2, h = (c / maxC) * (base - top);
    const ok = mid >= m.threshold;
    svg += `<rect x="${padL + i * bw + 1}" y="${base - h}" width="${Math.max(1, bw - 2)}" height="${h}" rx="2" class="${ok ? "bin-ok" : "bin-bad"}"><title>${esc(fmtNum(edges[i], m.unit))} to ${esc(fmtNum(edges[i + 1], m.unit))}: ${c.toLocaleString("en-US")} scenarios</title></rect>`;
  });
  svg += `<line x1="${padL}" x2="${W - padR}" y1="${base}" y2="${base}" class="axis-line"/>`;
  if (m.threshold >= lo && m.threshold <= hi) {
    const tx = x(m.threshold);
    svg += `<line x1="${tx}" x2="${tx}" y1="${top - 4}" y2="${base + 4}" class="threshold"/>`;
  }
  const c = r.combined;
  const tick = (v, label, anchor) => `<text x="${x(Math.min(hi, Math.max(lo, v)))}" y="${base + 16}" text-anchor="${anchor}" class="axis-label">${esc(label)}</text>`;
  svg += tick(c.p10, fmtNum(c.p10, m.unit), "middle") + tick(c.p50, `median ${fmtNum(c.p50, m.unit)}`, "middle") + tick(c.p90, fmtNum(c.p90, m.unit), "middle");
  svg += `<text x="${W / 2}" y="${base + 34}" text-anchor="middle" class="axis-note">middle 80% of outcomes: ${esc(fmtNum(c.p10, m.unit))} to ${esc(fmtNum(c.p90, m.unit))} · green: pays off · line: ${esc(fmtNum(m.threshold, m.unit))}</text>`;
  return svg + "</svg>";
}

function memberChances(rounds) {
  const last = rounds[rounds.length - 1], first = rounds[0];
  const before = Object.fromEntries((rounds.length > 1 ? first.members : []).map((x) => [x.agent_id, x.distribution.chance_meets_threshold]));
  const rows = last.members.map((x) => {
    const v = x.distribution.chance_meets_threshold;
    const was = x.agent_id in before && Math.round(before[x.agent_id] * 100) !== Math.round(v * 100) ? ` <span class="muted">(was ${pct0(before[x.agent_id])})</span>` : "";
    const own = x.own_variables.length ? `own numbers for ${x.own_variables.join(", ")}` : "used the neutral ranges";
    return `<div class="hrow" data-tip="${esc(`${memberName(x.agent_id)}: ${own}. Median ${fmtNum(x.distribution.p50, state.numbers.model.unit)}.`)}">
        <span class="hlabel">${esc(memberName(x.agent_id).replace(/^The /, ""))}</span>
        <span class="htrack"><span class="hbar" style="width:${v * 100}%;background:${memberColor(x.agent_id)}"></span><span class="hval" style="left:${v * 100}%">${pct0(v)}${was}</span></span>
      </div>`;
  }).join("");
  return `<h3 class="numbers-h">Chance it pays off, by member</h3>
    <p class="sub">The same simulation run on each member's own estimates. A wide gap means they disagree about the numbers, not just the conclusion.</p>
    <div class="hbars">${rows}</div>`;
}

function tornadoSvg(r, m) {
  const drivers = r.drivers.slice(0, 6);
  if (!drivers.length) return "";
  const W = 640, left = 160, right = 130, rowH = 34, top = 8;
  const H = top + drivers.length * rowH + 10;
  const vals = drivers.flatMap((d) => [d.outcome_at_low, d.outcome_at_high]).concat([m.threshold]);
  const lo = Math.min(...vals), hi = Math.max(...vals), span = hi - lo || 1;
  const x = (v) => left + ((v - lo) / span) * (W - left - right);
  let svg = `<svg class="tornado" viewBox="0 0 ${W} ${H}" role="img" aria-label="Which inputs move the outcome most">`;
  drivers.forEach((d, i) => {
    const y = top + i * rowH, unit = unitOf(m, d.variable);
    const a = x(Math.min(d.outcome_at_low, d.outcome_at_high)), b = x(Math.max(d.outcome_at_low, d.outcome_at_high));
    const tipText = `${d.variable} at ${fmtNum(d.low, unit)} gives ${fmtNum(d.outcome_at_low, m.unit)}; at ${fmtNum(d.high, unit)} it gives ${fmtNum(d.outcome_at_high, m.unit)}.`;
    svg += `<text x="${left - 10}" y="${y + 13}" text-anchor="end" class="t-name">${esc(d.variable)}</text>`;
    const short = ["USD", "$"].includes(unit) ? unit : "";  // longer units live in the estimates table
    svg += `<text x="${left - 10}" y="${y + 26}" text-anchor="end" class="axis-label">${esc(fmtNum(d.low, short))} to ${esc(fmtNum(d.high, short))}</text>`;
    svg += `<rect x="${a}" y="${y + 4}" width="${Math.max(2, b - a)}" height="18" rx="3" class="t-bar"><title>${esc(tipText)}</title></rect>`;
    const be = d.break_even != null ? `break-even at ${fmtNum(d.break_even, short)}` : "";
    svg += `<text x="${W - right + 8}" y="${y + 17}" class="axis-label">${esc(be)}</text>`;
  });
  const tx = x(m.threshold);
  svg += `<line x1="${tx}" x2="${tx}" y1="${top - 4}" y2="${H - 6}" class="threshold"/>`;
  return svg + "</svg>";
}

function estimatesTable(m) {
  const triple = (e) => `${fmtNum(e.low)} / ${fmtNum(e.likely)} / ${fmtNum(e.high)}`;
  const head = `<tr><th>Input</th><th>Neutral range</th>${members.map((x) => `<th>${who(x.id)}</th>`).join("")}</tr>`;
  const rows = m.variables.map((v) => {
    const cells = members.map((x) => {
      const now = latest(x.id)?.estimates?.find((e) => e.variable === v.name);
      const opening = state.positions[x.id]?.[0]?.estimates?.find((e) => e.variable === v.name);
      if (!now) return `<td class="muted">neutral</td>`;
      const changed = opening && triple(opening) !== triple(now) ? `<br><span class="muted small">was ${esc(triple(opening))}</span>` : "";
      return `<td data-tip="${esc(now.basis)}">${esc(triple(now))}${changed}</td>`;
    }).join("");
    return `<tr><td data-tip="${esc(v.description)}"><code>${esc(v.name)}</code><br><span class="muted small">${esc(v.unit)}</span></td><td>${esc(triple(v))}</td>${cells}</tr>`;
  }).join("");
  return `<div class="table-wrap"><table class="vtable">${head}${rows}</table></div><p class="small muted">Hover a cell for the member's reasoning. "Neutral" means the member gave no number and the neutral range was used.</p>`;
}

function dataChecksTable(checks) {
  const rows = checks.map((c) => {
    const ab = c.kind === "ab_test";
    const observed = ab
      ? `A ${pct1(c.rate_a)} (n=${c.n_a.toLocaleString("en-US")})<br>B ${pct1(c.rate_b)} (n=${c.n_b.toLocaleString("en-US")})`
      : `${pct1(c.rate_a)} of ${c.n_a.toLocaleString("en-US")}`;
    const range = ab ? `${signed(c.ci_low)} to ${signed(c.ci_high)} points` : `${pct1(c.ci_low)} to ${pct1(c.ci_high)}`;
    const says = ab
      ? `<span class="pill ${c.p_value < 0.05 ? "pill-good" : "pill-warn"}">${c.p_value < 0.05 ? "significant" : "not significant"}</span> p = ${c.p_value.toFixed(3)}${c.n_needed ? `<br><span class="muted small">~${c.n_needed.toLocaleString("en-US")} per group needed to detect this difference</span>` : ""}`
      : `±${Math.round(((c.ci_high - c.ci_low) / 2) * 100)} points${c.n_needed && (c.ci_high - c.ci_low) / 2 > 0.05 ? `<br><span class="muted small">~${c.n_needed.toLocaleString("en-US")} responses needed for ±5</span>` : ""}`;
    return `<tr data-tip="${esc(c.summary)}"><td><span class="cid">${esc(c.fact_id)}</span> ${esc(c.label)}</td><td>${observed}</td><td>${range}</td><td>${says}</td></tr>`;
  }).join("");
  return `<div class="table-wrap"><table class="vtable"><tr><th>What</th><th>Observed</th><th>95% range${checks.some((c) => c.kind === "ab_test") ? " (B minus A for A/B tests)" : ""}</th><th>What it says</th></tr>${rows}</table></div>`;
}
const pct1 = (x) => `${(x * 100).toFixed(x * 100 < 10 ? 1 : 0)}%`;
const signed = (x) => `${x >= 0 ? "+" : ""}${(x * 100).toFixed(2)}`;

// ---------------------------------------------------------------- boot
loadStatus().then(() => { renderChamber(); });
loadSaved();

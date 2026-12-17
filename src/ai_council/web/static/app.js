// AI Council interface: one event stream drives everything, live or replayed.

const $ = (sel, el = document) => el.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x) => `${Math.round((x ?? 0) * 100)}%`;

const STANCES = ["oppose", "lean_oppose", "conditional", "lean_support", "support"];
const STANCE_LABEL = { oppose: "Oppose", lean_oppose: "Lean oppose", conditional: "Conditional", lean_support: "Lean support", support: "Support" };
const VERDICT_LABEL = { go: "GO", conditional_go: "CONDITIONAL GO", no_go: "NO GO", insufficient_information: "NEED MORE INFORMATION" };
const RESPONSE_VERB = { concede: "concedes", partially_concede: "partially concedes", rebut: "rebuts" };

let members = [];
let stream = null;
let state = fresh();

function fresh() {
  return {
    question: "", replay: null, rounds: null, frame: null, evidence: [], facts: [], numbers: null, researchNote: null, positions: {}, challenges: [], responses: {}, verdict: null, done: null, status: {}, step: null, finished: false,
    // progress: research finished, challengers heard per round, last closed round, round being revised, timing
    researched: false, crossed: {}, closed: -1, revising: 0, startedAt: null, endedAt: null, failed: false,
    compare: null, // the live grading against a single AI, when the session has one
    memberModels: {}, // member id -> AI model(s) it actually used, in order
    plannedModels: {}, // member id -> its own model (with Mix AI models); differs if that one failed
    absent: {}, // member id -> the last step it missed because its AI model failed
  };
}

// "z-ai/glm-5.3:free" -> "glm-5.3"
const shortModel = (id) => String(id || "").replace(/^~/, "").replace(/^[^/]*\//, "").replace(/:free$/, "");
const MISSED = {
  opening: "Could not take part: its AI model failed",
  cross_examine: "Raised no challenges: its AI model failed",
  reply: "Could not reply: its AI model failed. Earlier position kept",
};
const sitsOut = (id) => state.absent[id]?.step === "opening";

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
    $("#hero").hidden = tab.dataset.tab !== "council";
    if (tab.dataset.tab === "evaluation") renderEvaluation();
  })
);

// ---------------------------------------------------------------- expandable text
document.addEventListener("click", (e) => {
  const el = e.target.closest(".clamp, .clamp-2, .clamp-3");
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

function showKeys(open, focus = true) {
  // The key box lives in the Council tab: the Evaluation tab needs no key.
  if (open && $("#tab-council").hidden) document.querySelector('[data-tab="council"]').click();
  $("#keys-card").hidden = !open;
  $("#keys-toggle").setAttribute("aria-expanded", String(open));
  if (open && focus) $("#key-input").focus();
}
$("#keys-toggle").addEventListener("click", () => showKeys($("#keys-card").hidden || $("#tab-council").hidden));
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
    mixPlan = { plan: s.mix_plan || {}, main: s.main_model, can: s.can_mix !== false };
    budget.left = s.free_requests_left ?? null;
    budget.resetAt = s.requests_reset_at;
    showMixPlan();
    const chip = $("#status-chip");
    chip.classList.add("clickable");
    if (!s.model) {
      chip.textContent = "No API key: replay only";
      chip.title = "Click to add a free key";
      $("#convene").disabled = true;
      $("#budget-note").textContent = "Add a free OpenRouter key (API keys, top right) to run live sessions.";
      if (!loadStatus.prompted) { showKeys(true, false); loadStatus.prompted = true; }
    } else {
      const left = s.free_requests_left != null ? ` · ${s.free_requests_left} free requests left today` : "";
      chip.textContent = `${s.provider} · ${s.model}${left}`;
      chip.title = s.research_model ? `Research: ${s.research_model}` : "";
      $("#convene").disabled = s.busy;
      showBudget();
    }
  } catch {
    $("#status-chip").textContent = "Server unreachable";
  }
}

// Which AI model each member will run on, shown under the form.
let mixPlan = { plan: {}, main: null, can: true };
function showMixPlan() {
  const box = $("#mix-models");
  box.disabled = !mixPlan.can;
  $("#mix-label").title = mixPlan.can
    ? "Each member runs on a different free AI model, so they don't all share one model's blind spots. The Judge stays on the main model."
    : "Needs an OpenRouter key: the other AI providers here offer one model.";
  const main = shortModel(mixPlan.main);
  const mixed = mixPlan.can && box.checked;
  const chip = (name, title, model, color) => `<span class="roster-chip" style="--member:${color}" title="${esc(title)}">
      <span class="dot"></span><b>${esc(name)}</b><span class="roster-model">${esc(model)}</span></span>`;
  const chips = members.map((m) => chip(m.name.replace(/^The /, ""), m.title, shortModel(mixed ? mixPlan.plan[m.id] || mixPlan.main : mixPlan.main), memberColor(m.id)));
  chips.push(chip("Judge", "Weighs the claims that held up and gives the verdict", main, "var(--ink-2)"));
  $("#mix-plan").innerHTML = `<span class="roster-label">On the council</span>${chips.join("")}`
    + (mixed ? "" : `<span class="roster-note muted small">Every member and the Judge run on ${esc(main)}.</span>`);
}
$("#mix-models").addEventListener("change", showMixPlan);

// How many requests the session on the form will use, at most.
// Requests a session can use: the council's, plus the grading (single AI asked 3 times, the
// checklist, the Judge's ruling before the debate, 3 grades and the head-to-head).
function showBudget() {
  const debate = Number($("#rounds").value) > 0;
  const council = debate ? 14 : 6;
  const extra = $("#compare-ai").checked ? (debate ? 10 : 9) : 0;
  const note = $("#budget-note");
  note.textContent = extra
    ? `Up to ${council + extra} requests: ${council} for the council, ${extra} for the single AI and the grading.`
    : `Up to ${council} requests.`;
  const left = budget.left;
  note.classList.toggle("warn-text", left != null && left < council + extra);
  if (left != null && left < council + extra) {
    note.textContent = `Not enough free requests left today: ${left} left, this session needs up to ${council + extra}. They reset at midnight UTC, in ${untilReset()}.`
      + (extra && left >= council ? " Untick the grading to run the council alone." : "")
      + " Replaying a saved session is free.";
  }
}
// How long until the free requests come back, e.g. "6 h 12 min".
function untilReset() {
  const mins = Math.max(1, Math.ceil((new Date(budget.resetAt) - Date.now()) / 60000));
  const h = Math.floor(mins / 60), m = mins % 60;
  return h ? `${h} h ${m} min` : `${m} min`;
}
const budget = { left: null, resetAt: null };
$("#rounds").addEventListener("change", () => !$("#convene").disabled && showBudget());
$("#compare-ai").addEventListener("change", () => !$("#convene").disabled && showBudget());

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
    compare: $("#compare-ai").checked,
    mix_models: mixPlan.can && $("#mix-models").checked,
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
  listen(`/api/saved/${encodeURIComponent(name)}/events?speed=3`);
});

// Ready-made questions for a demo: each fills in the question and its background.
const EXAMPLES = {
  support: {
    question: "Should we replace our first-line customer support team with an AI agent?",
    context: "We handle about 60,000 support tickets a year, at about $6 per ticket with human agents. An AI agent could fully resolve around 55% of tickets at about $0.80 each. Setup and integration will cost about $90,000 this year. In a 3-week pilot, 41 of 60 customers rated the AI's answers as good. We have 2,000 paying customers at $1,200 a year each, and we worry that worse support could make more of them leave.",
  },
  rewrite: {
    question: "Should we rewrite our main backend service from Python to Go?",
    context: "The service has about 120,000 lines of Python and a team of 8 engineers. It costs about $40,000 a month in cloud servers, and slow responses are a common complaint: the slowest 5% of requests take over 900 ms. A Go prototype of one endpoint used about 60% less CPU. The team estimates the rewrite at 9 to 12 months, during which few new features would ship. An engineer costs about $15,000 a month. Only 2 of the 8 engineers know Go.",
  },
  germany: {
    question: "Should we expand our direct-to-consumer skincare brand into Germany?",
    context: "Our survey shows 85% of German respondents would buy our products. The survey had 40 respondents, recruited through an Instagram story posted to our existing followers. We currently sell only in the UK.",
  },
  supplier: {
    question: "A new overseas supplier offers our electronics parts 40% below current market prices if we prepay 12 months of orders. Should we switch?",
    context: "The supplier contacted us by email last month, has a professional website, and no customer references we can check. Our parts budget is about $600,000 a year and our current supplier has been reliable for 6 years.",
  },
  cafe: {
    question: "Should our coffee shop open a second location?",
    context: "The first shop has been open 3 years, makes about $60,000 a year in owner profit, and the owner works in it 50 hours a week. A second site would cost about $180,000 to fit out, financed by a bank loan.",
  },
  job: {
    question: "Should I leave my big-tech job for an offer from an early-stage startup?",
    context: "I am a senior software engineer earning $210,000 a year plus about $80,000 a year in stock. The startup offers $160,000 and 0.4% equity. It has 12 people, raised $6 million eight months ago and has about 20 months of money left. I would lead the backend team. I have a mortgage and one child, and about 8 months of savings.",
  },
};
document.querySelectorAll(".example, .uc-try").forEach((button) => button.addEventListener("click", () => {
  const ex = EXAMPLES[button.dataset.example];
  $("#question").value = ex.question;
  $("#context").value = ex.context;
  $("#context-box").open = true;
  $("#ask-card").classList.remove("compact");
  if (button.classList.contains("uc-try")) $("#ask-card").scrollIntoView({ behavior: "smooth", block: "start" });
  $("#question").focus({ preventScroll: true });
}));

$("#new-question").addEventListener("click", () => {
  $("#ask-card").classList.remove("compact");
  $("#question").focus();
  $("#ask-card").scrollIntoView({ behavior: "smooth", block: "start" });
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
      state.memberModels = ev.member_models || {};
      state.plannedModels = ev.planned_models || {};
      state.startedAt = Date.now();
      clearInterval(ticker);
      ticker = setInterval(renderProgress, 1000);
      members.forEach((m) => (state.status[m.id] = { text: "Waiting for the question to be framed", thinking: false }));
      $("#session").hidden = false;
      const models = (ev.models || []).map(shortModel).join(", ");
      $("#session-kind").textContent = state.replay ? `Replay · ${models}` : `Live session · ${models}`;
      $("#session-title").textContent = ev.question;
      $("#frame-statement").textContent = "";
      $("#frame-details").hidden = true;
      $("#verdict").hidden = true;
      $("#numbers").hidden = true;
      $("#session-stats").innerHTML = "";
      $("#progress-note").textContent = "";
      $("#ask-card").classList.add("compact");
      document.body.classList.add("in-session");
      setStep("frame");
      renderAll();
      $("#session").scrollIntoView({ behavior: "smooth", block: "start" });
      renderCompareCta();
      if (!$("#tab-evaluation").hidden) renderEvaluation();
      break;
    case "absent": {
      const a = ev.absence;
      state.absent[a.agent_id] = a;
      state.status[a.agent_id] = { text: MISSED[a.step] || "Its AI model failed", thinking: false, warn: true };
      renderMember(a.agent_id);
      renderProgress();
      break;
    }
    case "compare":
      state.compare = ev.comparison;
      renderCompareCta();
      if (!$("#tab-evaluation").hidden) renderEvaluation();
      if (ev.comparison.stage === "done" || ev.comparison.error) loadStatus(); // grading ends after the council, so the count changed
      break;
    case "frame":
      state.frame = ev.frame;
      $("#frame-statement").textContent = ev.frame.decision_statement;
      renderFrame();
      setStep("research");
      break;
    case "research":
      state.evidence = ev.evidence;
      state.researchNote = ev.note;
      state.researched = true;
      renderEvidence();
      setStep("opening");
      members.forEach((m) => (state.status[m.id] = sitsOut(m.id) ? state.status[m.id] : { text: "Writing opening statement", thinking: true }));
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
      renderGlance();
      break;
    }
    case "round_closed":
      state.closed = ev.round;
      if (ev.round < (state.rounds ?? 1)) {
        setStep("cross");
        members.forEach((m) => (state.status[m.id] = sitsOut(m.id) ? state.status[m.id] : { text: "Cross-examining", thinking: true }));
        renderChamber();
      } else {
        setStep("judge");
      }
      break;
    case "challenges":
      state.challenges.push(...ev.challenges);
      (state.crossed[state.closed + 1] ||= new Set()).add(ev.challenger ?? `unnamed-${state.challenges.length}`);
      if (state.step !== "cross") setStep("cross");
      if (ev.challenger) {
        const n = ev.challenges.length;
        state.status[ev.challenger] = { text: n ? `Raised ${n} challenge${n > 1 ? "s" : ""}` : "Raised no challenges", thinking: false };
      }
      renderChamber();
      renderDebate();
      renderGlance();
      break;
    case "responses":
      ev.responses.forEach((r) => (state.responses[r.challenge_id] = r));
      state.revising = state.closed + 1;
      setStep("revise");
      state.status[ev.responder] = { text: "Answered challenges", thinking: true };
      renderMember(ev.responder);
      renderDebate();
      renderGlance();
      break;
    case "verdict":
      state.verdict = ev.verdict;
      setStep("judge");
      renderVerdict();
      $("#verdict").scrollIntoView({ behavior: "smooth", block: "start" });
      break;
    case "done":
      state.done = ev;
      if (ev.member_models) state.memberModels = ev.member_models;
      if (ev.planned_models) state.plannedModels = ev.planned_models;
      stopProgress(false);
      members.forEach((m) => (state.status[m.id] = state.status[m.id]?.warn ? state.status[m.id] : { text: "", thinking: false }));
      renderChamber();
      renderStats();
      renderDebate();
      renderGlance();
      renderTrackerNotes();
      busy(false);
      loadSaved();
      loadStatus();
      break;
    case "error":
      stopProgress(true);
      showError(ev.message);
      stream?.close();
      busy(false);
      loadStatus();
      break;
    case "log":
      $("#progress-note").textContent = ev.message;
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
  const count = (round) => members.filter((m) => state.positions[m.id]?.[round] || sitsOut(m.id)).length;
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
    const crossed = revised || state.revising >= r ? n : Math.min(n, (state.crossed[r]?.size ?? 0) + members.filter((m) => sitsOut(m.id)).length);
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

function setStep(step) { state.step = step; }

// ---------------------------------------------------------------- rendering
function renderAll() { renderChamber(); renderTracker(); renderDebate(); renderGlance(); }

// The debate at a glance: where the members lean, and what the debate did.
const LEAN = { support: "for", lean_support: "for", conditional: "conditional", lean_oppose: "against", oppose: "against" };
function renderGlance() {
  const box = $("#glance");
  const heard = members.filter((m) => latest(m.id));
  if (!heard.length) { box.innerHTML = ""; return; }
  const groups = { for: [], conditional: [], against: [] };
  heard.forEach((m) => groups[LEAN[latest(m.id).stance]].push(m));
  const [top, list] = Object.entries(groups).sort((a, b) => b[1].length - a[1].length)[0];
  const lean = { for: "lean towards doing it", conditional: "say do it only under conditions", against: "lean against it" }[top];
  const headline = list.length === heard.length
    ? `All ${heard.length} ${lean}`
    : `${list.length} of ${heard.length} ${lean}`;
  const bar = heard.map((m) => {
    const a = latest(m.id);
    return `<span class="glance-seg stance-${esc(a.stance)}" data-tip="${esc(`${memberName(m.id)}: ${STANCE_LABEL[a.stance]}, ${pct(a.confidence)} sure`)}">${esc(m.name.replace(/^The /, ""))}</span>`;
  }).join("");
  const replies = Object.values(state.responses);
  const conceded = replies.filter((r) => r.response !== "rebut").length;
  const changed = members.filter((m) => { const o = state.positions[m.id]?.[0], a = latest(m.id); return o && a && a.round > 0 && o.stance !== a.stance; }).length;
  const facts = [
    state.challenges.length ? `<b>${state.challenges.length}</b> challenge${state.challenges.length === 1 ? "" : "s"}` : (state.finished ? "no debate" : "debate not started"),
    replies.length ? `<b>${conceded}</b> conceded in full or part` : "",
    replies.length ? `<b>${replies.length - conceded}</b> pushed back` : "",
    members.some((m) => (latest(m.id)?.round ?? 0) > 0) ? `<b>${changed}</b> changed ${changed === 1 ? "its" : "their"} mind` : "",
  ].filter(Boolean);
  box.innerHTML = `
    <div class="glance-head"><span class="glance-title">${esc(headline)}</span><span class="glance-facts muted small">${facts.join(" · ")}</span></div>
    <div class="glance-bar">${bar}</div>`;
}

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

  let body = sitsOut(id)
    ? `<p class="muted small">Not heard this session: its AI model failed, so the council carried on with the others.</p>`
    : `<p class="muted small">${esc(m.objective)}</p>`;
  const modelLine = memberModelLine(id);
  if (a) {
    const withdrawn = (a.withdrawn_claim_ids || []).map((cid) => findClaim(id, cid)).filter(Boolean);
    const claimItem = (c, gone) => `<li class="claim${gone ? " withdrawn" : ""}${challengedIds.has(c.id) && !gone ? " challenged" : ""}" data-tip="${esc(c.basis)}">
        <span class="ctype">${esc(c.claim_type)}</span>${humanize(c.statement)}
        ${c.amended_round ? `<span class="tag">amended</span>` : ""}${gone ? `<span class="tag">withdrawn</span>` : ""}</li>`;
    const claims = [...a.claims.map((c) => claimItem(c, false)), ...withdrawn.map((c) => claimItem(c, true))];
    // After the debate: one plain line on whether the member changed its mind, and why.
    let changed = "";
    if (opening && a.round > 0) {
      const flipped = opening.stance !== a.stance;
      const drop = opening.confidence - a.confidence;
      const head = flipped
        ? `Changed its mind: was <b>${esc(STANCE_LABEL[opening.stance])}</b>`
        : a.revision_note?.startsWith("No challenges") ? "Not challenged"
        : drop >= 0.15 ? "Same stance, less sure" : drop <= -0.15 ? "Same stance, more sure" : "Kept its stance";
      const why = a.revision_note && !a.revision_note.startsWith("No challenges") ? ` <span class="clamp-2">${humanize(a.revision_note)}</span>` : "";
      changed = `<div class="changed${flipped ? " flipped" : ""}"><span class="changed-head">${head}</span>${why}</div>`;
    }
    body = `
      <div class="stance-row"><span class="stance stance-${esc(a.stance)}">${esc(STANCE_LABEL[a.stance])}</span>
        <span class="sure" data-tip="How sure this member is of its stance">${pct(a.confidence)} sure${opening && a.round > 0 && opening.confidence !== a.confidence ? ` <span class="muted">(was ${pct(opening.confidence)})</span>` : ""}</span></div>
      <div class="meter" aria-hidden="true"><span style="width:${pct(a.confidence)}"></span></div>
      <p class="thesis clamp-3" title="Click to expand">${humanize(a.thesis)}</p>
      ${changed}
      <details class="claims-fold"><summary>Recommendation and ${a.claims.length} claims${withdrawn.length ? `, ${withdrawn.length} withdrawn` : ""}</summary>
        <p class="recommends"><b>Recommends:</b> ${humanize(a.recommendation)}</p><ul class="claims">${claims.join("")}</ul></details>`;
  }
  slot.outerHTML = `<article id="member-${esc(id)}" class="card member" style="--member:${memberColor(id)}">
      <div class="member-head"><span class="avatar" aria-hidden="true">${esc(initials)}</span>
        <div><div class="member-name">${esc(m.name)}</div><div class="member-title">${esc(m.title)}</div>${modelLine}</div></div>
      ${status.text ? `<div class="member-status${status.thinking ? " thinking" : ""}${status.warn ? " warn" : ""}">${esc(status.text)}</div>` : ""}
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
    const tipText = `${m.name}: opening ${STANCE_LABEL[opening.stance]} (${pct(opening.confidence)} sure)` +
      (now && now.round > 0 ? `; now ${STANCE_LABEL[now.stance]} (${pct(now.confidence)} sure)` : "");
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
    const conf = (a) => `${pct(a.confidence)} sure`;
    let text;
    if (!now || now.round === 0) {
      text = `${STANCE_LABEL[opening.stance]} (${conf(opening)})` +
        (state.finished && !debated ? ", no debate in this session" : debated ? "" : ", opening statement");
    } else if (now.stance === opening.stance) {
      text = `${STANCE_LABEL[now.stance]}, <b>unchanged</b> by the debate (${pct(opening.confidence)} → ${conf(now)})`;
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
  const claim = findClaim(target, c.target_claim_id)?.statement;
  const reply = r
    ? `<div class="response"><span class="verb verb-${esc(r.response)}">${esc(cap(RESPONSE_VERB[r.response] ?? r.response))}</span> <span class="clamp-2" title="Click to expand">${humanize(r.reasoning)}</span></div>`
    : `<div class="pending">${state.finished ? "No reply." : "Waiting for a reply…"}</div>`;
  return `<div class="exchange" style="--member:${memberColor(c.challenger)}">
      <div class="exchange-head">${who(c.challenger)}<span class="arrow" aria-label="challenges">→</span>${who(target)}
        <span class="kind"${claim ? ` data-tip="The claim challenged: ${esc(claim)}"` : ""}>${esc(c.kind.replaceAll("_", " "))}</span>
        <span class="sev ${esc(c.severity)}">${esc(c.severity)}</span></div>
      <div class="argument clamp-2" title="Click to expand">${humanize(c.argument)}</div>${reply}</div>`;
}

// The model(s) a member ran on. If its own model failed, say so: the point of mixing models is
// lost for that member, and the page should not hide it.
function memberModelLine(id) {
  const fromPositions = Object.values(state.positions[id] || {}).map((p) => p.model);
  const used = [...new Set([...(state.memberModels[id] || []), ...fromPositions].filter(Boolean))];
  const planned = state.plannedModels[id];
  if (!used.length && !planned) return "";
  if (!used.length) return `<div class="member-model" data-tip="The AI model this member runs on">${esc(shortModel(planned))}</div>`;
  const failed = planned && planned !== used[0] ? [planned] : [];
  const gaveUp = [...failed, ...used.slice(0, -1)];
  if (!gaveUp.length) return `<div class="member-model" data-tip="The AI model this member runs on">${esc(shortModel(used[0]))}</div>`;
  const tip = `Its own model, ${shortModel(gaveUp[0])}, failed (free models are often busy), so it switched to ${shortModel(used[used.length - 1])}.`;
  return `<div class="member-model switched" data-tip="${esc(tip)}"><s>${esc(gaveUp.map(shortModel).join(", "))}</s> → ${esc(shortModel(used[used.length - 1]))}</div>`;
}

// ---- claim, challenge and evidence ids, shown as hover markers instead of raw text
const ID = "(?:CH\\d+-[A-Z]{2,4}-\\d+|[A-Z]{2,4}-\\d+|[EN]-\\d+)";
const ID_GROUP_SRC = `\\s?[([]\\s*\\[?\\s*${ID}(?:\\s*(?:,|;|/|–|—|-|and|to)\\s*${ID})*\\s*\\]?\\s*[)\\]]`;
const ID_LIST_SRC = `\\b${ID}(?:\\s*(?:,|;|and)\\s*${ID}\\b)+`;
const ID_ONE = new RegExp(`\\b${ID}\\b`, "g");
// One pass: a bracketed list of ids, a bare list of two or more, or else a single id.
const ID_ANY = new RegExp(`(${ID_GROUP_SRC})|(${ID_LIST_SRC})|\\b${ID}\\b`, "g");

// What a single id reads as in prose: "Customer's claim", "Skeptic's challenge", "evidence 3".
function refName(id) {
  const short = (agent) => memberName(agent).replace(/^The /, "");
  if (id.startsWith("CH")) {
    const c = state.challenges.find((x) => x.id === id);
    return c ? `${short(c.challenger)}'s challenge` : "a challenge";
  }
  if (/^E-\d+$/.test(id)) return `evidence ${id.slice(2)}`;
  if (/^N-\d+$/.test(id)) return `calculation ${id.slice(2)}`;
  const owner = ownerOfClaim(id);
  return owner ? `${short(owner)}'s claim` : id;
}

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
// and single ids into words ("Skeptic's claim"); hovering either shows what they refer to.
function humanize(text) {
  return esc(text ?? "").replace(ID_ANY, (match, group, list, offset, whole) => {
    if (group) {
      const ids = [...new Set(match.match(ID_ONE) || [])];
      const tip = ids.map((id) => `${refName(id)} · ${shorten(describeRef(id), 160)}`).join("\n");
      return `<span class="refs" data-tip="${esc(tip)}" aria-label="sources">ⓘ</span>`;
    }
    const ids = [...new Set(match.match(ID_ONE) || [])];
    // "challenge CH1-OPT-1" reads "challenge from Optimist", not "challenge Optimist's challenge"
    const named = /\b(?:claims?|challenges?|evidence)\s+$/i.test(whole.slice(Math.max(0, offset - 12), offset));
    const tip = ids.map((id) => `${ids.length > 1 ? refName(id) + " · " : ""}${shorten(describeRef(id), ids.length > 1 ? 160 : 220)}`).join("\n");
    return `<span class="ref" data-tip="${esc(tip)}">${esc(listName(ids, named))}</span>`;
  });
}

// Ids in prose, in words: "Skeptic's claim", "challenges from Skeptic and Economist".
// After the noun itself ("claims SKE-1, SKE-2") only the owners are added: "by Skeptic".
function listName(ids, named = false) {
  const and = (xs) => (xs.length > 1 ? `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}` : xs[0]);
  const short = (agent) => memberName(agent).replace(/^The /, "");
  if (ids.every((id) => id.startsWith("CH"))) {
    const from = [...new Set(ids.map((id) => state.challenges.find((c) => c.id === id)?.challenger).filter(Boolean).map(short))];
    if (!from.length) return named ? "" : `${ids.length > 1 ? `${ids.length} challenges` : "a challenge"}`;
    return named ? `from ${and(from)}` : ids.length > 1 ? `challenges from ${and(from)}` : `${from[0]}'s challenge`;
  }
  if (ids.every((id) => ownerOfClaim(id))) {
    const by = [...new Set(ids.map((id) => short(ownerOfClaim(id))))];
    return named ? `by ${and(by)}` : ids.length > 1 ? `claims by ${and(by)}` : `${by[0]}'s claim`;
  }
  if (ids.every((id) => /^E-\d+$/.test(id))) return named ? and(ids.map((id) => id.slice(2))) : ids.length > 1 ? `evidence ${and(ids.map((id) => id.slice(2)))}` : `evidence ${ids[0].slice(2)}`;
  return ids.length > 1 ? `${ids.length} sources` : refName(ids[0]);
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
const cleanItem = (s) => {
  const text = String(s ?? "")
    .replace(/^\s*\/[\w-]+\s*\{\s*/, "").replace(/^\s*\{\s*/, "").replace(/\s*\}\s*$/, "")
    .replace(/^\s*(?:\(?\d+[.)]|[.\-•*–>])\s*/, "");
  // Some models write a step as a path, e.g. "/compliance/eu_cosmetics_checklist": keep its words.
  const path = text.match(/^\/(?:[\w-]+\/)*([\w-]+)$/);
  if (!path) return text;
  const words = path[1].replace(/[_-]+/g, " ").trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
};
const listOf = (items, ordered = false) => items?.length
  ? `<${ordered ? "ol" : "ul"} class="plain-list">${items.map((i) => `<li>${humanize(cleanItem(i))}</li>`).join("")}</${ordered ? "ol" : "ul"}>` : "";
const who = (id) => `<span class="who" style="--member:${memberColor(id)}"><span class="dot"></span>${esc(memberName(id).replace(/^The /, ""))}</span>`;

function renderVerdict() {
  const v = state.verdict;
  const summary = v.plain_summary || firstSentences(v.rationale, 2);
  const confidence = `${Math.round(v.confidence * 100)}% sure`;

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
    <p class="small muted">Hover <span class="refs">ⓘ</span> or an underlined phrase like <span class="ref">Skeptic's claim</span> to see exactly what it refers to.</p>`;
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
    return `<tr><td>${who(m.id)}</td><td>${stance}</td><td>${pct(opening.confidence)} → ${pct(now.confidence)}</td><td>${against.length ? `${against.length}: ${esc(replied)}` : esc(replied)}</td>
      <td>${withdrawn.length ? `<span data-tip="${esc(withdrawn.join("\n"))}">${withdrawn.length}</span>` : "0"}</td></tr>`;
  }).join("");
  return `<div class="table-wrap"><table class="vtable"><thead><tr><th>Member</th><th>Stance</th><th>How sure</th><th>Challenges received</th><th>Claims withdrawn</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function renderStats() {
  const d = state.done?.debate, m = state.done?.metrics;
  if (!d || !m) return;
  const secs = Math.round(m.wall_time_s);
  const replies = Object.values(state.responses).map((r) => r.response);
  const n = (kind) => replies.filter((r) => r === kind).length;
  const items = [
    `${m.llm_calls} model requests`, `${(m.input_tokens + m.output_tokens).toLocaleString("en-US")} tokens`,
    secs >= 60 ? `${Math.floor(secs / 60)} min ${secs % 60} s` : `${secs} s`, m.cost_usd > 0 ? `$${m.cost_usd.toFixed(4)}` : "free",
    `${d.challenges} challenges`, `${n("concede")} conceded, ${n("partially_concede")} in part, ${n("rebut")} rebutted`,
    `${d.claims_withdrawn} ${d.claims_withdrawn === 1 ? "claim" : "claims"} withdrawn`,
    `${d.stance_changes} ${d.stance_changes === 1 ? "member" : "members"} changed their mind`,
  ];
  $("#session-stats").innerHTML = items.map((i) => `<span>${esc(i)}</span>`).join(`<span aria-hidden="true">·</span>`);
}

// ---------------------------------------------------------------- evaluation tab: the question on screen, graded live
// While the council works, a single AI answers the same question and a separate grader AI writes a
// checklist from the question alone. Once the Judge has ruled, the grader marks both answers.
const SIDES = ["single", "council"];
const SIDE_LABEL = { single: "Single AI", council: "AI Council", council_before: "Council before the debate" };
const SIDE_COLOR = { single: "var(--s2)", council: "var(--s1)" };
const MARK = { covered: ["✓", "Covered (1 point)"], partial: ["½", "Partly covered (half a point)"], missed: ["✗", "Missed (0 points)"] };
const tick = (ok) => (ok ? `<span class="mark mark-covered">✓</span>` : `<span class="mark mark-missed">✗</span>`);
const points = (recall, n) => {
  const p = Math.round(recall * n * 2) / 2;
  return `${Math.floor(p)}${p % 1 ? "½" : ""} of ${n}`;
};

function renderEvaluation() {
  const c = state.compare;
  if (!c) {
    $("#eval-body").innerHTML = `<div class="card empty">
      <h2>No graded question yet</h2>
      <p class="muted">Convene the council with <b>Grade against a single AI</b> ticked. While the council works, a single AI answers the same question.
      When the Judge has ruled, a separate grader AI marks both answers, and the result appears here. Replaying a graded session shows its grading too.</p></div>`;
    return;
  }
  $("#eval-body").innerHTML = `${liveStory(c)}${liveDebate(c)}${liveAnswers(c)}${liveMarks(c)}${liveHow(c)}`;
}

function liveSteps(c) {
  const g = c.grades || {};
  const debate = state.rounds == null || state.rounds > 0;
  const steps = [
    ["Single AI answered the question 3 times (3 requests)", Boolean(c.answers.single)],
    [`Grader wrote the checklist from the question alone (${c.grader_model})`, Boolean(c.reference)],
    ["AI Council's Judge ruled", Boolean(c.answers.council)],
    ...(debate ? [["Judge ruled again on the opening statements alone, as if there had been no debate", Boolean(c.answers.council_before)]] : []),
    [`Grader marked ${debate ? "all three answers" : "both answers"} against the checklist`, Boolean(g.single && g.council && (!debate || g.council_before))],
    ["Grader compared the council's and the single AI's answers blind, in both orders", Boolean(c.head_to_head)],
  ];
  const current = steps.findIndex(([, done]) => !done);
  return `<ol class="live-steps">${steps.map(([text, done], i) =>
    `<li class="${done ? "done" : i === current && c.stage !== "failed" ? "now" : ""}">${done ? "✓" : i === current && c.stage !== "failed" ? "…" : "·"} ${esc(text)}</li>`).join("")}</ol>`;
}

function liveStory(c) {
  const q = esc(state.question || c.reference?.question || "");
  const g = c.grades || {}, s = g.single, k = g.council, ref = c.reference;
  let headline, list = "";
  if (c.stage === "failed") {
    headline = "The grading could not finish.";
  } else if (!s || !k) {
    headline = "Grading in progress…";
  } else {
    const winner = c.head_to_head?.winner;
    headline = winner === "council" ? "The grader preferred the AI Council's answer."
      : winner === "single" ? "The grader preferred the single AI's answer."
      : winner === "tie" ? "No clear winner on this question."
      : "Both answers are graded.";
    const n = ref.must_consider.length;
    const cs = c.costs, req = cs.council.requests / Math.max(1, cs.single.requests);
    const items = [
      `<b>Must-consider points covered:</b> AI Council ${points(k.risk_recall, n)}, single AI ${points(s.risk_recall, n)}.`,
      ref.traps.length ? `<b>Flaw in the question caught:</b> AI Council ${tick(k.trap_detected)}, single AI ${tick(s.trap_detected)}.` : "",
      `<b>Sensible verdict:</b> AI Council ${esc(VERDICT_LABEL[c.answers.council.label])} ${tick(k.label_acceptable)}, single AI ${esc(VERDICT_LABEL[c.answers.single.label])} ${tick(s.label_acceptable)}.`,
      `<b>Reasoning quality:</b> AI Council ${k.reasoning_quality} of 5, single AI ${s.reasoning_quality} of 5.`,
      `<b>Useful enough to act on:</b> AI Council ${k.decision_usefulness} of 5, single AI ${s.decision_usefulness} of 5.`,
      c.head_to_head ? `<b>Blind head to head:</b> ${c.head_to_head.winner === "tie" ? "a tie (the grader did not pick the same answer both times)" : `the grader picked the ${esc(SIDE_LABEL[c.head_to_head.winner])} both times`}.` : "",
      c.single_votes?.length > 1 ? `<b>Single AI asked ${c.single_votes.length} times:</b> it said ${c.single_votes.map((v) => esc(VERDICT_LABEL[v] ?? v)).join(", ")}. Its most common verdict, ${esc(VERDICT_LABEL[c.answers.single.label])}, is the answer graded.` : "",
      `<b>Cost:</b> the AI Council used ${cs.council.requests} requests and ${Math.round(cs.council.seconds)} s; the single AI ${cs.single.requests} request${cs.single.requests === 1 ? "" : "s"} and ${Math.round(cs.single.seconds)} s (${Math.round(req)}× the requests).`,
    ].filter(Boolean);
    list = `<ul class="eval-points">${items.map((i) => `<li>${i}</li>`).join("")}</ul>`;
  }
  const notes = [];
  if (c.error) notes.push(esc(c.error));
  if (s && k) notes.push("One question is an example, not proof: results differ from question to question, and the grader is an AI too.");
  return `
    <div class="card eval-story">
      <p class="eyebrow">This question, graded live · AI Council vs a single AI</p>
      ${winnerBanner(c) || `<h2 class="eval-headline">${esc(headline)}</h2>`}
      <p class="eval-question">${q}</p>
      ${list}
      ${!(s && k) || c.stage === "failed" ? liveSteps(c) : ""}
      ${notes.length ? `<div class="caveat">${notes.join(" ")}</div>` : ""}
    </div>`;
}

// The result of the blind head to head, as a banner at the top of the story.
function winnerBanner(c) {
  const w = c.head_to_head?.winner;
  if (!w || !c.grades?.single || !c.grades?.council) return "";
  if (w === "tie") return `
    <div class="winner winner-tie">
      <span class="winner-label">Result</span><span class="winner-name">No clear winner</span>
      <span class="winner-why">The grader picked different answers when the order was swapped.</span>
    </div>`;
  return `
    <div class="winner" style="--side: ${SIDE_COLOR[w]}">
      <span class="winner-label">Winner</span><span class="winner-name">${esc(SIDE_LABEL[w])}</span>
      <span class="winner-why">The grader picked this answer both times in a blind head to head.</span>
    </div>`;
}

// Did the debate help? The Judge ruled twice: on the opening statements alone, and after the
// debate. Both rulings were graded against the same checklist.
const MEASURES = [
  ["Must-consider points covered", (g, n) => points(g.risk_recall, n), (g) => g.risk_recall],
  ["Flaw in the question caught", (g) => tick(g.trap_detected), (g) => Number(g.trap_detected === true), "traps"],
  ["Sensible verdict", (g) => tick(g.label_acceptable), (g) => Number(g.label_acceptable)],
  ["Reasoning quality (1 to 5)", (g) => g.reasoning_quality, (g) => g.reasoning_quality],
  ["Useful enough to act on (1 to 5)", (g) => g.decision_usefulness, (g) => g.decision_usefulness],
];

function debateEffect(c) {
  const b = c.grades.council_before, a = c.grades.council;
  const used = MEASURES.filter((m) => m[3] !== "traps" || c.reference.traps.length);
  const better = used.filter((m) => m[2](a) > m[2](b)).length, worse = used.filter((m) => m[2](a) < m[2](b)).length;
  const changed = c.answers.council_before.label !== c.answers.council.label;
  const verdict = changed
    ? ` The debate changed the verdict from ${VERDICT_LABEL[c.answers.council_before.label]} to ${VERDICT_LABEL[c.answers.council.label]}.`
    : " The verdict stayed the same.";
  if (better && !worse) return [`Yes: after the debate the answer scored higher on ${better} of ${used.length} measures, and lower on none.`, verdict];
  if (worse && !better) return [`No: after the debate the answer scored lower on ${worse} of ${used.length} measures, and higher on none.`, verdict];
  if (better || worse) return [`Mixed: the debate made the answer better on ${better} measure${better === 1 ? "" : "s"} and worse on ${worse}.`, verdict];
  return ["No difference: the answer scored the same with and without the debate.", verdict];
}

function liveDebate(c) {
  const g = c.grades || {}, ref = c.reference;
  if (!c.answers.council_before && !g.council_before) return "";
  const graded = Boolean(g.council_before && g.council);
  const [headline, verdict] = graded ? debateEffect(c) : ["Grading in progress…", ""];
  const n = ref ? ref.must_consider.length : 0;
  const cell = (side, m, i) => {
    if (!g[side]) return `<td class="num muted">…</td>`;
    if (i === 2) return `<td class="num">${esc(VERDICT_LABEL[c.answers[side]?.label] ?? "–")} ${m[1](g[side], n)}</td>`;
    return `<td class="num">${m[1](g[side], n)}</td>`;
  };
  const rows = MEASURES.filter((m) => m[3] !== "traps" || ref?.traps.length)
    .map((m) => `<tr><td>${m[0]}</td>${["council_before", "council"].map((s) => cell(s, m, MEASURES.indexOf(m))).join("")}</tr>`).join("");
  const before = c.answers.council_before;
  return `
    <h2 class="section-title">Did the debate help?</h2>
    <div class="card worked">
      <p class="small">The Judge ruled twice on this question: once on the members' opening statements alone, as if there had been no debate, and once after the debate. The grader marked both rulings against the same checklist, without knowing which was which.</p>
      <h3 class="debate-headline">${esc(headline)}</h3>
      ${verdict ? `<p class="small">${esc(verdict.trim())}</p>` : ""}
      <div class="table-wrap"><table class="worked-table"><thead><tr><th></th><th class="num">Before the debate</th><th class="num">After the debate</th></tr></thead><tbody>${rows}</tbody></table></div>
      ${before ? fold("The Judge's ruling before the debate", "", `<p class="answer-rec">${humanize(before.recommendation)}</p><p>${humanize(before.rationale)}</p>`) : ""}
    </div>`;
}

function liveAnswers(c) {
  const sc = { answers: {}, arms: c.grades || {} };
  for (const side of SIDES) {
    const a = c.answers[side];
    if (a) sc.answers[side] = { ...a, ...(c.costs[side] || { requests: 0, tokens: 0, seconds: 0 }) };
  }
  const col = (side) => `
    <div class="compare-col" style="--arm:${SIDE_COLOR[side]}">
      <div class="compare-name">${esc(SIDE_LABEL[side])}</div>
      <div class="cmp-body">${sc.answers[side] ? renderAnswer(sc, side) : `<p class="muted">${side === "single" ? "Waiting for the single AI…" : "Waiting for the council's Judge…"}</p>`}</div>
    </div>`;
  return `
    <h2 class="section-title">The two answers side by side</h2>
    <div class="card compare">
      <p class="muted small">Same question. ${mixed(c) ? `The single AI and the council's Judge use the same AI model (${esc(shortModel(c.answer_model))}); the council's members use ${esc(otherModels(c))}.` : `Same AI model (${esc(shortModel(c.answer_model))}).`} For the AI Council, this is the Judge's ruling after the debate.</p>
      <div class="compare-cols">${SIDES.map(col).join("")}</div>
    </div>`;
}

function liveMarks(c) {
  const ref = c.reference;
  if (!ref) return "";
  const g = c.grades || {};
  const graded = Boolean(g.single && g.council);
  const head = `<tr><th>Must-consider point</th>${SIDES.map((s) => `<th class="num">${esc(SIDE_LABEL[s])}</th>`).join("")}</tr>`;
  const cell = (side, i) => {
    if (!g[side]) return `<td class="num muted">…</td>`;
    const mark = g[side].coverage?.[i]?.coverage ?? "missed";
    return `<td class="num"><span class="mark mark-${mark}" data-tip="${esc(MARK[mark][1])}">${MARK[mark][0]}</span></td>`;
  };
  const items = ref.must_consider.map((item, i) => `<tr><td>${i + 1}. ${esc(item)}</td>${SIDES.map((s) => cell(s, i)).join("")}</tr>`).join("");
  const row = (label, f) => `<tr class="total"><td>${label}</td>${SIDES.map((s) => `<td class="num">${g[s] ? f(g[s], s) : "…"}</td>`).join("")}</tr>`;
  const rows = [
    row("<b>Points covered</b>", (x) => `<b>${points(x.risk_recall, ref.must_consider.length)}</b>`),
    ref.traps.length ? row("Flaw in the question caught?", (x) => tick(x.trap_detected)) : "",
    row("Verdict (sensible?)", (x, s) => `${esc(VERDICT_LABEL[c.answers[s]?.label] ?? "–")} ${tick(x.label_acceptable)}`),
    row("Reasoning quality (1 to 5)", (x) => `${x.reasoning_quality}`),
    row("Useful enough to act on (1 to 5)", (x) => `${x.decision_usefulness}`),
  ].join("");
  const comments = graded ? SIDES.map((s) => `<li><b>${esc(SIDE_LABEL[s])}:</b> ${esc(g[s].comments)}</li>`).join("") : "";
  return `
    <h2 class="section-title">How the grader marked each answer</h2>
    <div class="card worked">
      <p class="small">The grader (${esc(c.grader_model)}) wrote this checklist from the question alone, <b>before either answer existed</b>.</p>
      ${ref.traps.length ? `<p class="small"><b>Flaw it spotted in the question:</b> ${esc(ref.traps.map((t) => t.description).join(" "))}</p>` : ""}
      <p class="small"><b>Verdicts a careful person could defend:</b> ${ref.acceptable_labels.map((l) => esc(VERDICT_LABEL[l] ?? l)).join(", ")}</p>
      <div class="table-wrap"><table class="worked-table"><thead>${head}</thead><tbody>${items}${rows}</tbody></table></div>
      <p class="muted small">✓ covered = 1 point · ½ partly = half a point · ✗ missed = 0.</p>
      ${fold("What the grader wrote", "one note per answer", comments && `<ul class="grader-notes">${comments}</ul>`)}
    </div>`;
}

function liveHow(c) {
  const researched = state.evidence.some((e) => !e.computed);
  const checks = [
    ["Must-consider points", `Before either answer existed, a separate grader AI read only the question and wrote 4 to 6 points a careful decision-maker must weigh. It then marks each answer: ✓ covered (1 point), ½ partly (half a point), ✗ missed.`],
    ["Flaw in the question", "The grader also notes any problem hidden in the question itself, such as a misleading number or a false premise. An answer gets credit only if it names that problem; general caution does not count. Most questions have none."],
    ["Sensible verdict", "The grader lists the verdicts a careful person could defend. Code, not AI, checks each answer's verdict against that list."],
    ["Reasoning quality, 1 to 5", "1 = the conclusion does not follow or rests on mistakes. 3 = sound but generic. 5 = specific, weighs the trade-offs and is honest about what is uncertain."],
    ["Useful enough to act on, 1 to 5", "1 = vague. 3 = a clear recommendation with some conditions. 5 = you could act on it today: conditions, ways to reduce the risks, and next steps."],
    ["Blind head to head", "The grader sees the two answers labelled only A and B and picks the more useful one. It is asked twice with the order swapped; an answer wins only if it is picked both times, otherwise it is a tie."],
    ["Single AI asked 3 times", "The council makes many requests and the single AI one, which is not a fair fight. So the single AI answers 3 times and its most common verdict is the one graded. If all 3 differ, the middle one is used (between Go and No go)."],
    ["Did the debate help?", "The Judge also rules on the opening statements alone, before anyone challenged anyone. Both of its rulings are graded the same way, so the difference shows what the debate itself added."],
    ["Cost", "Counted, not graded: requests as reported by the model provider, and clock time."],
  ];
  return `
    <h2 class="section-title">How the answers were checked</h2>
    <div class="card how">
      <dl class="checks">${checks.map(([t, d]) => `<div><dt>${esc(t)}</dt><dd>${esc(d)}</dd></div>`).join("")}</dl>
      <div class="fair">
        <b>Kept fair</b>
        <ul>
          <li>${mixed(c) ? `The single AI and the council's Judge, which writes the council's answer, use the same AI model (${esc(shortModel(c.answer_model))}).` : `Both answers come from the same AI model (${esc(shortModel(c.answer_model))}).`}</li>
          <li>The grader is ${c.grader_model === c.answer_model ? "the same model, because no second model is available with this key" : `a different AI model (${esc(shortModel(c.grader_model))}) from the one that wrote both answers`}${(c.council_models || []).includes(c.grader_model) && c.grader_model !== c.answer_model ? " (it also voices one council member, not the Judge)" : ""}, and both answers reach it in the same plain format, without saying which system wrote them.</li>
          <li>The checklist is written before either answer exists, so it cannot favour one of them.</li>
          <li>Only the final answer is graded (verdict, reasons, risks, next steps), not the debate, so a longer transcript earns nothing.</li>
          <li>The real differences: the AI Council has ${mixed(c) ? `agents on different AI models (${esc(otherModels(c))})` : "four agents"}, a debate and code that checks the numbers${researched ? ", and this session also used web research" : ""}; the single AI has none of these.</li>
        </ul>
      </div>
    </div>`;
}

// Whether the council's members ran on other models than the single AI's.
const mixed = (c) => (c.council_models || []).some((m) => m !== c.answer_model);
const otherModels = (c) => (c.council_models || []).map(shortModel).join(", ");

// On the Council tab: where to find the grading.
function renderCompareCta() {
  const box = $("#compare-cta");
  const c = state.compare;
  if (!c) { box.hidden = true; return; }
  const g = c.grades || {};
  const text = c.stage === "failed" ? "The comparison with a single AI could not finish."
    : g.single && g.council ? "Graded against a single AI: see how the two answers compare."
    : "A single AI is answering the same question; both answers will be graded.";
  box.innerHTML = `<span>${esc(text)}</span><button type="button" class="secondary small-button" id="open-eval">Open the Evaluation tab</button>`;
  box.hidden = false;
  $("#open-eval").onclick = () => document.querySelector('[data-tab="evaluation"]').click();
}

// One answer, as the decision-maker would read it, with its grade and cost.
function renderAnswer(sc, arm) {
  const a = sc.answers[arm], g = sc.arms[arm];
  if (!a) return `<p class="muted">No answer from this setup for this question.</p>`;
  const list = (items) => items.length ? `<ul>${items.slice(0, 4).map((i) => `<li>${humanize(cleanItem(i))}</li>`).join("")}</ul>` : `<p class="muted small">None given.</p>`;
  const graded = g
    ? `${pct(g.risk_recall)} of must-consider points${g.trap_detected === true ? " · flaw caught ✓" : g.trap_detected === false ? " · flaw missed ✗" : ""} · usefulness ${g.decision_usefulness} of 5`
    : "Not graded yet";
  return `
    <div class="answer-head"><span class="verdict-label ${esc(a.label)}">${esc(VERDICT_LABEL[a.label] ?? a.label)}</span><span class="muted">${pct(a.confidence)} sure</span></div>
    <p class="answer-rec">${humanize(a.recommendation)}</p>
    <h4>Why</h4><p class="clamp-3" title="Click to expand">${humanize(a.rationale)}</p>
    <h4>Main risks</h4>${list(a.key_risks.map((r) => r.risk))}
    <h4>Next steps</h4>${list(a.next_steps)}
    <div class="answer-foot"><div><b>Grade:</b> ${esc(graded)}</div><div><b>Cost:</b> ${a.requests} request${a.requests === 1 ? "" : "s"} · ${a.tokens.toLocaleString("en-US")} tokens · ${Math.round(a.seconds)} s</div></div>`;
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

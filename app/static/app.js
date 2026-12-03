"use strict";
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const NAMES = ["나", "봇 A", "봇 B", "봇 C", "봇 D", "봇 E"];
const KIND_KO = { fold: "폴드", check: "체크", call: "콜", bet: "베팅", raise: "레이즈", post: "블라인드", allin: "올인" };
const STREET_KO = { preflop: "프리플롭", flop: "플롭", turn: "턴", river: "리버", showdown: "쇼다운" };
const SEAT_XY_WIDE = [[50, 100], [6, 76], [6, 24], [50, 0], [94, 24], [94, 76]];
const SEAT_XY_NARROW = [[50, 100], [18, 72], [18, 28], [50, 0], [82, 28], [82, 72]];
const BET_XY_WIDE = [[0, -70], [105, -48], [105, 44], [0, 70], [-105, 44], [-105, -48]];
const BET_XY_NARROW = [[0, -58], [62, -10], [62, 20], [0, 58], [-62, 20], [-62, -10]];
const narrow = () => window.innerWidth < 700;

let CFG = null, META = null, LAST = null, BUSY = false;
let selOpp = null, variants = [];

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) { const t = await r.text(); throw new Error(t); }
  return r.json();
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const fmt = (v, d = 1) => (v === null || v === undefined ? "-" : Number(v).toFixed(d));
const pct = (v, d = 1) => (v === null || v === undefined ? "-" : (v * 100).toFixed(d) + "%");
const sgn = (v) => (v > 0 ? "+" : "") + Number(v).toFixed(2);

function cardHTML(c, size = "") {
  if (c === "??") return `<div class="card back ${size}"></div>`;
  const r = c[0] === "T" ? "10" : c[0], s = c[1];
  const sym = { s: "♠", h: "♥", d: "♦", c: "♣" }[s];
  return `<div class="card ${size} suit-${s}"><span>${r}</span><span class="s">${sym}</span></div>`;
}

/* ---------------------------------------------------------------- table */
function renderTable(st, lastActs = {}) {
  const t = $("#table");
  $$(".seat", t).forEach((e) => e.remove());
  if (!st) return;
  st.seats.forEach((s, i) => {
    const [x, y] = (narrow() ? SEAT_XY_NARROW : SEAT_XY_WIDE)[i];
    const el = document.createElement("div");
    el.className = "seat" + (s.is_human ? " hero" : "") + (s.folded ? " folded" : "") + (st.to_act === i && !st.finished ? " acting" : "");
    el.style.left = x + "%"; el.style.top = y + "%";
    const posCls = s.position && s.position.startsWith("BTN") ? "pos btn-pos" : "pos";
    const cards = s.cards.map((c) => cardHTML(c)).join("");
    const tag = s.allin ? `<span class="tag">올인</span>` : s.folded ? `<span class="tag">폴드</span>` : "";
    el.innerHTML = `
      <div class="row1"><span class="nm">${s.name}</span><span class="${posCls}">${s.position || "-"}</span></div>
      <div class="stk">${fmt(s.stack_bb)} BB ${tag}</div>
      ${s.style ? `<div class="style">성향: ${s.style}</div>` : ""}
      <div class="cards">${cards}</div>
      <div class="lastact">${lastActs[i] || ""}</div>`;
    if (s.bet_bb > 0) {
      const b = document.createElement("div");
      b.className = "betchip";
      b.textContent = fmt(s.bet_bb) + " BB";
      const [dx, dy] = (narrow() ? BET_XY_NARROW : BET_XY_WIDE)[i];
      b.style.left = `calc(50% + ${dx}px)`; b.style.top = `calc(50% + ${dy}px)`; b.style.transform = "translate(-50%,-50%)";
      el.appendChild(b);
    }
    t.appendChild(el);
  });
  $("#board").innerHTML = st.board.map((c) => cardHTML(c, "lg")).join("");
  $("#pot").textContent = fmt(st.pot_bb);
  $("#streetLabel").textContent = st.finished ? `핸드 #${st.hand_no} 종료` : `핸드 #${st.hand_no} · ${st.street_ko}`;
}

function feed(text, cls = "") {
  const li = document.createElement("li");
  li.textContent = text; if (cls) li.className = cls;
  $("#feed").appendChild(li);
  $("#feed").scrollTop = 1e9;
}

function actText(ev, st) {
  const pos = st ? st.seats[ev.seat].position : "";
  let s = `${NAMES[ev.seat]} (${pos}) ${KIND_KO[ev.kind] || ev.kind}`;
  if (ev.kind === "call") s += ` ${fmt(ev.amount_bb)}BB`;
  if (ev.kind === "bet" || ev.kind === "raise") s += ` → ${fmt(ev.to_bb)}BB`;
  if (ev.allin) s += " (올인)";
  return s;
}

async function playEvents(events) {
  const lastActs = {};
  for (const ev of events) {
    if (ev.type === "hand_start") { $("#feed").innerHTML = ""; feed(`— 핸드 #${ev.hand_no} 시작 —`, "st"); continue; }
    if (ev.type === "topup") { feed(`${NAMES[ev.seat]} 오토 톱업 +${fmt(ev.amount_bb)}BB`); continue; }
    if (ev.type === "action") {
      feed(actText(ev, ev.state), ev.seat === 0 ? "hero" : "");
      lastActs[ev.seat] = KIND_KO[ev.kind] + (ev.kind === "bet" || ev.kind === "raise" ? ` ${fmt(ev.to_bb)}` : "");
      renderTable(ev.state, lastActs);
      if (ev.seat !== 0) await sleep(CFG.bots.think_ms);
    }
    if (ev.type === "street") {
      feed(`${STREET_KO[ev.street]}: ${ev.board.join(" ")}`, "st");
      for (const k in lastActs) delete lastActs[k];
      renderTable(ev.state, lastActs);
      await sleep(CFG.bots.think_ms);
    }
    if (ev.type === "hand_end") {
      renderTable(ev.state, lastActs);
      const r = ev.result;
      const wn = r.winners.map((w) => NAMES[w]).join(", ");
      const how = r.type === "showdown" ? `쇼다운 · ${r.winners.map((w) => r.shown[w]?.hand).filter(Boolean).join(", ")}` : "상대 전원 폴드";
      const my = r.net[0] ?? 0;
      feed(`${wn} 팟 획득 (${how}) · 나 ${sgn(my)}BB`, "st");
      $("#resultLine").innerHTML = `핸드 #${ev.state.hand_no} 종료 · <b>${wn}</b> 팟 획득 (${how}) · 나 <b>${sgn(my)}BB</b>`;
    }
  }
}

/* ---------------------------------------------------------------- action bar */
function renderActionBar(p) {
  const d = p.decision;
  const live = d && p.state && !p.state.finished && p.state.to_act === 0;
  $("#abButtons").hidden = !live; $("#abCustom").hidden = !live; $("#abIdle").hidden = live;
  if (!p.state) $("#resultLine").textContent = "‘다음 핸드 시작’을 누르면 첫 핸드를 시작합니다.";
  if (!live) return;
  const best = d.hints && d.analysis && d.analysis.engine_action;
  const html = d.options.map((o) => {
    const sub = o.kind === "fold" ? "" : o.kind === "check" ? "" : o.kind === "call" ? "" : `${fmt(o.to_bb)}BB까지`;
    return `<button class="act ${o.kind} ${o.key === best ? "best" : ""}" data-key="${o.key}">
      <div class="a1">${o.label.replace(/\s*\([^)]*\)$/, "")}</div><div class="a2">${sub || "&nbsp;"}</div></button>`;
  }).join("");
  $("#abButtons").innerHTML = html;
  $$("#abButtons .act").forEach((b) => b.onclick = () => doAction("key:" + b.dataset.key));
  const L = d.legal, rng = $("#customRange"), num = $("#customNum");
  $("#abCustom").hidden = !L.can_raise;
  rng.min = L.min_to_bb; rng.max = L.max_to_bb; num.min = L.min_to_bb; num.max = L.max_to_bb;
  rng.value = num.value = L.min_to_bb;
}
$("#customRange").oninput = (e) => ($("#customNum").value = e.target.value);
$("#customNum").oninput = (e) => ($("#customRange").value = e.target.value);
$("#btnCustom").onclick = () => doAction("custom", parseFloat($("#customNum").value));

async function doAction(kind, amount) {
  if (BUSY) return; BUSY = true;
  $("#abButtons").hidden = true; $("#abCustom").hidden = true;
  try {
    const p = await api("/api/action", { method: "POST", body: JSON.stringify({ kind, amount_bb: amount ?? null }) });
    await handle(p);
  } catch (e) { alertMsg(e); }
  BUSY = false;
}
$("#btnNext").onclick = async () => {
  if (BUSY) return; BUSY = true;
  $("#abIdle").hidden = true;
  try { await handle(await api("/api/hand/start", { method: "POST" })); } catch (e) { alertMsg(e); }
  BUSY = false;
};
function alertMsg(e) { feed("오류: " + String(e.message || e).slice(0, 200), "st"); }

async function handle(p) {
  clearDecisionPanels();
  await playEvents(p.events);
  LAST = p;
  if (p.state) renderTable(p.state);
  renderActionBar(p);
  renderDecision(p.decision);
  renderLedger(p.ledger);
  if (p.state && p.state.finished) await loadReview();
}

/* ---------------------------------------------------------------- analysis */
function clearDecisionPanels() {
  $("#anBody").hidden = true; $("#anEmpty").hidden = false;
  $("#exBody").hidden = true; $("#exEmpty").hidden = false;
  variants = []; $("#variants").innerHTML = ""; $("#cfOut").innerHTML = "";
}

function renderDecision(d) {
  if (!d) return;
  if (!d.hints) {
    $("#anEmpty").textContent = "사후 검증 모드: 플레이 중에는 힌트를 표시하지 않습니다. 핸드가 끝나면 ‘사후 검증’ 탭에서 비교하세요.";
    $("#exEmpty").textContent = "사후 검증 모드에서는 설명이 핸드 종료 후 ‘사후 검증’ 탭에 표시됩니다.";
    return;
  }
  const a = d.analysis;
  $("#anEmpty").hidden = true; $("#anBody").hidden = false;
  $("#kEq").textContent = a.equity !== null ? pct(a.equity) : "숨김";
  $("#kPo").textContent = a.to_call_bb > 0 ? pct(a.pot_odds) : "—";
  $("#kCall").textContent = a.to_call_bb > 0 ? fmt(a.to_call_bb) + "BB" : "—";
  const best = a.actions ? a.actions.find((x) => x.key === a.engine_action) : null;
  $("#kEngine").textContent = best ? best.label : "숨김";

  const fl = [];
  (a.flags.wide_range_seats || []).forEach((s) => fl.push(`<span class="flag warn">${NAMES[s]} 추정 범위 넓음</span>`));
  (a.flags.low_confidence_seats || []).forEach((s) => fl.push(`<span class="flag bad">${NAMES[s]} 추정 신뢰도 낮음</span>`));
  if (a.opinion_action) {
    const op = a.actions ? a.actions.find((x) => x.key === a.opinion_action) : null;
    fl.push(a.conflict ? `<span class="flag bad">판단 충돌 · 팟오즈 기준선: ${op ? op.label : a.opinion_action}</span>`
      : `<span class="flag good">기준선(팟오즈)과 판단 일치</span>`);
  }
  $("#flags").innerHTML = fl.join("");

  // EV bars
  if (a.actions) {
    const vals = a.actions.map((x) => x.ev_bb);
    const mn = Math.min(0, ...vals), mx = Math.max(0, ...vals), span = mx - mn || 1;
    const z = ((0 - mn) / span) * 100;
    $("#evBars").innerHTML = a.actions.map((x) => {
      const l = ((Math.min(0, x.ev_bb) - mn) / span) * 100, w = (Math.abs(x.ev_bb) / span) * 100;
      const resp = x.responses && x.responses.length
        ? `<div class="resp">모두 폴드 ${pct(x.comp.p_af, 0)}${x.comp.af_rollout != null ? ` (롤아웃 ${x.comp.af_count}/${x.comp.rollout_runs}번)` : ""} · 콜 ${pct(x.comp.p_c, 0)} · 레이즈 ${pct(x.comp.p_r, 0)} · 콜 범위 대비 승률 ${pct(x.comp.eq_c, 0)}</div>` : "";
      return `<div class="evrow ${x.key === a.engine_action ? "best" : ""}">
        <div class="lb" title="${x.label}">${x.label}</div>
        <div class="track"><div class="zero" style="left:${z}%"></div><div class="bar ${x.ev_bb >= 0 ? "pos" : ""}" style="left:${l}%;width:${Math.max(w, .5)}%"></div></div>
        <div class="val">${sgn(x.ev_bb)}</div>${resp}</div>`;
    }).join("");
  } else $("#evBars").innerHTML = `<div class="muted">EV 표시가 꺼져 있습니다 (설정 → 표시 항목)</div>`;

  // ranges
  if (a.ranges) {
    const seats = Object.keys(a.ranges);
    if (!seats.includes(String(selOpp))) selOpp = seats[0];
    $("#oppChips").innerHTML = seats.map((s) => `<button data-s="${s}" class="${String(selOpp) === s ? "on" : ""}">${NAMES[s]} · ${a.ranges[s].position}</button>`).join("");
    $$("#oppChips button").forEach((b) => b.onclick = () => { selOpp = b.dataset.s; renderDecision(d); });
    renderRange(a.ranges[selOpp]);
  } else { $("#oppChips").innerHTML = ""; $("#grid13").innerHTML = ""; $("#dist").innerHTML = `<div class="muted">범위 표시가 꺼져 있습니다</div>`; }
  $("#timing").textContent = `분석+설명 계산 ${d.timing.total_s}s (분석 ${d.timing.analysis_s}s)`;
  renderExplanation(d.explanation);
}

function gridHTML(grid, actualLabel) {
  let h = "";
  for (let r = 0; r < 13; r++) for (let c = 0; c < 13; c++) {
    const v = grid[r][c], lab = META.grid_labels[r][c];
    const bg = `rgba(47,93,138,${(0.06 + 0.94 * v).toFixed(3)})`;
    const col = v > 0.55 ? "#fff" : "";
    h += `<div class="${lab === actualLabel ? "actual" : ""}" style="background:${v > 0.005 ? bg : "#fff"};color:${col}" title="${lab} ${(v * 100).toFixed(0)}">${lab}</div>`;
  }
  return h;
}

function renderRange(r) {
  $("#grid13").innerHTML = gridHTML(r.grid);
  const d = r.dist;
  let h = `<div class="muted" style="margin-bottom:6px">엔트로피 ${r.entropy} ${r.wide ? "· <b style='color:var(--warn)'>추정 범위 넓음</b>" : ""} ${r.low_confidence ? "· <b style='color:var(--bad)'>신뢰도 낮음</b>" : ""}</div>`;
  if (d.classes) {
    const mx = Math.max(...Object.values(d.classes), 0.001);
    h += Object.entries(d.classes).map(([k, v]) => `<div class="drow"><span>${k}</span><span class="t"><i style="width:${(v / mx) * 100}%"></i></span><span class="n">${pct(v, 0)}</span></div>`).join("");
    h += `<div class="drow"><span>드로우 보유</span><span class="t"><i style="width:${d.draw * 100}%;background:var(--warn)"></i></span><span class="n">${pct(d.draw, 0)}</span></div>`;
  } else {
    h += `<div class="muted">상위 핸드 유형 (조합 확률 합)</div>` + d.top_types.map(([k, v]) => `<div class="drow"><span>${k}</span><span class="t"><i style="width:${Math.min(100, v * 600)}%"></i></span><span class="n">${pct(v, 1)}</span></div>`).join("");
  }
  $("#dist").innerHTML = h;
}

/* ---------------------------------------------------------------- explanation */
function explHTML(e) {
  const s = e.sections;
  const rows = [["결론", s["결론"], "concl"], ["근거 수치", s["근거 수치"], ""], ["설명", s["설명"], ""]];
  if (s["의견"]) rows.push(["LLM 의견 (분리)", s["의견"], "op"]);
  return rows.filter((r) => r[1]).map(([k, v, c]) => `<div class="sec ${c}"><div class="sk">${k}</div><div class="sv">${esc(v)}</div></div>`).join("")
    + `<div class="src">생성: ${e.source}${e.log && e.log.fallback ? " (LLM 검증 실패/지연 → 템플릿 대체)" : ""} · ${e.settings.prompt_style} · 정보량 ${e.settings.info_level} · 의견 ${e.settings.separate_opinion ? "분리" : "혼합"}${e.log && e.log.error ? " · " + esc(e.log.error).slice(0, 80) : ""}</div>`;
}
function verifyHTML(v) {
  return `<div class="verify ${v.passed ? "" : "fail"}">
    <b>${v.passed ? "검증 통과" : "검증 실패"}</b> ·
    수치 일치 <b>${v.numbers_matched}/${v.numbers_found}</b> (${pct(v.match_rate, 0)}) ·
    결론 ${v.conclusion_ok ? "일치" : `<b>불일치</b> (설명: ${v.conclusion_kind || "?"} / 엔진: ${v.engine_kind})`}
    ${v.unsupported.length ? `<br>근거 없는 수치: <b>${v.unsupported.join(", ")}</b>` : ""}
    ${v.logic_issues.length ? `<br>논리 오류: ${v.logic_issues.join("; ")}` : ""}</div>`;
}
const esc = (s) => String(s ?? "").replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

function renderExplanation(e) {
  if (!e) { $("#exEmpty").textContent = "설명 표시가 꺼져 있습니다 (설정 → 표시 항목)."; return; }
  $("#exEmpty").hidden = true; $("#exBody").hidden = false;
  $("#explCard").innerHTML = explHTML(e);
  $("#verifyBox").outerHTML = `<div id="verifyBox">${verifyHTML(e.verify)}</div>`;
  $("#promptView").textContent = `[system]\n${e.prompt.system}\n\n[user]\n${e.prompt.user}`;
  $("#rxStyle").value = e.settings.prompt_style; $("#rxInfo").value = String(e.settings.info_level);
  $("#rxSep").value = String(e.settings.separate_opinion); $("#rxGen").value = e.settings.generator;
}

$("#btnRegen").onclick = async () => {
  const body = { prompt_style: $("#rxStyle").value, info_level: +$("#rxInfo").value,
    separate_opinion: $("#rxSep").value === "true", generator: $("#rxGen").value };
  try {
    const e = await api("/api/explain/regenerate", { method: "POST", body: JSON.stringify(body) });
    variants.unshift(e);
    $("#variants").innerHTML = variants.map((v) => `<div class="variant"><div class="vh"><span>${v.settings.prompt_style} · 정보량 ${v.settings.info_level} · 의견 ${v.settings.separate_opinion ? "분리" : "혼합"} · ${v.source}</span><span>${v.verify.passed ? "통과" : "실패"} · 수치 ${v.verify.numbers_matched}/${v.verify.numbers_found}</span></div><pre>${esc(v.text)}</pre></div>`).join("");
  } catch (err) { alertMsg(err); }
};

$$(".cf-btns .btn").forEach((b) => b.onclick = async () => {
  try {
    const r = await api("/api/explain/counterfactual", { method: "POST", body: b.dataset.cf });
    const p = r.perturbation;
    const what = p.d_equity ? `승률 ${p.d_equity > 0 ? "+" : ""}${p.d_equity * 100}%p` : `폴드 확률 ×${p.fold_scale}`;
    const html = `<div class="cfres"><b>${what}</b> → 엔진: ${r.original_engine} ⇒ <b>${r.new_engine}</b> ${r.engine_changed ? "(변경)" : "(유지)"}<br>
      설명 결론 ${r.explanation_changed ? "변경" : "유지"} · <b style="color:${r.consistent ? "var(--good)" : "var(--bad)"}">${r.consistent ? "일관성 있음" : "일관성 없음"}</b>
      <details><summary class="muted">새 설명 보기</summary><pre style="white-space:pre-wrap;font-family:var(--sans)">${esc(r.explanation.text)}</pre></details></div>`;
    $("#cfOut").insertAdjacentHTML("afterbegin", html);
  } catch (err) { alertMsg(err); }
});

/* ---------------------------------------------------------------- review */
async function loadReview() {
  const r = await api("/api/review/last");
  const ds = r.decisions;
  if (!ds.length) { $("#rvEmpty").hidden = false; $("#rvEmpty").textContent = "이번 핸드에는 내 결정 지점이 없었습니다 (예: 빅블라인드에서 모두 폴드)."; $("#rvBody").innerHTML = ""; return; }
  $("#rvEmpty").hidden = true;
  const totalErr = ds.reduce((a, d) => a + d.equity_error ** 2, 0) / ds.length;
  let h = `<div class="kv">핸드 #${ds[0].hand_no} · 결정 ${ds.length}개 · 승률 RMSE ${Math.sqrt(totalErr).toFixed(3)} · 엔진과 같은 판단 ${ds.filter((d) => d.same_as_engine).length}/${ds.length}</div>`;
  h += ds.map((d) => {
    const e = d.explanation;
    return `<div class="dp">
      <div class="dp-h"><span class="st">${STREET_KO[d.street]} ${d.board.length ? "· " + d.board.join(" ") : ""}</span>
        <span class="flag ${d.same_as_engine ? "good" : "warn"}">${d.same_as_engine ? "엔진과 일치" : "엔진과 다름"}</span></div>
      <div class="cmp"><div><span class="muted">내 판단</span><b>${d.hero_label}${d.custom_amount_bb ? ` (입력 ${d.custom_amount_bb}BB)` : ""}</b></div>
        <div><span class="muted">엔진 판단</span><b>${d.engine_label}</b></div></div>
      <div class="eqline">추정 승률 ${pct(d.est_equity)} · 실제 패 기준 승률 ${pct(d.true_equity)} · 오차 ${(d.equity_error * 100).toFixed(1)}%p${d.ev_loss_bb ? ` · EV 손실 ${d.ev_loss_bb}BB` : ""}</div>
      ${d.opponents.map((o) => `<div class="opprow"><div class="grid13">${gridHTML(o.grid, o.type)}</div>
        <div><b>${o.name}</b> (${o.position}) 실제 <span class="inline-cards">${o.actual.map((c) => cardHTML(c, "sm")).join("")}</span><br>
        유형 ${o.type}: 추정 확률 ${pct(o.p_type)}${o.class ? `<br>족보 ${o.class}: 추정 확률 ${pct(o.p_class)}` : ""}<br>
        범위 내 강도 백분위 ${pct(o.strength_pct_in_range, 0)} ${o.wide ? "· 추정 범위 넓음" : ""}</div></div>`).join("")}
      ${e ? `<details style="margin-top:8px"><summary class="muted">당시 설명 (${e.verify.passed ? "검증 통과" : "검증 실패"})</summary><pre style="white-space:pre-wrap;font-family:var(--sans);font-size:12px">${esc(e.text)}</pre></details>` : ""}
    </div>`;
  }).join("");
  $("#rvBody").innerHTML = h;
}

/* ---------------------------------------------------------------- ledger */
function renderLedger(L) {
  if (!L) return;
  $("#sessMeta").textContent = `session ${L.session_id} · seed ${L.seed}`;
  const rows = L.rows.map((r) => `<tr><td>${r.name}</td><td>${r.style ?? "—"}</td><td>${fmt(r.stack_bb)}</td>
    <td class="${r.net_bb >= 0 ? "pos-v" : "neg-v"}">${sgn(r.net_bb)}</td><td>${fmt(r.bb_per_100)}</td><td>${fmt(r.topups_bb)}</td></tr>`).join("");
  const c = L.hero_curve;
  let spark = "";
  if (c.length > 1) {
    const mn = Math.min(0, ...c), mx = Math.max(0, ...c), sp = mx - mn || 1;
    const pts = c.map((v, i) => `${(i / (c.length - 1)) * 100},${90 - ((v - mn) / sp) * 80 - 5}`).join(" ");
    const zy = 90 - ((0 - mn) / sp) * 80 - 5;
    spark = `<svg class="spark" viewBox="0 0 100 90" preserveAspectRatio="none"><line x1="0" x2="100" y1="${zy}" y2="${zy}" stroke="#d4d1c8" stroke-dasharray="2" vector-effect="non-scaling-stroke"/><polyline fill="none" stroke="#2f5d8a" stroke-width="2" vector-effect="non-scaling-stroke" points="${pts}"/></svg>`;
  }
  $("#ledgerBody").innerHTML = `<div class="kv">진행 핸드 ${L.hands} · 승패는 스택과 별도로 누적 (오토 톱업 금액은 수익에서 제외)</div>
    <h4>나의 누적 결과 (BB)</h4>${spark || `<div class="muted">2핸드 이상 진행하면 그래프가 표시됩니다</div>`}
    <table class="ledger"><thead><tr><th>좌석</th><th>성향</th><th>스택</th><th>누적</th><th>bb/100</th><th>톱업</th></tr></thead><tbody>${rows}</tbody></table>
    <div class="kv" style="margin-top:10px">로그 파일: ${L.log_file ?? "(비활성)"}<br>세션 ${L.session_id} · seed ${L.seed}</div>`;
}

/* ---------------------------------------------------------------- tabs */
$$("#tabs button").forEach((b) => b.onclick = () => {
  $$("#tabs button").forEach((x) => x.classList.toggle("on", x === b));
  $$(".tab").forEach((t) => t.classList.toggle("on", t.id === "tab-" + b.dataset.tab));
});

/* ---------------------------------------------------------------- settings drawer */
const SCHEMA = [
  ["모드 · 표시 항목", "실시간 분석: 매 턴 힌트 표시 / 사후 검증: 힌트 없이 플레이 후 비교", [
    ["mode.play_mode", "플레이 모드", "select", [["realtime", "실시간 분석"], ["review", "사후 검증"]]],
    ["mode.show_range", "상대 범위 표시", "bool"], ["mode.show_equity", "승률 표시", "bool"],
    ["mode.show_ev", "행동별 EV 표시", "bool"], ["mode.show_explanation", "설명 표시", "bool"],
  ]],
  ["게임", "스택은 캐시 게임처럼 이어지며 기준 미만이면 자동 충전", [
    ["game.start_stack_bb", "시작 스택 (BB)", "num"], ["game.small_blind_bb", "스몰 블라인드 (BB)", "num"],
    ["game.auto_topup", "오토 톱업", "bool"], ["game.topup_below_bb", "톱업 기준 (BB 미만)", "num"],
    ["game.reset_stacks_each_hand", "매 핸드 스택 초기화 (RQ2 조건)", "bool"],
    ["game.seed", "시드 (빈칸=무작위)", "seed"],
  ]],
  ["AI 상대 (봇)", "엔진은 봇 성향을 모른 채 판단합니다. 변형 강도 0 = 기본 봇과 동일", [
    ["bots.policy", "봇 종류", "select", [["rule", "규칙 봇 (아래 성향 사용)"], ["learned", "학습 봇 (프로 흉내 + 아래 성향)"]]],
    ["bots", "", "bots"], ["bots.reveal_styles", "화면에 성향 표시", "bool"], ["bots.think_ms", "봇 행동 간격 (ms)", "num"],
  ]],
  ["분석 엔진 (①~③)", "범위 추정 · 승률 시뮬레이션 · 폴드 확률 기반 EV", [
    ["analysis.equity_sims", "승률 시뮬레이션 횟수", "num"], ["analysis.ev_sims", "베팅 후보별 시뮬레이션", "num"],
    ["analysis.bet_sizes", "베팅 크기 후보 (팟 비율, 쉼표)", "list"],
    ["analysis.preflop_open_bb", "프리플롭 오픈 크기 (BB, 쉼표)", "list"], ["analysis.preflop_reraise_mult", "프리플롭 재레이즈 배수 (쉼표)", "list"], ["analysis.include_allin", "올인 후보 포함", "bool"],
    ["analysis.range_model", "상대 범위 모델", "select", [["learned", "학습 MLP"], ["rule", "규칙"]]],
    ["analysis.fold_model", "상대 폴드 확률 모델", "select", [["rule", "규칙"], ["learned", "학습 LightGBM (사람 데이터)"]]],
    ["analysis.range_temperature", "범위 추정 완만함 T", "num"], ["analysis.equity_realization", "승률 실현 계수", "num"],
    ["analysis.wide_range_entropy", "‘추정 범위 넓음’ 기준 (엔트로피)", "num"],
    ["analysis.low_conf_raises", "‘신뢰도 낮음’ 레이즈 수", "num"], ["analysis.low_conf_stack_bb", "‘신뢰도 낮음’ 유효 스택 (BB)", "num"],
  ]],
  ["설명 (④~⑤)", "LLM 사용 시 서버 환경변수 LLM_BASE_URL · LLM_API_KEY · LLM_MODEL 필요", [
    ["explain.generator", "생성기", "select", [["template", "template (계산값 기반)"], ["llm", "llm (OpenAI 호환 API)"]]],
    ["explain.prompt_style", "프롬프트 방식 (RQ3)", "select", [["free", "free (기본 자연어)"], ["basic", "basic (구조화)"], ["numbers_first", "numbers_first"], ["step_by_step", "step_by_step"], ["json", "json"]]],
    ["explain.info_level", "정보량 (RQ3)", "select", [[0, "0단계 (상황+결론만)"], [1, "1단계"], [2, "2단계"], [3, "3단계"]]],
    ["explain.separate_opinion", "엔진 설명 / LLM 의견 분리 (RQ4)", "bool"],
    ["explain.opinion_source", "LLM 자체 판단 출처", "select", [["potodds", "팟오즈 기준선"], ["llm", "LLM에 별도 질의"], ["none", "사용 안 함"]]],
    ["explain.llm_timeout_s", "LLM 제한 시간 (초)", "num"], ["explain.max_retries", "검증 실패 시 재생성 횟수", "num"],
    ["explain.number_tolerance_pp", "수치 검증 허용 오차 (%p)", "num"],
    ["explain.number_tolerance_bb", "수치 검증 허용 오차 (BB)", "num"],
  ]],
  ["로그", "결정 지점·핸드·설명 평가를 JSONL로 저장", [["log.enabled", "로그 저장", "bool"]]],
];
const getp = (o, p) => p.split(".").reduce((a, k) => a?.[k], o);
const setp = (o, p, v) => { const ks = p.split("."); const last = ks.pop(); ks.reduce((a, k) => a[k], o)[last] = v; };

function buildForm() {
  const f = $("#cfgForm");
  f.innerHTML = SCHEMA.map(([title, desc, fields]) => `<fieldset><legend>${title}</legend><div class="fdesc">${desc}</div>${fields.map(fieldHTML).join("")}</fieldset>`).join("");
}
function fieldHTML([path, label, type, opts]) {
  const v = getp(CFG, path);
  if (type === "bots") {
    return CFG.bots.seats.map((s, i) => `<div class="botrow"><span>${NAMES[i + 1]}</span>
      <select data-bot="${i}" data-k="style">${["base", "tight", "loose", "aggressive"].map((x) => `<option value="${x}" ${s.style === x ? "selected" : ""}>${{ base: "기본", tight: "타이트", loose: "루즈", aggressive: "공격적" }[x]}</option>`).join("")}</select>
      <input type="number" step="0.1" min="0" max="1" data-bot="${i}" data-k="strength" value="${s.strength}" title="변형 강도"></div>`).join("");
  }
  let inp;
  if (type === "bool") inp = `<input type="checkbox" data-p="${path}" data-t="bool" ${v ? "checked" : ""}>`;
  else if (type === "select") inp = `<select data-p="${path}" data-t="${typeof opts[0][0] === "number" ? "num" : "str"}">${opts.map(([o, l]) => `<option value="${o}" ${String(v) === String(o) ? "selected" : ""}>${l}</option>`).join("")}</select>`;
  else if (type === "list") inp = `<input type="text" data-p="${path}" data-t="list" value="${v.join(", ")}">`;
  else if (type === "seed") inp = `<input type="number" data-p="${path}" data-t="seed" value="${v ?? ""}">`;
  else inp = `<input type="number" step="any" data-p="${path}" data-t="num" value="${v}">`;
  return `<label class="f"><span>${label}</span>${inp}</label>`;
}
function readForm() {
  const c = structuredClone(CFG);
  $$("#cfgForm [data-p]").forEach((el) => {
    const t = el.dataset.t; let v;
    if (t === "bool") v = el.checked;
    else if (t === "num") v = Number(el.value);
    else if (t === "list") v = el.value.split(",").map((x) => Number(x.trim())).filter((x) => x > 0);
    else if (t === "seed") v = el.value === "" ? null : Number(el.value);
    else v = el.value;
    setp(c, el.dataset.p, v);
  });
  $$("#cfgForm [data-bot]").forEach((el) => {
    const s = c.bots.seats[+el.dataset.bot];
    s[el.dataset.k] = el.dataset.k === "strength" ? Number(el.value) : el.value;
  });
  return c;
}
function openDrawer(open) { $("#drawer").hidden = !open; $("#drawerBg").hidden = !open; if (open) buildForm(); }
$("#btnSettings").onclick = () => openDrawer(true);
$("#btnCloseDrawer").onclick = () => openDrawer(false);
$("#drawerBg").onclick = () => openDrawer(false);
async function applyCfg(restart) {
  try {
    const c = readForm();
    const p = await api(`/api/config?restart=${restart}`, { method: "PUT", body: JSON.stringify(c) });
    CFG = c; openDrawer(false); updateModePill();
    if (restart) { $("#feed").innerHTML = ""; feed("새 세션 시작 (설정 적용)", "st"); clearDecisionPanels(); $("#rvBody").innerHTML = ""; $("#rvEmpty").hidden = false; }
    LAST = p; renderTable(p.state); renderActionBar(p); renderDecision(p.decision); renderLedger(p.ledger);
  } catch (e) { alert("설정 오류: " + e.message); }
}
$("#btnCfgNew").onclick = () => applyCfg(true);
$("#btnCfgKeep").onclick = () => applyCfg(false);
$("#btnCfgDefault").onclick = async () => {
  const p = await api("/api/config/reset", { method: "POST" });
  CFG = p.config; buildForm(); updateModePill();
};
$("#btnExport").onclick = () => { window.location = "/api/log/export"; };
function updateModePill() { $("#modePill").textContent = CFG.mode.play_mode === "realtime" ? "실시간 분석 모드" : "사후 검증 모드"; }

window.addEventListener("resize", () => { if (LAST && LAST.state) renderTable(LAST.state); });

/* ---------------------------------------------------------------- boot */
(async function boot() {
  [CFG, META] = await Promise.all([api("/api/config"), api("/api/meta")]);
  updateModePill();
  const p = await api("/api/state");
  LAST = p;
  renderTable(p.state); renderActionBar(p); renderDecision(p.decision); renderLedger(p.ledger);
})();

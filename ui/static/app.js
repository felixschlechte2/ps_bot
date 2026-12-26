// Frontend for the local Photosynthesis server. All text comes from DE (de.js).
"use strict";

const HEX = 34;  // hex radius in SVG units
const SUN_DISTANCE = HEX * 7.8;  // distance of the sun (and its track) from the center
const SQRT3 = Math.sqrt(3);
// Must match kDirs in engine/include/ps/board.hpp (shadow direction per sun position).
const DIRS = [[1, 0], [1, -1], [0, -1], [-1, 0], [-1, 1], [0, 1]];
const SVG_NS = "http://www.w3.org/2000/svg";

let state = null;
let selected = null;  // selected cell id
let botTimer = null;

const $ = (id) => document.getElementById(id);

// --- Server ------------------------------------------------------------------

async function api(path, body) {
  const options = body === undefined
    ? {}
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || res.statusText);
  return data;
}

async function update(path, body) {
  try {
    state = await api(path, body);
    selected = null;
    render();
  } catch (e) {
    toast(`${DE.error}: ${e.message}`);
  }
}

function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, 3500);
}

// --- Helpers -----------------------------------------------------------------

// The drawing is mirrored horizontally so that the sun (which follows DIRS)
// moves clockwise as in the real game. Rules are unaffected: the board is
// mirror-symmetric.
function pixel(q, r) {
  return [-HEX * SQRT3 * (q + r / 2), HEX * 1.5 * r];
}

function hexPoints(x, y, radius) {
  const pts = [];
  for (let i = 0; i < 6; i++) {
    const a = Math.PI / 180 * (60 * i - 30);
    pts.push(`${(x + radius * Math.cos(a)).toFixed(1)},${(y + radius * Math.sin(a)).toFixed(1)}`);
  }
  return pts.join(" ");
}

// Readable cell names: rows A..G from top to bottom, columns numbered from the
// left (on screen, i.e. by descending q because of the mirrored drawing).
function cellLabels(cells) {
  const labels = {};
  const rows = {};
  for (const c of cells) (rows[c.r] ||= []).push(c);
  for (const r of Object.keys(rows).map(Number).sort((a, b) => a - b)) {
    rows[r].sort((a, b) => b.q - a.q).forEach((c, i) => {
      labels[c.id] = String.fromCharCode(65 + r + 3) + (i + 1);
    });
  }
  return labels;
}

function el(tag, attrs = {}, text) {
  const ns = ["svg", "polygon", "circle", "text", "g", "line", "path", "rect"].includes(tag) ? SVG_NS : null;
  const node = ns ? document.createElementNS(ns, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

// Name of player p: the name given in the new-game dialog, else the colour.
function playerName(p) {
  return state.settings.names?.[p] || DE.playerNames[p];
}

function playerColor(p) {
  return `var(--p${p})`;
}

function isHumanTurn() {
  return state.current_seat === "human";
}

function legalFrom(cellId) {
  return state.legal.filter((a) =>
    (a.kind === "plant" && a.args[0] === cellId) ||
    ((a.kind === "grow" || a.kind === "harvest") && a.args[0] === cellId));
}

// --- Rendering ---------------------------------------------------------------

function render() {
  renderStatus();
  renderBoard();
  renderActions();
  renderPlayers();
  renderPiles();
  renderLog();
  renderAnalysis();
  renderChances();
  $("debug").textContent = JSON.stringify(
    { ...state, cells: undefined, log: undefined, legal: state.legal.map((a) => a.id) }, null, 1);
  $("btn-undo").disabled = !state.can_undo;
  $("btn-bot").disabled = !(state.current_seat && state.current_seat !== "human");
  $("btn-analyse").disabled = state.phase === "game_over";
  scheduleBot();
}

function renderStatus() {
  const s = $("status");
  s.replaceChildren();
  const total = state.rules.num_rounds;
  const add = (text, cls) => s.appendChild(el("span", cls ? { class: cls } : {}, text));
  if (state.phase === "game_over") {
    const names = state.winners.map((p) => playerName(p)).join(", ");
    add(DE.winner(names), "over");
    state.players.forEach((p, i) => add(DE.scoreLine(playerName(i), p.final_score)));
    return;
  }
  if (state.phase === "setup") {
    add(DE.phase.setup);
  } else {
    add(DE.round(state.round + 1, total));
    add(DE.revolution(Math.floor(state.round / 6) + 1, total / 6));
    add(DE.sun(state.sun));
    add(DE.firstPlayer(playerName(state.first_player)));
  }
  const p = state.current_player;
  add(DE.onTurn(playerName(p), DE.seatNames[state.current_seat]), "turn");
}

function renderBoard() {
  const svg = $("board");
  svg.replaceChildren();
  // Tight view box around the sun track (sun positions lie at 0°, ±60°, 180°,
  // ±120°, so the track is wider than tall).
  const ex = SUN_DISTANCE + HEX * 0.9;
  const ey = SUN_DISTANCE * Math.sin(Math.PI / 3) + HEX * 1.2;
  svg.setAttribute("viewBox", `${-ex} ${-ey} ${2 * ex} ${2 * ey}`);

  const labels = cellLabels(state.cells);
  const showShadows = $("chk-shadows").checked;
  const human = isHumanTurn();
  const targets = new Set();
  const clickable = new Set();
  if (human && state.phase === "setup") {
    state.legal.forEach((a) => { targets.add(a.args[0]); clickable.add(a.args[0]); });
  } else if (human && state.phase === "life_cycle") {
    state.legal.forEach((a) => { if (a.kind !== "buy" && a.kind !== "end") clickable.add(a.args[0]); });
    if (selected !== null) {
      legalFrom(selected).filter((a) => a.kind === "plant").forEach((a) => {
        targets.add(a.args[1]);
        clickable.add(a.args[1]);
      });
    }
  }

  drawSun(svg);

  for (const c of state.cells) {
    const [x, y] = pixel(c.q, c.r);
    const classes = ["cell"];
    if (clickable.has(c.id)) classes.push("clickable");
    if (targets.has(c.id)) classes.push("target");
    if (c.id === selected) classes.push("selected");
    if (c.locked) classes.push("locked");
    const hex = el("polygon", {
      points: hexPoints(x, y, HEX - 1),
      class: classes.join(" "),
      fill: `var(--soil-${c.leaves})`,
    });
    hex.addEventListener("click", () => onCellClick(c));
    svg.appendChild(hex);

    if (showShadows && c.shadow > 0) {
      svg.appendChild(el("polygon", {
        points: hexPoints(x, y, HEX - 2),
        class: "shade",
        fill: `rgba(20, 30, 40, ${0.14 + 0.12 * c.shadow})`,
      }));
      // Shadow height: dark square badge.
      const bx = x - HEX * 0.5;
      const by = y - HEX * 0.42;
      svg.appendChild(el("rect", { x: bx - 6.5, y: by - 6.5, width: 13, height: 13, rx: 2.5, class: "shadow-badge" }));
      svg.appendChild(el("text", { x: bx, y: by + 3.6, class: "shadow-num", "text-anchor": "middle" },
        String(c.shadow)));
    }
    svg.appendChild(el("text", { x, y: y + HEX * 0.72, class: "label", "text-anchor": "middle" }, labels[c.id]));
    if (c.piece) drawPiece(svg, x, y, c.piece);
  }
  drawSunArrows(svg);
}

// Where the sun stands for a sun position: opposite to its shadow direction.
function sunPoint(position, distance) {
  const [dq, dr] = DIRS[position];
  const [dx, dy] = pixel(dq, dr);
  const len = Math.hypot(dx, dy);
  return [-dx / len * distance, -dy / len * distance];
}

function drawSun(svg) {
  // Track of all 6 sun positions; the start position is marked.
  for (let p = 0; p < DIRS.length; p++) {
    const [x, y] = sunPoint(p, SUN_DISTANCE);
    const isStart = p === 0;
    svg.appendChild(el("circle", {
      cx: x, cy: y, r: isStart ? 9 : 6, class: isStart ? "sun-start" : "sun-track",
    }));
    if (isStart) {
      svg.appendChild(el("text", { x, y: y + HEX * 1.05, class: "sun-start-label", "text-anchor": "middle" },
        DE.sunStart));
    }
  }
  const [sx, sy] = sunPoint(state.sun, SUN_DISTANCE);
  const g = el("g");
  for (let i = 0; i < 8; i++) {
    const a = i * Math.PI / 4;
    g.appendChild(el("line", {
      x1: sx + Math.cos(a) * 18, y1: sy + Math.sin(a) * 18,
      x2: sx + Math.cos(a) * 28, y2: sy + Math.sin(a) * 28, class: "sun-ray",
    }));
  }
  g.appendChild(el("circle", { cx: sx, cy: sy, r: 15, class: "sun" }));
  svg.appendChild(g);
}

// Yellow arrows in front of every row of spaces on the sun side, pointing in
// the direction the light travels (= the shadow direction DIRS[sun]).
function drawSunArrows(svg) {
  const [dq, dr] = DIRS[state.sun];
  const [px, py] = pixel(dq, dr);
  const len = Math.hypot(px, py);
  const ux = px / len, uy = py / len;  // light direction on screen
  const vx = -uy, vy = ux;             // perpendicular
  const onBoard = new Set(state.cells.map((c) => `${c.q},${c.r}`));
  for (const c of state.cells) {
    // First space of a row as seen from the sun: its sun-side neighbour is off the board.
    if (onBoard.has(`${c.q - dq},${c.r - dr}`)) continue;
    const [cx, cy] = pixel(c.q, c.r);
    const tip = HEX * 1.0;    // distance of the arrow tip from the space center
    const tail = HEX * 1.7;   // distance of the arrow tail
    const head = HEX * 0.38, headW = HEX * 0.26, shaftW = HEX * 0.09;
    const at = (d, w) => `${(cx - ux * d + vx * w).toFixed(1)},${(cy - uy * d + vy * w).toFixed(1)}`;
    const points = [
      at(tip, 0), at(tip + head, headW), at(tip + head, shaftW), at(tail, shaftW),
      at(tail, -shaftW), at(tip + head, -shaftW), at(tip + head, -headW),
    ].join(" ");
    svg.appendChild(el("polygon", { points, class: "sun-arrow" }));
  }
}

function drawPiece(svg, x, y, piece) {
  const fill = playerColor(piece.owner);
  if (piece.size === 0) {
    svg.appendChild(el("circle", { cx: x, cy: y - 2, r: 6, class: "piece", fill }));
    return;
  }
  // Trees as stacked tiers: 1 tier = small, 2 = medium, 3 = large.
  const base = y + HEX * 0.3;
  const tierHeight = 13, tierStep = 7.5;
  const baseWidth = [0, 15, 18, 21][piece.size];
  for (let i = 0; i < piece.size; i++) {
    const bottom = base - i * tierStep;
    const w = baseWidth - i * 4;
    svg.appendChild(el("polygon", {
      points: `${x},${bottom - tierHeight} ${x - w / 2},${bottom} ${x + w / 2},${bottom}`,
      class: "piece",
      fill,
    }));
  }
}

function renderActions() {
  const box = $("actions");
  box.replaceChildren();
  if (state.phase === "game_over") return;
  if (!isHumanTurn()) {
    box.appendChild(el("span", { class: "hint" }, DE.botThinking));
    return;
  }
  if (state.phase === "setup") return;

  if (selected !== null) {
    const labels = cellLabels(state.cells);
    const piece = state.cells[selected].piece;
    box.appendChild(el("span", {}, DE.selected(labels[selected], DE.sizeNames[piece.size])));
    for (const a of legalFrom(selected)) {
      if (a.kind === "grow") {
        const b = el("button", {}, DE.grow(state.rules.grow_cost[piece.size]));
        b.onclick = () => update("/api/action", { action: a.id });
        box.appendChild(b);
      } else if (a.kind === "harvest") {
        const b = el("button", {}, DE.harvest(state.rules.harvest_cost));
        b.onclick = () => update("/api/action", { action: a.id });
        box.appendChild(b);
      }
    }
    if (legalFrom(selected).some((a) => a.kind === "plant")) {
      box.appendChild(el("span", { class: "hint" }, DE.plantHint));
    }
  } else {
    box.appendChild(el("span", { class: "hint" }, DE.yourTurnHint));
  }
  const end = state.legal.find((a) => a.kind === "end");
  if (end) {
    const b = el("button", { class: "primary" }, DE.endTurn);
    b.onclick = () => update("/api/action", { action: end.id });
    box.appendChild(b);
  }
}

function renderPlayers() {
  const box = $("players");
  box.replaceChildren();
  state.players.forEach((p, i) => {
    const div = el("div", { class: "player" + (i === state.current_player ? " current" : "") });
    div.style.setProperty("--pc", playerColor(i));
    const h = el("h3", {}, playerName(i));
    const color = state.settings.names?.[i] ? `${DE.playerNames[i]} · ` : "";
    h.appendChild(el("span", { class: "meta" }, color + DE.seatNames[p.seat]));
    div.appendChild(h);

    div.appendChild(el("div", {}, `${DE.light}: ${p.light} / ${state.rules.light_cap}`));
    const bar = el("div", { class: "light-bar" });
    const fill = el("div");
    fill.style.width = `${100 * p.light / state.rules.light_cap}%`;
    bar.appendChild(fill);
    div.appendChild(bar);

    const cols = el("div", { class: "columns" });
    for (let k = 0; k < 4; k++) {
      const col = el("div", { class: "column" });
      col.appendChild(el("div", {}, DE.sizeNamesPlural[k]));
      const prices = state.rules.prices[k];
      const slots = el("div", { class: "slots" });
      // Occupied slots are always the most expensive ones (bought bottom-up).
      prices.forEach((price, idx) => {
        const filled = idx >= prices.length - p.on_player_board[k];
        slots.appendChild(el("div", { class: "slot" + (filled ? " filled" : "") }, String(price)));
      });
      col.appendChild(el("div", { class: "meta" }, DE.playerBoard));
      col.appendChild(slots);
      col.appendChild(el("div", { class: "avail" }, `${DE.available}: ${p.available[k]}`));
      const buy = state.legal.find((a) => a.kind === "buy" && a.args[0] === k);
      if (i === state.current_player && isHumanTurn() && state.phase === "life_cycle" && p.buy_prices[k] !== null) {
        const b = el("button", {}, DE.buy(DE.sizeNames[k], p.buy_prices[k]));
        b.disabled = !buy;
        if (buy) b.onclick = () => update("/api/action", { action: buy.id });
        col.appendChild(b);
      }
      cols.appendChild(col);
    }
    div.appendChild(cols);
    div.appendChild(el("div", { class: "scoreline" },
      `${DE.tokens}: ${p.score} · ${DE.endScore}: ${p.final_score}`));
    box.appendChild(div);
  });
}

function renderPiles() {
  const box = $("piles");
  box.replaceChildren(el("h3", {}, DE.piles));
  for (const pile of [...state.piles].reverse()) {
    const row = el("div", { class: "pile" });
    row.appendChild(el("span", {}, DE.leaves(pile.leaves)));
    row.appendChild(el("span", {}, pile.remaining.length ? pile.remaining.join(", ") : DE.empty));
    box.appendChild(row);
  }
}

// German description of an action; `size` is the size of the piece on the
// action's cell before it happens (needed for grow).
function describeAction(action, labels, size) {
  const f = DE.logEntry[action.kind];
  switch (action.kind) {
    case "setup": case "harvest": return f(labels[action.args[0]]);
    case "buy": return f(action.args[0]);
    case "plant": return f(labels[action.args[0]], labels[action.args[1]]);
    case "grow": return f(labels[action.args[0]], size);
    default: return f();
  }
}

function renderLog() {
  const list = $("log");
  list.replaceChildren();
  const labels = cellLabels(state.cells);
  // Track piece sizes while replaying the log to describe grow actions.
  const sizes = {};
  for (const entry of state.log) {
    const text = describeAction(entry, labels, sizes[entry.args[0]] ?? 0);
    switch (entry.kind) {
      case "setup": sizes[entry.args[0]] = 1; break;
      case "plant": sizes[entry.args[1]] = 0; break;
      case "grow": sizes[entry.args[0]] = (sizes[entry.args[0]] ?? 0) + 1; break;
      case "harvest": delete sizes[entry.args[0]]; break;
    }
    const li = el("li", {}, `${playerName(entry.player)}: ${text}`);
    li.style.color = entry.kind === "end" ? "var(--muted)" : "";
    list.appendChild(li);
  }
  list.scrollTop = list.scrollHeight;
}

function renderAnalysis() {
  const box = $("analysis");
  box.replaceChildren();
  const turn = state.last_bot_turn;
  if (!turn) {
    box.appendChild(el("div", { class: "hint" }, DE.botAnalysisEmpty));
    return;
  }
  const name = playerName(turn.player);
  const labels = cellLabels(state.cells);
  // One block per decision of the bot's last turn; `size` is the piece size
  // before that decision (sent by the server).
  turn.decisions.forEach((d, i) => {
    const chosen = d.top.find((c) => c.id === d.chosen.id) ?? d.top[0];
    const block = el("div", { class: "decision" });
    block.appendChild(el("div", { class: "chosen" },
      `${i + 1}. ${describeAction(chosen, labels, chosen.size)}`));
    if (d.iterations === 0 && d.top.length === 1) {
      block.appendChild(el("div", { class: "hint" }, DE.onlyMove));
    } else {
      block.appendChild(el("div", { class: "hint" },
        DE.botSearch(name, d.iterations, d.elapsed_ms, d.reused_visits)));
      const list = el("ul");
      for (const c of d.top.slice(0, 3)) {
        list.appendChild(el("li", {}, DE.botCandidate(describeAction(c, labels, c.size), c.visits, c.value)));
      }
      block.appendChild(list);
    }
    box.appendChild(block);
  });
}

function renderChances() {
  const box = $("chances");
  box.replaceChildren(el("h3", {}, DE.chancesTitle));
  const wc = state.win_chances;
  if (!wc) {
    box.appendChild(el("div", { class: "hint" }, DE.chancesEmpty));
    return;
  }
  wc.values.forEach((value, p) => {
    const row = el("div", { class: "chance-row" });
    row.appendChild(el("span", { class: "chance-name" }, playerName(p)));
    const bar = el("div", { class: "chance-bar" });
    const fill = el("div");
    fill.style.width = `${Math.round(100 * value)}%`;
    fill.style.background = playerColor(p);
    bar.appendChild(fill);
    row.appendChild(bar);
    row.appendChild(el("span", { class: "chance-value" }, `${Math.round(100 * value)} %`));
    box.appendChild(row);
  });
  box.appendChild(el("div", { class: "hint" },
    DE.chancesSource(wc.source, playerName(wc.player), wc.round + 1, wc.iterations)));
  const since = state.log.length - wc.move - (wc.source === "bot" ? 1 : 0);
  if (since > 0) box.appendChild(el("div", { class: "hint" }, DE.chancesStale(since)));
  if (wc.top.length) {
    const labels = cellLabels(state.cells);
    box.appendChild(el("div", {}, DE.recommended));
    const list = el("ol");
    for (const c of wc.top) {
      list.appendChild(el("li", {}, DE.botCandidate(describeAction(c, labels, c.size), c.visits, c.value)));
    }
    box.appendChild(list);
  }
}

// --- Interaction -------------------------------------------------------------

function onCellClick(c) {
  if (!isHumanTurn()) return;
  if (state.phase === "setup") {
    const a = state.legal.find((x) => x.kind === "setup" && x.args[0] === c.id);
    if (a) update("/api/action", { action: a.id });
    return;
  }
  if (selected !== null) {
    const plant = legalFrom(selected).find((a) => a.kind === "plant" && a.args[1] === c.id);
    if (plant) {
      update("/api/action", { action: plant.id });
      return;
    }
  }
  selected = (c.id !== selected && legalFrom(c.id).length > 0) ? c.id : null;
  renderBoard();
  renderActions();
}

function scheduleBot() {
  clearTimeout(botTimer);
  if (!$("chk-auto").checked || !state.current_seat || state.current_seat === "human") return;
  botTimer = setTimeout(() => update("/api/bot_step", {}), Number($("rng-speed").value));
}

function openNewGameDialog() {
  const dlg = $("dlg-new");
  $("sel-players").value = String(state.settings.num_players);
  $("sel-revolutions").value = String(state.settings.revolutions);
  $("chk-restriction").checked = state.settings.shadow_restriction;
  $("inp-iterations").value = String(state.settings.mcts_iterations);
  $("inp-az-sims").value = String(state.settings.az_simulations);
  renderSeatInputs(state.settings.seats, state.settings.names);
  dlg.showModal();
}

function renderSeatInputs(current, names) {
  const n = Number($("sel-players").value);
  const box = $("seats");
  box.replaceChildren();
  for (let i = 0; i < n; i++) {
    const label = el("label", {}, DE.playerNames[i]);
    const name = el("input", { id: `name-${i}`, type: "text", maxlength: "20", placeholder: DE.namePlaceholder, "aria-label": DE.nameLabel(DE.playerNames[i]) });
    name.value = names?.[i] ?? "";
    const sel = el("select", { id: `seat-${i}` });
    for (const [value, name] of Object.entries(DE.seatNames)) {
      const opt = el("option", { value }, name);
      if ((current?.[i] ?? (i === 0 ? "human" : "mcts")) === value) opt.selected = true;
      sel.appendChild(opt);
    }
    label.appendChild(name);
    label.appendChild(sel);
    box.appendChild(label);
  }
}

function startNewGame() {
  const n = Number($("sel-players").value);
  const seats = [];
  const names = [];
  for (let i = 0; i < n; i++) { seats.push($(`seat-${i}`).value); names.push($(`name-${i}`).value.trim()); }
  update("/api/new", {
    num_players: n,
    revolutions: Number($("sel-revolutions").value),
    shadow_restriction: $("chk-restriction").checked,
    mcts_iterations: Number($("inp-iterations").value),
    az_simulations: Number($("inp-az-sims").value),
    seats,
    names: names.some((x) => x) ? names : [],
  });
}

async function saveGame() {
  const data = await api("/api/save");
  const blob = new Blob([JSON.stringify(data, null, 1)], { type: "application/json" });
  const a = el("a", { href: URL.createObjectURL(blob), download: "photosynthese-partie.json" });
  a.click();
  URL.revokeObjectURL(a.href);
}

async function loadGame(file) {
  try {
    const data = JSON.parse(await file.text());
    await update("/api/load", data);
  } catch (e) {
    toast(DE.loadFailed);
  }
}

// --- Setup -------------------------------------------------------------------

function initTexts() {
  document.title = DE.title;
  $("title").textContent = DE.title;
  $("btn-new").textContent = DE.newGame;
  $("btn-undo").textContent = DE.undo;
  $("btn-save").textContent = DE.save;
  $("lbl-load").textContent = DE.load;
  $("lbl-shadows").textContent = DE.showShadows;
  $("lbl-auto").textContent = DE.autoBots;
  $("lbl-speed").textContent = DE.botSpeed;
  $("btn-bot").textContent = DE.botStep;
  $("lbl-log").textContent = DE.log;
  $("lbl-debug").textContent = DE.debug;
  $("dlg-title").textContent = DE.newGame;
  $("lbl-players").textContent = DE.players;
  $("lbl-revolutions").textContent = DE.revolutions;
  $("lbl-restriction").textContent = DE.shadowRestriction;
  $("lbl-iterations").textContent = DE.mctsIterations;
  $("lbl-az-sims").textContent = DE.azSimulations;
  $("lbl-analysis").textContent = DE.botAnalysis;
  $("btn-analyse").textContent = DE.analyse;
  $("legend").textContent = DE.boardLegend;
  $("btn-cancel").textContent = DE.cancel;
  $("btn-start").textContent = DE.start;
}

function initEvents() {
  $("btn-new").onclick = openNewGameDialog;
  $("btn-undo").onclick = () => update("/api/undo", { to_human: true });
  $("btn-save").onclick = saveGame;
  $("file-load").onchange = (e) => { if (e.target.files[0]) loadGame(e.target.files[0]); e.target.value = ""; };
  $("chk-shadows").onchange = renderBoard;
  $("chk-auto").onchange = scheduleBot;
  $("btn-bot").onclick = () => update("/api/bot_step", {});
  $("btn-analyse").onclick = async () => {
    const b = $("btn-analyse");
    b.disabled = true;
    b.textContent = DE.analysing;
    await update("/api/analyse", {});
    b.textContent = DE.analyse;
  };
  $("sel-players").onchange = () => {
    const n = Number($("sel-players").value), keep = [];
    for (let i = 0; i < n; i++) keep.push($(`name-${i}`)?.value ?? "");
    renderSeatInputs(null, keep);
  };
  $("dlg-new").addEventListener("close", () => {
    if ($("dlg-new").returnValue === "ok") startNewGame();
  });
}

initTexts();
initEvents();
update("/api/state");

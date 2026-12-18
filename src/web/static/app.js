(() => {
  "use strict";

  const ALL_ACTORS = [
    "saudi_arabia",
    "russia",
    "us_producers_spr",
    "china_soes",
    "eu_iea_bloc",
    "india_asian_refiners",
  ];

  const ANON_ACTOR_NAMES = {
    saudi_arabia: "Swing Exporter A",
    russia: "Sanctioned Exporter B",
    us_producers_spr: "Private Producer & Reserve Bloc C",
    china_soes: "Major Importer & Refining Bloc D",
    eu_iea_bloc: "Consuming & Reserve Bloc E",
    india_asian_refiners: "Swing Refining Hub F",
  };

  const STANCE_LABELS = {
    cut: "Cut supply",
    hold_quota: "Hold quota",
    expand: "Expand supply",
    retaliate: "Retaliate",
    release_spr: "Release reserves",
  };

  const COT_LABELS = {
    managed_money: { label: "Hedge Funds & CTAs", short: "Hedge Funds", color: "#38bdf8" },
    producer: { label: "Producers & Refiners", short: "Producers", color: "#f59e0b" },
    swap_dealer: { label: "Bank Swap Dealers", short: "Swap Dealers", color: "#2dd4bf" },
  };

  const COLORS = {
    green: "#22c55e",
    greenBright: "#4ade80",
    red: "#ef4444",
    redBright: "#f87171",
    accent: "#38bdf8",
    amber: "#f59e0b",
    amberBright: "#fbbf24",
    teal: "#2dd4bf",
    slate: "#cbd5e1",
    muted: "#94a3b8",
    dim: "#64748b",
  };

  const state = {
    bootstrap: null,
    modelAlias: "mock-third",
    mode: "named",
    activeChart: "wti", // "wti" | "crack" | "pnl" | "flows"
    activeTab: "champions",
    isRunning: false,
    baseline: null,
    branch: null,
    selectedWeek: 0,
    branchContext: null,
    playTimer: null,
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  const fmtSigned = (n, d = 2, suffix = "") => `${Number(n) >= 0 ? "+" : ""}${Number(n).toFixed(d)}${suffix}`;
  const fmtSignedDollar = (n, d = 2, suffix = "") => {
    const val = Number(n);
    const sign = val >= 0 ? "+" : "−";
    return `${sign}$${Math.abs(val).toFixed(d)}${suffix}`;
  };
  const fmtIntSigned = (n) => `${Number(n) >= 0 ? "+" : ""}${Math.round(Number(n)).toLocaleString()}`;
  const pnlClass = (v, eps = 0.01) => (v > eps ? "text-pos" : v < -eps ? "text-neg" : "");
  const pnlCardClass = (v, eps = 0.05) => (v > eps ? "card-pos" : v < -eps ? "card-neg" : "");

  // ---------- Init ----------
  async function init() {
    wireEvents();
    appendWelcome();

    try {
      const resp = await fetch("/api/bootstrap");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.bootstrap = data;
      populateHeader(data);
      populateHeroTicker(data);
      populateUcbModal(data.ucb_top_regimes || []);
    } catch (err) {
      $("liveBaselineHint").textContent = `Backend offline: ${err.message}`;
    }
  }

  function friendlyModelLabel(m) {
    if (m.provider === "mock") {
      return m.alias === "mock-third" ? "Fast Demo Mode (Offline)" : `${m.alias} (Offline)`;
    }
    const clean = m.alias.replace(/-v2$/, "").replace(/-5090$/, " (GPU)");
    return m.ready ? `${clean} · Live` : `${clean} · Offline`;
  }

  function populateHeader(data) {
    const lm = data.live_market?.state;
    if (lm) {
      $("liveBaselineHint").textContent =
        `Baseline (${lm.week_date}): WTI $${lm.wti_price.toFixed(2)} · Crack $${lm.crack_spread.toFixed(2)}`;
    }

    const modelSel = $("modelSelect");
    modelSel.innerHTML = "";
    const models = (data.models_info?.models || []).filter(
      (m) => m.prompt_style === "v2" || m.alias === "mock-third" || m.ready
    );
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m.alias;
      opt.textContent = friendlyModelLabel(m);
      modelSel.appendChild(opt);
    }
    state.modelAlias = data.models_info?.recommended_model || "mock-third";
    modelSel.value = state.modelAlias;
    updateModelDot();

    const presetSel = $("presetSelect");
    presetSel.innerHTML = `<option value="">Historical Events…</option>`;
    for (const ev of data.golden_events || []) {
      const opt = document.createElement("option");
      opt.value = ev.event_id;
      const niceName = ev.event_id.replace(/^\d{4}_\d{2}_/, "").replace(/_/g, " ");
      opt.textContent = `${ev.announcement_date.slice(0, 7)} · ${niceName}`;
      presetSel.appendChild(opt);
    }
  }

  function populateHeroTicker(data) {
    const lm = data.live_market?.state;
    if (!lm) return;
    $("heroWti").textContent = `$${lm.wti_price.toFixed(2)}`;
    $("heroCrack").textContent = `$${lm.crack_spread.toFixed(2)}`;
    const invEl = $("heroInv");
    invEl.textContent = `${fmtSigned(lm.distillate_inv_z, 2)}σ`;
    invEl.className = `ticker-val ${lm.distillate_inv_z <= -0.8 ? "text-neg" : lm.distillate_inv_z >= 0.8 ? "text-pos" : ""}`;
    const volEl = $("heroVol");
    volEl.textContent = `${(lm.realized_vol * 100).toFixed(0)}%`;
    volEl.className = `ticker-val ${lm.realized_vol >= 0.45 ? "text-warn" : ""}`;
  }

  function updateModelDot() {
    const found = (state.bootstrap?.models_info?.models || []).find((m) => m.alias === state.modelAlias);
    $("modelStatusDot").className = "status-dot " + (found?.ready ? "ready" : "offline");
  }

  function wireEvents() {
    $("modelSelect").addEventListener("change", (e) => {
      state.modelAlias = e.target.value;
      updateModelDot();
    });

    $("anonCheckbox").addEventListener("change", (e) => {
      state.mode = e.target.checked ? "anonymized" : "named";
      if (state.baseline) renderCanvas();
    });

    $("presetSelect").addEventListener("change", (e) => {
      const ev = (state.bootstrap?.golden_events || []).find((x) => x.event_id === e.target.value);
      if (ev) loadGoldenEvent(ev);
      e.target.value = "";
    });

    $("ucbModalBtn").addEventListener("click", () => $("ucbModal").classList.remove("hidden"));
    $("closeUcbModal").addEventListener("click", () => $("ucbModal").classList.add("hidden"));
    $("ucbModal").addEventListener("click", (e) => {
      if (e.target === $("ucbModal")) $("ucbModal").classList.add("hidden");
    });

    $("clearChatBtn").addEventListener("click", () => {
      stopTimelinePlayback();
      $("chatMessages").innerHTML = "";
      clearBranchContext();
      appendWelcome();
    });

    $("quickPrompts").addEventListener("click", (e) => {
      const chip = e.target.closest(".prompt-chip");
      if (!chip) return;
      $("chatInput").value = chip.dataset.prompt;
      handleChatSubmit();
    });

    document.querySelectorAll(".hero-action").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (state.isRunning) return;
        $("chatInput").value = btn.dataset.prompt;
        handleChatSubmit(true);
      });
    });

    $("chatForm").addEventListener("submit", (e) => {
      e.preventDefault();
      handleChatSubmit();
    });

    $("chatInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleChatSubmit();
      }
    });

    $("cancelBranchBtn").addEventListener("click", clearBranchContext);

    $("forkWeekBtn").addEventListener("click", () => {
      if (state.baseline) activateBranchContext(state.selectedWeek);
    });

    $("clearBranchOverlayBtn").addEventListener("click", () => {
      state.branch = null;
      $("clearBranchOverlayBtn").classList.add("hidden");
      renderCanvas();
    });

    $("playTimelineBtn").addEventListener("click", toggleTimelinePlayback);

    $("chartSwitcher").addEventListener("click", (e) => {
      const btn = e.target.closest(".switch-btn");
      if (!btn) return;
      state.activeChart = btn.dataset.chart;
      $("chartSwitcher").querySelectorAll(".switch-btn").forEach((b) => b.classList.toggle("active", b === btn));
      if (state.baseline) renderMainChart();
    });

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeTab = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        $("panelChampions").classList.toggle("active", state.activeTab === "champions");
        $("panelTraders").classList.toggle("active", state.activeTab === "traders");
        $("panelEngine").classList.toggle("active", state.activeTab === "engine");
      });
    });

    window.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        $("ucbModal").classList.add("hidden");
        return;
      }
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (!state.baseline || state.isRunning) return;
      if (e.key === "ArrowLeft" && state.selectedWeek > 0) {
        stopTimelinePlayback();
        state.selectedWeek -= 1;
        renderCanvas();
      } else if (e.key === "ArrowRight" && state.selectedWeek < state.baseline.weeks.length) {
        stopTimelinePlayback();
        state.selectedWeek += 1;
        renderCanvas();
      }
    });

    window.addEventListener("resize", () => {
      if (state.baseline) renderMainChart();
    });
  }

  // ---------- Timeline Playback ----------
  function toggleTimelinePlayback() {
    if (!state.baseline || !state.baseline.weeks.length || state.isRunning) return;
    if (state.playTimer) {
      stopTimelinePlayback();
      return;
    }
    if (state.selectedWeek >= state.baseline.weeks.length) {
      state.selectedWeek = 0;
      renderCanvas();
    }
    const btn = $("playTimelineBtn");
    btn.classList.add("playing");
    btn.textContent = "❚❚ Pause";
    state.playTimer = window.setInterval(() => {
      if (!state.baseline || state.selectedWeek >= state.baseline.weeks.length) {
        stopTimelinePlayback();
        return;
      }
      state.selectedWeek += 1;
      renderCanvas();
    }, 1050);
  }

  function stopTimelinePlayback() {
    if (state.playTimer) {
      window.clearInterval(state.playTimer);
      state.playTimer = null;
    }
    const btn = $("playTimelineBtn");
    if (btn) {
      btn.classList.remove("playing");
      btn.textContent = "▶ Play";
    }
  }

  // ---------- Mark-to-Market Desk P&L Engine ----------
  /**
   * Computes exact weekly and cumulative mark-to-market P&L (%) for every trader desk
   * matching src/agents/traders.py (_record_weekly_pnl): wk_pnl = pos_active * (wti_next - wti_prev) / wti_prev.
   */
  function computeDeskPnl(run, upToWeek) {
    const personas = state.bootstrap?.personas || [];
    const budgets = Object.fromEntries(personas.map((p) => [p.persona_id, Number(p.risk_budget || 1)]));
    const groups = Object.fromEntries(personas.map((p) => [p.persona_id, p.cot_group]));

    const perPersona = {};
    for (const p of personas) {
      perPersona[p.persona_id] = {
        persona: p,
        weeklyPct: 0,
        cumPct: 0,
        riskBudget: Number(p.risk_budget || 1),
      };
    }

    const maxW = Math.min(upToWeek, run.weeks.length);
    for (let i = 0; i < maxW; i++) {
      const rec = run.weeks[i];
      const wtiPrev = Number(rec.state_t?.wti_price || run.initial_state.wti_price || 1);
      const wtiNext = Number(rec.state_next?.wti_price || wtiPrev);
      const wtiRet = wtiPrev > 0 ? (wtiNext - wtiPrev) / wtiPrev : 0;
      const posActive = rec.trader_positions_next || rec.trader_positions_prev || {};

      for (const pid of Object.keys(posActive)) {
        if (!perPersona[pid]) {
          perPersona[pid] = {
            persona: { persona_id: pid, name: pid, cot_group: groups[pid] || "managed_money", risk_budget: budgets[pid] || 1 },
            weeklyPct: 0,
            cumPct: 0,
            riskBudget: budgets[pid] || 1,
          };
        }
        const wkPnlPct = Number(posActive[pid] || 0) * wtiRet * 100.0;
        perPersona[pid].cumPct += wkPnlPct;
        if (i === maxW - 1) {
          perPersona[pid].weeklyPct = wkPnlPct;
        }
      }
    }

    const rows = Object.values(perPersona);
    let weightedSum = 0;
    let totalBudget = 0;
    let mmSum = 0;
    let mmBudget = 0;
    let commSum = 0;
    let commBudget = 0;
    let winners = 0;
    let losers = 0;

    for (const r of rows) {
      const b = r.riskBudget || 1;
      weightedSum += r.cumPct * b;
      totalBudget += b;
      if (r.persona.cot_group === "managed_money") {
        mmSum += r.cumPct * b;
        mmBudget += b;
      } else {
        commSum += r.cumPct * b;
        commBudget += b;
      }
      if (r.cumPct > 0.05) winners += 1;
      else if (r.cumPct < -0.05) losers += 1;
    }

    return {
      byId: perPersona,
      rows,
      totalPct: totalBudget > 0 ? weightedSum / totalBudget : 0,
      mmPct: mmBudget > 0 ? mmSum / mmBudget : 0,
      commPct: commBudget > 0 ? commSum / commBudget : 0,
      winners,
      losers,
    };
  }

  // ---------- Chat ----------
  function appendWelcome() {
    const div = document.createElement("div");
    div.className = "msg msg-assistant";
    div.innerHTML = `
      <div class="msg-bubble">
        What energy shock would you like to simulate? Enter a scenario below, pick a preset, or click any showcase scenario on the right.
      </div>
    `;
    $("chatMessages").appendChild(div);
  }

  function appendUserMessage(text, isBranch = false) {
    const div = document.createElement("div");
    div.className = "msg msg-user";
    const prefix = isBranch && state.branchContext ? `From Week ${state.branchContext.week_idx}: ` : "";
    div.innerHTML = `<div class="msg-bubble">${esc(prefix + text)}</div>`;
    $("chatMessages").appendChild(div);
    scrollChat();
  }

  function appendError(message) {
    const div = document.createElement("div");
    div.className = "msg msg-assistant";
    div.innerHTML = `<div class="msg-bubble" style="border-color:var(--red-border);color:var(--red-bright);background:var(--red-soft);">${esc(message)}</div>`;
    $("chatMessages").appendChild(div);
    scrollChat();
  }

  function scrollChat() {
    const box = $("chatMessages");
    box.scrollTop = box.scrollHeight;
  }

  async function handleChatSubmit(autoRun = false) {
    const input = $("chatInput");
    const prompt = input.value.trim();
    if (!prompt || state.isRunning) return;

    const isBranch = Boolean(state.branchContext);
    appendUserMessage(prompt, isBranch);
    input.value = "";

    const remHorizon =
      isBranch && state.baseline ? Math.max(2, state.baseline.horizon_weeks - state.branchContext.week_idx) : 8;

    const useLlmParse = Boolean(
      !state.modelAlias.startsWith("mock") &&
        (state.bootstrap?.models_info?.models || []).some((m) => m.alias === state.modelAlias && m.ready)
    );

    try {
      const resp = await fetch("/api/parse", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          horizon_weeks: remHorizon,
          model_alias: state.modelAlias,
          use_llm: useLlmParse,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);

      const branchSnap = state.branchContext ? { ...state.branchContext } : null;
      const card = renderConfirmationCard(data.scenario, branchSnap);
      if (autoRun) {
        card.querySelector(".run-btn")?.click();
      }
    } catch (err) {
      appendError(`Could not parse scenario: ${err.message}`);
    }
  }

  function loadGoldenEvent(ev) {
    clearBranchContext();
    const niceName = ev.event_id.replace(/^\d{4}_\d{2}_/, "").replace(/_/g, " ");
    const scenario = {
      title: niceName.charAt(0).toUpperCase() + niceName.slice(1),
      named_description: ev.named_description,
      anonymized_description: ev.anonymized_description,
      initial_supply_shock_mbd: ev.initial_supply_shock_mbd,
      framing: ev.framing,
      duration_weeks: ev.duration_weeks,
      horizon_weeks: 8,
      affected_actors: Array.from(new Set([...ev.affected_actors, ...ALL_ACTORS])),
      inventory_override: "live",
      crowding_override: "live",
      golden_event_id: ev.event_id,
      announcement_date: ev.announcement_date,
      parser_source: "golden_event",
      rationale: `Historical event (${ev.announcement_date}). Actual market prices will overlay for comparison.`,
    };
    appendUserMessage(`Simulate historical event: ${scenario.title}`);
    renderConfirmationCard(scenario, null);
  }

  function renderConfirmationCard(scenario, branchSnap) {
    const isBranch = Boolean(branchSnap);
    const wrap = document.createElement("div");
    wrap.className = "msg msg-assistant";

    const shock = scenario.initial_supply_shock_mbd;
    const shockLabel = shock < 0 ? `${shock.toFixed(1)} mb/d cut` : `+${shock.toFixed(1)} mb/d added`;
    // Note: supply cut is bullish (green upward price pressure), supply addition is bearish (red downward pressure)
    const tags = [
      `<span class="tag ${shock < 0 ? "tag-pos" : "tag-neg"}">${shockLabel}</span>`,
      `<span class="tag">${esc(scenario.framing)} · ${scenario.duration_weeks}w</span>`,
    ];
    if (scenario.inventory_override !== "live") {
      tags.push(`<span class="tag tag-warn">${esc(scenario.inventory_override)} stocks</span>`);
    }
    if (scenario.crowding_override !== "live") {
      tags.push(`<span class="tag tag-warn">${esc(scenario.crowding_override)} funds</span>`);
    }
    if (isBranch) {
      tags.unshift(`<span class="tag tag-warn">Branch from Week ${branchSnap.week_idx}</span>`);
    }

    wrap.innerHTML = `
      <div class="confirm-card ${isBranch ? "is-branch" : ""}">
        <div class="confirm-title">${esc(scenario.title)}</div>
        <div class="confirm-tags">${tags.join("")}</div>

        <div class="advanced-drawer hidden">
          <div class="field-box">
            <label>Supply Shock (mb/d)</label>
            <input type="number" step="0.1" min="-4.5" max="4.5" class="f-shock" value="${scenario.initial_supply_shock_mbd}" />
          </div>
          <div class="field-box">
            <label>Policy Framing</label>
            <select class="f-framing">
              <option value="permanent" ${scenario.framing === "permanent" ? "selected" : ""}>Permanent</option>
              <option value="temporary" ${scenario.framing === "temporary" ? "selected" : ""}>Temporary</option>
            </select>
          </div>
          <div class="field-box">
            <label>Duration (weeks)</label>
            <input type="number" step="1" min="1" max="12" class="f-duration" value="${scenario.duration_weeks}" />
          </div>
          <div class="field-box">
            <label>Simulate (weeks)</label>
            <input type="number" step="1" min="2" max="12" class="f-horizon" value="${scenario.horizon_weeks}" />
          </div>
          ${
            !isBranch
              ? `
          <div class="field-box">
            <label>Inventories</label>
            <select class="f-inv">
              <option value="live" ${scenario.inventory_override === "live" ? "selected" : ""}>Current</option>
              <option value="tight" ${scenario.inventory_override === "tight" ? "selected" : ""}>Tight</option>
              <option value="ample" ${scenario.inventory_override === "ample" ? "selected" : ""}>Ample</option>
            </select>
          </div>
          <div class="field-box">
            <label>Fund Positioning</label>
            <select class="f-crowd">
              <option value="live" ${scenario.crowding_override === "live" ? "selected" : ""}>Current</option>
              <option value="crowded" ${scenario.crowding_override === "crowded" ? "selected" : ""}>Crowded long</option>
              <option value="neutral" ${scenario.crowding_override === "neutral" ? "selected" : ""}>Neutral</option>
            </select>
          </div>`
              : ""
          }
        </div>

        <div class="confirm-footer">
          <button type="button" class="link-btn toggle-adv">Adjust parameters ▾</button>
          <button type="button" class="btn-primary run-btn">${isBranch ? "Run Branch" : "Run Simulation"}</button>
        </div>
      </div>
    `;

    const card = wrap.querySelector(".confirm-card");
    const drawer = card.querySelector(".advanced-drawer");
    const toggleBtn = card.querySelector(".toggle-adv");

    toggleBtn.addEventListener("click", () => {
      const hidden = drawer.classList.toggle("hidden");
      toggleBtn.textContent = hidden ? "Adjust parameters ▾" : "Hide parameters ▴";
    });

    card.querySelector(".run-btn").addEventListener("click", () => {
      if (state.isRunning) return;
      const updated = {
        ...scenario,
        initial_supply_shock_mbd: parseFloat(card.querySelector(".f-shock").value) || 0,
        framing: card.querySelector(".f-framing").value,
        duration_weeks: parseInt(card.querySelector(".f-duration").value, 10) || 4,
        horizon_weeks: parseInt(card.querySelector(".f-horizon").value, 10) || 8,
        inventory_override: card.querySelector(".f-inv")?.value || "live",
        crowding_override: card.querySelector(".f-crowd")?.value || "live",
      };
      runSimulationStream(updated, branchSnap);
    });

    $("chatMessages").appendChild(wrap);
    scrollChat();
    return wrap;
  }

  function appendSummaryMessage(runObj) {
    const s = runObj.summary;
    if (!s) return;
    const wtiCls = pnlClass(s.end_wti_pct, 0.05);
    const crkCls = pnlClass(s.end_crack_chg, 0.05);
    const wtiDir = s.end_wti_pct >= 0 ? "rises" : "falls";
    const crkDir = s.end_crack_chg >= 0 ? "widens" : "narrows";

    const deskPnl = computeDeskPnl(runObj, runObj.weeks.length);
    const pnlCls = pnlClass(deskPnl.totalPct, 0.05);

    const varLine = s.var_cascade_weeks.length
      ? `<li><strong class="text-neg">Forced selling:</strong> Risk stops triggered in Week ${s.var_cascade_weeks.join(", ")}.</li>`
      : `<li><strong class="text-pos">Risk stops:</strong> No forced fund liquidations triggered.</li>`;

    const div = document.createElement("div");
    div.className = "msg msg-assistant";
    div.innerHTML = `
      <div class="msg-bubble">
        <strong>${runObj.is_branch ? "Branch finished" : "Simulation finished"}</strong>
        <span style="color:var(--text-dim);font-size:11.5px;font-family:var(--font-mono);">(${runObj.elapsed_seconds}s)</span>
        <ul class="summary-list">
          <li><strong>Oil (WTI)</strong> ${wtiDir} <strong class="${wtiCls}">${fmtSigned(s.end_wti_pct, 1, "%")}</strong> to <strong>$${s.end_wti.toFixed(2)}</strong>.</li>
          <li><strong>Diesel margin</strong> ${crkDir} <strong class="${crkCls}">${fmtSignedDollar(s.end_crack_chg, 2, "/bbl")}</strong> to <strong>$${s.end_crack.toFixed(2)}</strong>.</li>
          <li><strong>Desk P&amp;L (MtM):</strong> <strong class="${pnlCls}">${fmtSigned(deskPnl.totalPct, 2, "%")}</strong> (${deskPnl.winners} profitable, ${deskPnl.losers} losing).</li>
          ${varLine}
        </ul>
      </div>
    `;
    $("chatMessages").appendChild(div);
    scrollChat();
  }

  // ---------- Branching ----------
  function activateBranchContext(weekIdx) {
    if (!state.baseline) return;
    const snap = getSnapshotAtWeek(state.baseline, weekIdx);
    if (!snap) return;
    state.branchContext = {
      week_idx: weekIdx,
      state: snap.state,
      stocks_kbbl: snap.stocks_kbbl,
      trader_positions: snap.trader_positions,
      cot_total_oi: state.baseline.initial_cot_total_oi,
      parent_run_id: state.baseline.run_id,
    };
    $("branchBannerLabel").textContent = `What-if branch from Week ${weekIdx} (WTI $${snap.state.wti_price.toFixed(2)})`;
    $("branchBanner").classList.remove("hidden");
    $("chatInput").placeholder = `What happens at Week ${weekIdx}? (e.g. 'US releases 1 mb/d from reserves')…`;
    $("chatInput").focus();
  }

  function clearBranchContext() {
    state.branchContext = null;
    $("branchBanner").classList.add("hidden");
    $("chatInput").placeholder = "Describe an energy shock (e.g. 'What if OPEC+ cuts 2 mb/d permanently?')…";
  }

  function getSnapshotAtWeek(runObj, weekIdx) {
    if (weekIdx === 0) {
      return {
        state: runObj.initial_state,
        stocks_kbbl: runObj.initial_stocks_kbbl,
        trader_positions: runObj.initial_trader_positions,
      };
    }
    const wk = runObj.weeks[weekIdx - 1];
    if (!wk) return null;
    return {
      state: wk.state_next,
      stocks_kbbl: wk.diagnostics.next_stocks_kbbl,
      trader_positions: wk.trader_positions_next,
    };
  }

  function setStatusPill(text, variant = "") {
    const el = $("progressStatus");
    el.textContent = text;
    el.className = "status-pill" + (variant ? ` ${variant}` : "");
  }

  // ---------- Live SSE Stream ----------
  async function runSimulationStream(scenario, branchSnap) {
    stopTimelinePlayback();
    state.isRunning = true;
    $("sendBtn").disabled = true;
    $("forkWeekBtn").disabled = true;
    $("playTimelineBtn").disabled = true;
    if (branchSnap) clearBranchContext();

    let activeRun = null;

    try {
      const resp = await fetch("/api/simulate/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario,
          model_alias: state.modelAlias,
          mode: state.mode,
          seed: 42,
          use_dossiers: true,
          enforce_constraints: true,
          branch_from: branchSnap || null,
        }),
      });

      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ error: `HTTP ${resp.status}` }));
        throw new Error(err.error || `HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let idx;
        while ((idx = buffer.indexOf("\n\n")) !== -1) {
          const block = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          const parsed = parseSseBlock(block);
          if (!parsed) continue;

          if (parsed.event === "init") {
            activeRun = { ...parsed.data, weeks: [], callouts: [], summary: null, elapsed_seconds: 0 };
            if (activeRun.is_branch) {
              state.branch = activeRun;
              $("clearBranchOverlayBtn").classList.remove("hidden");
            } else {
              state.baseline = activeRun;
              state.branch = null;
              $("clearBranchOverlayBtn").classList.add("hidden");
              state.selectedWeek = 0;
            }
            $("canvasEmpty").classList.add("hidden");
            $("canvasActive").classList.remove("hidden");
            setStatusPill(`Simulating Week 1 of ${activeRun.horizon_weeks}…`, "is-live");
            renderCanvas();
          } else if (parsed.event === "week" && activeRun) {
            activeRun.weeks.push(parsed.data);
            for (const c of parsed.data.callouts || []) {
              activeRun.callouts.push({ ...c, week: parsed.data.display_week });
            }
            const doneN = activeRun.weeks.length;
            if (!activeRun.is_branch) state.selectedWeek = doneN;
            setStatusPill(
              doneN < activeRun.horizon_weeks
                ? `Simulating Week ${doneN + 1} of ${activeRun.horizon_weeks}…`
                : "Finishing…",
              "is-live"
            );
            renderCanvas();
          } else if (parsed.event === "done" && activeRun) {
            activeRun.summary = parsed.data.summary;
            activeRun.elapsed_seconds = parsed.data.elapsed_seconds;
            setStatusPill(`Done · ${activeRun.elapsed_seconds}s`, "is-done");
            renderCanvas();
            appendSummaryMessage(activeRun);
          } else if (parsed.event === "error") {
            throw new Error(parsed.data.message || "Simulation failed");
          }
        }
      }
    } catch (err) {
      setStatusPill("Error", "is-err");
      appendError(err.message);
    } finally {
      state.isRunning = false;
      $("sendBtn").disabled = false;
      $("forkWeekBtn").disabled = !state.baseline;
      $("playTimelineBtn").disabled = !(state.baseline && state.baseline.weeks.length > 0);
    }
  }

  function parseSseBlock(block) {
    let event = "message";
    const lines = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) lines.push(line.slice(5).trim());
    }
    if (!lines.length) return null;
    try {
      return { event, data: JSON.parse(lines.join("\n")) };
    } catch {
      return null;
    }
  }

  // ---------- Render Canvas ----------
  function renderCanvas() {
    const run = state.baseline;
    if (!run) return;

    const isAnon = run.mode === "anonymized" || state.mode === "anonymized";
    const wti0 = run.initial_state.wti_price;
    const scale = isAnon ? 100.0 / Math.max(wti0, 1e-6) : 1.0;

    $("runTitle").textContent = run.scenario.title;
    const shock = run.scenario.initial_supply_shock_mbd;
    const shockText =
      shock < 0 ? `${Math.abs(shock).toFixed(1)} mb/d supply cut` : `+${shock.toFixed(1)} mb/d supply addition`;
    const parts = [shockText, `${run.scenario.framing} (${run.scenario.duration_weeks}w)`];
    if (run.scenario.inventory_override !== "live") parts.push(`${run.scenario.inventory_override} inventories`);
    if (run.scenario.crowding_override !== "live") parts.push(`${run.scenario.crowding_override} funds`);
    $("runSubtitle").textContent = parts.join("  ·  ");

    renderBranchDiffPill(run, isAnon, scale);
    renderMetrics(run, state.selectedWeek, isAnon, scale);
    renderMainChart();
    renderWeekPills(run);
    renderHighlights(run);
    renderInspector(run, state.selectedWeek, isAnon);
  }

  function renderBranchDiffPill(run, isAnon, scale) {
    const pill = $("branchDiffPill");
    if (!state.branch || !state.branch.weeks.length) {
      pill.classList.add("hidden");
      return;
    }
    const b0 = state.branch.branch_start_week;
    const bOffset = state.selectedWeek - b0;
    let bState = null;
    if (bOffset === 0) bState = state.branch.initial_state;
    else if (bOffset > 0 && bOffset <= state.branch.weeks.length) bState = state.branch.weeks[bOffset - 1].state_next;
    else bState = state.branch.weeks[state.branch.weeks.length - 1].state_next;

    const baseState =
      state.selectedWeek === 0
        ? run.initial_state
        : run.weeks[Math.min(state.selectedWeek, run.weeks.length) - 1]?.state_next || run.initial_state;

    const diff = (bState.wti_price - baseState.wti_price) * scale;
    const diffPct = baseState.wti_price > 0 ? ((bState.wti_price - baseState.wti_price) / baseState.wti_price) * 100 : 0;
    const diffText = isAnon ? fmtSigned(diff, 1, " idx") : fmtSignedDollar(diff, 2);
    const cls = pnlClass(diff, 0.02);
    pill.innerHTML = `Branch vs Base: <span class="${cls}">${diffText} (${fmtSigned(diffPct, 1, "%")})</span>`;
    pill.classList.remove("hidden");
  }

  function renderMetrics(run, wkIdx, isAnon, scale) {
    const wti0 = run.initial_state.wti_price;
    const crk0 = run.initial_state.crack_spread;
    const st = wkIdx === 0 ? run.initial_state : run.weeks[wkIdx - 1]?.state_next || run.initial_state;
    const rec = wkIdx > 0 ? run.weeks[wkIdx - 1] : null;

    const wtiDiff = (st.wti_price - wti0) * scale;
    const wtiPct = (st.wti_price / wti0 - 1.0) * 100.0;
    const crkChg = (st.crack_spread - crk0) * scale;

    // 1. Oil Price (WTI)
    $("cardWti").className = `metric-card ${pnlCardClass(wtiPct, 0.1)}`;
    $("kpiWtiLabel").textContent = isAnon ? `Crude Index (W${wkIdx})` : `Oil Price · WTI (W${wkIdx})`;
    $("kpiWtiVal").textContent = isAnon ? `${(st.wti_price * scale).toFixed(1)}` : `$${st.wti_price.toFixed(2)}`;
    const wtiDeltaStr = isAnon
      ? `${fmtSigned(wtiDiff, 1)} (${fmtSigned(wtiPct, 1, "%")})`
      : `${fmtSignedDollar(wtiDiff, 2)} (${fmtSigned(wtiPct, 1, "%")})`;
    $("kpiWtiSub").textContent = wkIdx === 0 ? "Starting baseline" : `${wtiDeltaStr} vs start`;
    $("kpiWtiSub").className = `metric-delta ${pnlClass(wtiPct, 0.1)}`;

    // 2. Diesel Margin (Crack)
    $("cardCrack").className = `metric-card ${pnlCardClass(crkChg, 0.1)}`;
    $("kpiCrackLabel").textContent = isAnon ? `Diesel Margin Index` : `Diesel Margin (Crack)`;
    $("kpiCrackVal").textContent = isAnon ? `${(st.crack_spread * scale).toFixed(1)}` : `$${st.crack_spread.toFixed(2)}`;
    const crkDeltaStr = isAnon ? `${fmtSigned(crkChg, 2, " idx")}` : `${fmtSignedDollar(crkChg, 2, "/bbl")}`;
    $("kpiCrackSub").textContent = wkIdx === 0 ? "Starting margin" : `${crkDeltaStr} vs start`;
    $("kpiCrackSub").className = `metric-delta ${pnlClass(crkChg, 0.1)}`;

    // 3. Aggregate Trading Desk P&L (Mark-to-Market)
    const pnl = computeDeskPnl(run, wkIdx);
    $("cardPnl").className = `metric-card ${pnlCardClass(pnl.totalPct, 0.05)}`;
    $("kpiPnlLabel").textContent = `Desk P&L (Through W${wkIdx})`;
    $("kpiPnlVal").textContent = wkIdx === 0 ? "0.00%" : fmtSigned(pnl.totalPct, 2, "%");
    $("kpiPnlVal").className = `metric-value ${pnlClass(pnl.totalPct, 0.05)}`;
    if (wkIdx === 0) {
      $("kpiPnlSub").textContent = "Pre-shock starting books";
      $("kpiPnlSub").className = "metric-delta";
    } else {
      const mmSign = fmtSigned(pnl.mmPct, 1, "%");
      $("kpiPnlSub").innerHTML =
        `<span class="text-pos">${pnl.winners}↑</span> · <span class="text-neg">${pnl.losers}↓</span> · Funds <span class="${pnlClass(pnl.mmPct, 0.05)}">${mmSign}</span>`;
      $("kpiPnlSub").className = "metric-delta";
    }

    // 4. Market Stress
    const clipped = rec?.diagnostics?.var_clipped_personas || [];
    if (clipped.length) {
      $("cardStress").className = "metric-card card-neg";
      $("kpiStressVal").textContent = "Forced Selling";
      $("kpiStressVal").className = "metric-value text-neg";
      $("kpiStressSub").textContent = `${clipped.length} desk(s) hit VaR stop · Vol ${(st.realized_vol * 100).toFixed(0)}%`;
    } else if (st.distillate_inv_z <= -1.0) {
      $("cardStress").className = "metric-card card-warn";
      $("kpiStressVal").textContent = "Tight Supply";
      $("kpiStressVal").className = "metric-value text-warn";
      $("kpiStressSub").textContent = `Stocks ${fmtSigned(st.distillate_inv_z, 1)}σ · Vol ${(st.realized_vol * 100).toFixed(0)}%`;
    } else {
      $("cardStress").className = "metric-card card-pos";
      $("kpiStressVal").textContent = "Orderly";
      $("kpiStressVal").className = "metric-value text-pos";
      $("kpiStressSub").textContent = `Stocks ${fmtSigned(st.distillate_inv_z, 1)}σ · Vol ${(st.realized_vol * 100).toFixed(0)}%`;
    }
  }

  // ---------- Main Chart Switcher ----------
  function renderMainChart() {
    const run = state.baseline;
    if (!run) return;
    const isAnon = run.mode === "anonymized" || state.mode === "anonymized";
    const scale = isAnon ? 100.0 / Math.max(run.initial_state.wti_price, 1e-6) : 1.0;

    if (state.activeChart === "pnl") {
      $("mainChartLegend").innerHTML = `
        <span class="leg-item"><i class="swatch bar" style="background:${COLORS.green}"></i>Profit (+)</span>
        <span class="leg-item"><i class="swatch bar" style="background:${COLORS.red}"></i>Loss (−)</span>
      `;
      drawPnlChart($("mainChartWrap"), run, state.selectedWeek);
      return;
    }

    if (state.activeChart === "flows") {
      $("mainChartLegend").innerHTML = `
        <span class="leg-item"><i class="swatch bar" style="background:${COLORS.accent}"></i>Hedge Funds</span>
        <span class="leg-item"><i class="swatch bar" style="background:${COLORS.amber}"></i>Producers</span>
        <span class="leg-item"><i class="swatch bar" style="background:${COLORS.teal}"></i>Swap Dealers</span>
      `;
      drawFlowsChart($("mainChartWrap"), run);
      return;
    }

    const isWti = state.activeChart === "wti";
    const field = isWti ? "wti_price" : "crack_spread";

    const baseStates = [run.initial_state, ...run.weeks.map((w) => w.state_next)];
    const series = baseStates.map((s, i) => ({
      x: i,
      y: s[field] * scale,
      state: s,
      rec: i > 0 ? run.weeks[i - 1] : null,
    }));

    let branchSeries = null;
    if (state.branch) {
      const b0 = state.branch.branch_start_week;
      const bStates = [state.branch.initial_state, ...state.branch.weeks.map((w) => w.state_next)];
      branchSeries = bStates.map((s, i) => ({ x: b0 + i, y: s[field] * scale, state: s }));
    }

    let realizedSeries = null;
    if (run.realized_trajectory && run.realized_trajectory.length > 1) {
      realizedSeries = run.realized_trajectory.map((r) => ({ x: r.week_idx, y: r[field] * scale }));
    }

    const leg = [
      `<span class="leg-item"><i class="swatch" style="background:${COLORS.green}"></i>Gain vs start</span>`,
      `<span class="leg-item"><i class="swatch" style="background:${COLORS.red}"></i>Loss vs start</span>`,
    ];
    if (branchSeries) leg.push(`<span class="leg-item"><i class="swatch dashed"></i>What-if branch</span>`);
    if (realizedSeries) leg.push(`<span class="leg-item"><i class="swatch dotted"></i>Actual history</span>`);
    $("mainChartLegend").innerHTML = leg.join("");

    const maxX = Math.max(run.horizon_weeks, branchSeries ? branchSeries[branchSeries.length - 1].x : 0);
    drawLineChart($("mainChartWrap"), {
      series,
      branchSeries,
      realizedSeries,
      maxX,
      unitPrefix: isAnon ? "" : "$",
    });
  }

  function drawLineChart(container, cfg) {
    const W = Math.max(360, container.clientWidth || 740);
    const H = Math.max(230, container.clientHeight || 285);
    const pad = { top: 20, right: 24, bottom: 28, left: 56 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const startVal = cfg.series[0]?.y ?? 0;
    const allYs = [
      ...cfg.series.map((p) => p.y),
      ...(cfg.branchSeries || []).map((p) => p.y),
      ...(cfg.realizedSeries || []).map((p) => p.y),
    ];
    let minY = Math.min(...allYs);
    let maxY = Math.max(...allYs);
    const span = Math.max(maxY - minY, Math.abs(startVal) * 0.06, 2);
    minY -= span * 0.18;
    maxY += span * 0.18;

    const xScale = (x) => pad.left + (x / Math.max(1, cfg.maxX)) * plotW;
    const yScale = (y) => pad.top + plotH - ((y - minY) / Math.max(1e-6, maxY - minY)) * plotH;
    const toPath = (pts) =>
      pts.map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.x).toFixed(1)},${yScale(p.y).toFixed(1)}`).join(" ");

    const baseY = yScale(startVal);
    const splitPct = Math.max(0, Math.min(100, ((baseY - pad.top) / Math.max(1, plotH)) * 100));

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const val = minY + ((maxY - minY) * i) / 4;
      const y = yScale(val);
      grid += `<line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${W - pad.right}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.09)" />`;
      grid += `<text x="${pad.left - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="${COLORS.dim}" font-size="11" font-family="JetBrains Mono,ui-monospace,monospace">${cfg.unitPrefix}${val.toFixed(1)}</text>`;
    }
    for (let x = 0; x <= cfg.maxX; x++) {
      const px = xScale(x);
      const isSel = x === state.selectedWeek;
      grid += `<text x="${px.toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="${isSel ? "#f1f5f9" : COLORS.dim}" font-weight="${isSel ? "700" : "500"}" font-size="11" font-family="JetBrains Mono,ui-monospace,monospace">W${x}</text>`;
    }

    // Horizontal Week-0 Baseline reference line
    const baselineRef = `
      <line x1="${pad.left}" y1="${baseY.toFixed(1)}" x2="${W - pad.right}" y2="${baseY.toFixed(1)}"
        stroke="rgba(148,163,184,0.34)" stroke-width="1" stroke-dasharray="4 4" />
      <rect x="${W - pad.right - 84}" y="${(baseY - 19).toFixed(1)}" width="82" height="16" rx="4"
        fill="rgba(14,20,29,0.9)" stroke="rgba(148,163,184,0.22)" />
      <text x="${W - pad.right - 43}" y="${(baseY - 8).toFixed(1)}" text-anchor="middle" fill="${COLORS.muted}"
        font-size="10" font-family="JetBrains Mono,ui-monospace,monospace">Start ${cfg.unitPrefix}${startVal.toFixed(1)}</text>
    `;

    const selX = xScale(Math.min(state.selectedWeek, cfg.maxX));
    const cursor = `<line x1="${selX.toFixed(1)}" y1="${pad.top}" x2="${selX.toFixed(1)}" y2="${H - pad.bottom}" stroke="rgba(56,189,248,0.4)" stroke-dasharray="3 3" />`;

    const basePath = toPath(cfg.series);
    const last = cfg.series[cfg.series.length - 1];
    const baselineAreaPath =
      cfg.series.length > 1
        ? `${basePath} L${xScale(last.x).toFixed(1)},${baseY.toFixed(1)} L${xScale(cfg.series[0].x).toFixed(1)},${baseY.toFixed(1)} Z`
        : "";

    const realPath = cfg.realizedSeries
      ? `<path d="${toPath(cfg.realizedSeries)}" fill="none" stroke="${COLORS.slate}" stroke-width="2" stroke-dasharray="2 5" opacity="0.82"/>`
      : "";
    const branchPath = cfg.branchSeries
      ? `<path d="${toPath(cfg.branchSeries)}" fill="none" stroke="${COLORS.amberBright}" stroke-width="2.5" stroke-dasharray="6 4"/>`
      : "";

    const uid = Math.random().toString(36).slice(2, 8);
    const strokeGradId = `sg_${uid}`;
    const posFillId = `pf_${uid}`;
    const negFillId = `nf_${uid}`;
    const clipPosId = `cp_${uid}`;
    const clipNegId = `cn_${uid}`;

    const nodes = cfg.series
      .map((p) => {
        const cx = xScale(p.x);
        const cy = yScale(p.y);
        const isSel = p.x === state.selectedWeek;
        const delta = p.y - startVal;
        const nodeColor = p.x === 0 ? COLORS.accent : delta >= -0.01 ? COLORS.green : COLORS.red;
        const hasVar = Boolean(p.rec?.diagnostics?.var_clipped_personas?.length);
        const ring = hasVar
          ? `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="10.5" fill="rgba(239,68,68,0.18)" stroke="${COLORS.red}" stroke-width="1.5"/>`
          : "";
        return `
          ${ring}
          <circle class="chart-node" data-week="${p.x}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${isSel ? 6 : 4.5}"
            fill="${isSel ? "#ffffff" : nodeColor}" stroke="${nodeColor}" stroke-width="${isSel ? 2.5 : 1.5}" style="cursor:pointer"/>
        `;
      })
      .join("");

    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        <defs>
          <linearGradient id="${strokeGradId}" gradientUnits="userSpaceOnUse" x1="0" y1="${pad.top}" x2="0" y2="${H - pad.bottom}">
            <stop offset="0%" stop-color="${COLORS.greenBright}" />
            <stop offset="${splitPct.toFixed(2)}%" stop-color="${COLORS.green}" />
            <stop offset="${splitPct.toFixed(2)}%" stop-color="${COLORS.red}" />
            <stop offset="100%" stop-color="${COLORS.redBright}" />
          </linearGradient>
          <linearGradient id="${posFillId}" gradientUnits="userSpaceOnUse" x1="0" y1="${pad.top}" x2="0" y2="${baseY.toFixed(1)}">
            <stop offset="0%" stop-color="${COLORS.green}" stop-opacity="0.26" />
            <stop offset="100%" stop-color="${COLORS.green}" stop-opacity="0.02" />
          </linearGradient>
          <linearGradient id="${negFillId}" gradientUnits="userSpaceOnUse" x1="0" y1="${baseY.toFixed(1)}" x2="0" y2="${H - pad.bottom}">
            <stop offset="0%" stop-color="${COLORS.red}" stop-opacity="0.02" />
            <stop offset="100%" stop-color="${COLORS.red}" stop-opacity="0.26" />
          </linearGradient>
          <clipPath id="${clipPosId}">
            <rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${Math.max(0, baseY - pad.top).toFixed(1)}" />
          </clipPath>
          <clipPath id="${clipNegId}">
            <rect x="${pad.left}" y="${baseY.toFixed(1)}" width="${plotW}" height="${Math.max(0, H - pad.bottom - baseY).toFixed(1)}" />
          </clipPath>
        </defs>
        ${grid}
        ${baselineRef}
        ${cursor}
        ${baselineAreaPath ? `<path d="${baselineAreaPath}" fill="url(#${posFillId})" clip-path="url(#${clipPosId})"/>` : ""}
        ${baselineAreaPath ? `<path d="${baselineAreaPath}" fill="url(#${negFillId})" clip-path="url(#${clipNegId})"/>` : ""}
        ${realPath}
        <path d="${basePath}" fill="none" stroke="url(#${strokeGradId})" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
        ${branchPath}
        ${nodes}
      </svg>
    `;

    const tip = $("svgTooltip");
    container.querySelectorAll(".chart-node").forEach((node) => {
      const wk = parseInt(node.dataset.week, 10);
      const pt = cfg.series[wk];
      if (!pt) return;
      node.addEventListener("mouseenter", (e) => {
        const bPt = cfg.branchSeries?.find((b) => b.x === wk);
        const rPt = cfg.realizedSeries?.find((r) => r.x === wk);
        const diff = pt.y - startVal;
        const pct = startVal > 0 ? (diff / startVal) * 100 : 0;
        const deltaColor = diff >= 0 ? COLORS.greenBright : COLORS.redBright;
        const diffLabel = cfg.unitPrefix
          ? `${fmtSignedDollar(diff, 2)} (${fmtSigned(pct, 1, "%")})`
          : `${fmtSigned(diff, 2)} (${fmtSigned(pct, 1, "%")})`;

        const lines = [
          `<strong>Week ${wk}</strong> · <span style="color:${COLORS.muted}">${pt.state.week_date}</span>`,
          `Simulated: <strong>${cfg.unitPrefix}${pt.y.toFixed(2)}</strong>` +
            (wk > 0 ? ` <span style="color:${deltaColor}">${diffLabel}</span>` : ""),
        ];
        if (bPt) {
          const bDiff = bPt.y - pt.y;
          const bCol = bDiff >= 0 ? COLORS.greenBright : COLORS.redBright;
          lines.push(
            `<span style="color:${COLORS.amberBright}">Branch: ${cfg.unitPrefix}${bPt.y.toFixed(2)}</span> <span style="color:${bCol}">(${fmtSigned(bDiff, 2)})</span>`
          );
        }
        if (rPt) {
          lines.push(`<span style="color:${COLORS.slate}">Actual: ${cfg.unitPrefix}${rPt.y.toFixed(2)}</span>`);
        }
        if (pt.rec?.diagnostics?.var_clipped_personas?.length) {
          lines.push(`<span style="color:${COLORS.redBright}">⚠ VaR forced selling triggered</span>`);
        }
        tip.innerHTML = lines.join("<br/>");
        tip.classList.remove("hidden");
        posTip(e);
      });
      node.addEventListener("mousemove", posTip);
      node.addEventListener("mouseleave", () => tip.classList.add("hidden"));
      node.addEventListener("click", () => {
        stopTimelinePlayback();
        state.selectedWeek = wk;
        renderCanvas();
      });
    });
  }

  // ---------- Desk P&L Diverging Bar Chart ----------
  function drawPnlChart(container, run, wkIdx) {
    const W = Math.max(360, container.clientWidth || 740);
    const H = Math.max(230, container.clientHeight || 285);

    if (wkIdx === 0 || !run.weeks.length) {
      container.innerHTML = `<div style="display:grid;place-items:center;height:100%;color:var(--text-dim);font-size:13px;">Select Week 1 or later to view cumulative desk Profit &amp; Loss.</div>`;
      return;
    }

    const pnl = computeDeskPnl(run, wkIdx);
    const rec = run.weeks[wkIdx - 1];
    const clipped = new Set(rec?.diagnostics?.var_clipped_personas || []);
    const rows = [...pnl.rows].sort((a, b) => b.cumPct - a.cumPct);

    const pad = { top: 24, right: 92, bottom: 18, left: 196 };
    const plotW = Math.max(120, W - pad.left - pad.right);
    const plotH = H - pad.top - pad.bottom;

    let maxAbs = 2.0;
    for (const r of rows) maxAbs = Math.max(maxAbs, Math.abs(r.cumPct));
    maxAbs *= 1.18;

    const zeroX = pad.left + plotW / 2;
    const xScale = (v) => zeroX + (v / maxAbs) * (plotW / 2);
    const rowH = plotH / Math.max(1, rows.length);
    const barH = Math.min(22, Math.max(13, rowH * 0.56));

    let svg = `
      <line x1="${zeroX.toFixed(1)}" y1="${pad.top - 6}" x2="${zeroX.toFixed(1)}" y2="${H - pad.bottom}" stroke="rgba(148,163,184,0.35)" />
      <text x="${pad.left}" y="14" text-anchor="start" fill="${COLORS.redBright}" font-size="10.5" font-weight="600" font-family="JetBrains Mono,ui-monospace,monospace">◀ LOSS (−${maxAbs.toFixed(1)}%)</text>
      <text x="${zeroX.toFixed(1)}" y="14" text-anchor="middle" fill="${COLORS.dim}" font-size="10.5" font-family="JetBrains Mono,ui-monospace,monospace">0%</text>
      <text x="${W - pad.right}" y="14" text-anchor="end" fill="${COLORS.greenBright}" font-size="10.5" font-weight="600" font-family="JetBrains Mono,ui-monospace,monospace">PROFIT (+${maxAbs.toFixed(1)}%) ▶</text>
    `;

    rows.forEach((r, i) => {
      const cy = pad.top + (i + 0.5) * rowH;
      const val = r.cumPct;
      const isProfit = val >= 0;
      const barColor = isProfit ? COLORS.green : COLORS.red;
      const textColor = isProfit ? COLORS.greenBright : COLORS.redBright;
      const x1 = isProfit ? zeroX : xScale(val);
      const bw = Math.max(3, Math.abs(xScale(val) - zeroX));
      const grp = COT_LABELS[r.persona.cot_group] || { color: COLORS.muted, short: r.persona.cot_group };
      const isClip = clipped.has(r.persona.persona_id);

      // Subtle row guide
      svg += `<line x1="${pad.left}" y1="${cy.toFixed(1)}" x2="${W - pad.right}" y2="${cy.toFixed(1)}" stroke="rgba(148,163,184,0.06)" />`;

      // Desk label with COT group dot
      const shortName = r.persona.name.length > 24 ? r.persona.name.slice(0, 23) + "…" : r.persona.name;
      svg += `
        <circle cx="10" cy="${cy.toFixed(1)}" r="3.5" fill="${grp.color}" />
        <text x="20" y="${(cy + 4).toFixed(1)}" fill="#e2e8f0" font-size="11.8" font-weight="600">${esc(shortName)}</text>
      `;

      // Diverging P&L bar
      svg += `
        <rect class="pnl-bar" data-pid="${esc(r.persona.persona_id)}"
          x="${x1.toFixed(1)}" y="${(cy - barH / 2).toFixed(1)}" width="${bw.toFixed(1)}" height="${barH.toFixed(1)}"
          rx="4" fill="${barColor}" fill-opacity="0.88" style="cursor:pointer" />
      `;

      // Right-hand summary column: Cum P&L + 1w delta or VaR badge
      const labelText = `${fmtSigned(val, 2, "%")}${isClip ? " !" : ""}`;
      svg += `
        <text x="${W - pad.right + 10}" y="${(cy + 4).toFixed(1)}" text-anchor="start"
          fill="${textColor}" font-size="11.5" font-weight="700" font-family="JetBrains Mono,ui-monospace,monospace">${labelText}</text>
      `;
    });

    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${svg}</svg>`;

    const tip = $("svgTooltip");
    container.querySelectorAll(".pnl-bar").forEach((bar) => {
      const pid = bar.dataset.pid;
      const r = pnl.byId[pid];
      if (!r) return;
      const posPrev = Number(rec?.trader_positions_prev?.[pid] ?? 0);
      const posNext = Number(rec?.trader_positions_next?.[pid] ?? 0);
      const isClip = clipped.has(pid);

      bar.addEventListener("mouseenter", (e) => {
        const cCol = r.cumPct >= 0 ? COLORS.greenBright : COLORS.redBright;
        const wCol = r.weeklyPct >= 0 ? COLORS.greenBright : COLORS.redBright;
        const lines = [
          `<strong>${esc(r.persona.name)}</strong>`,
          `Cumulative P&amp;L (W1–W${wkIdx}): <strong style="color:${cCol}">${fmtSigned(r.cumPct, 2, "%")}</strong>`,
          `Week ${wkIdx} P&amp;L: <strong style="color:${wCol}">${fmtSigned(r.weeklyPct, 2, "%")}</strong>`,
          `Position: ${Math.round(posPrev * 100)}% → ${Math.round(posNext * 100)}%`,
        ];
        if (isClip) lines.push(`<span style="color:${COLORS.redBright}">⚠ VaR Stop triggered in Week ${wkIdx}</span>`);
        tip.innerHTML = lines.join("<br/>");
        tip.classList.remove("hidden");
        posTip(e);
      });
      bar.addEventListener("mousemove", posTip);
      bar.addEventListener("mouseleave", () => tip.classList.add("hidden"));
      bar.addEventListener("click", () => {
        // Jump straight to Market Traders tab for deep inspection
        document.querySelector('.tab-btn[data-tab="traders"]')?.click();
      });
    });
  }

  // ---------- Trader Flows Bar Chart ----------
  function drawFlowsChart(container, run) {
    const W = Math.max(360, container.clientWidth || 740);
    const H = Math.max(230, container.clientHeight || 285);
    const pad = { top: 22, right: 20, bottom: 28, left: 58 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    if (!run.weeks.length) {
      container.innerHTML = `<div style="display:grid;place-items:center;height:100%;color:var(--text-dim);">Waiting for Week 1 flows…</div>`;
      return;
    }

    const groups = ["managed_money", "producer", "swap_dealer"];
    const colors = { managed_money: COLORS.accent, producer: COLORS.amber, swap_dealer: COLORS.teal };
    let maxAbs = 5000;
    for (const w of run.weeks) {
      for (const g of groups) {
        maxAbs = Math.max(maxAbs, Math.abs(Number(w.diagnostics.realized_cot_flows?.[g] || 0)));
      }
    }
    maxAbs *= 1.16;

    const zeroY = pad.top + plotH / 2;
    const yScale = (v) => zeroY - (v / maxAbs) * (plotH / 2);
    const slotW = plotW / Math.max(run.horizon_weeks, run.weeks.length);
    const barW = Math.max(8, Math.min(20, (slotW * 0.68) / 3));

    let svg = `
      <line x1="${pad.left}" y1="${zeroY.toFixed(1)}" x2="${W - pad.right}" y2="${zeroY.toFixed(1)}" stroke="rgba(148,163,184,0.32)" />
      <text x="${pad.left - 8}" y="${pad.top + 8}" text-anchor="end" fill="${COLORS.greenBright}" font-size="10.5" font-family="JetBrains Mono,ui-monospace,monospace">+${Math.round(maxAbs / 1000)}k</text>
      <text x="${pad.left - 8}" y="${(zeroY + 4).toFixed(1)}" text-anchor="end" fill="${COLORS.dim}" font-size="10.5" font-family="JetBrains Mono,ui-monospace,monospace">0</text>
      <text x="${pad.left - 8}" y="${H - pad.bottom}" text-anchor="end" fill="${COLORS.redBright}" font-size="10.5" font-family="JetBrains Mono,ui-monospace,monospace">−${Math.round(maxAbs / 1000)}k</text>
    `;

    run.weeks.forEach((w, idx) => {
      const wk = idx + 1;
      const cx = pad.left + (idx + 0.5) * slotW;
      if (wk === state.selectedWeek) {
        svg += `<rect x="${(cx - slotW * 0.44).toFixed(1)}" y="${pad.top}" width="${(slotW * 0.88).toFixed(1)}" height="${plotH}" rx="6" fill="rgba(56,189,248,0.08)" stroke="rgba(56,189,248,0.2)"/>`;
      }
      groups.forEach((g, gi) => {
        const val = Number(w.diagnostics.realized_cot_flows?.[g] || 0);
        const y = val >= 0 ? yScale(val) : zeroY;
        const h = Math.max(2, Math.abs(yScale(val) - zeroY));
        const bx = cx + (gi - 1) * (barW + 3) - barW / 2;
        svg += `<rect class="cot-bar" data-week="${wk}" x="${bx.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${colors[g]}" fill-opacity="0.9" style="cursor:pointer"/>`;
      });
      svg += `<text x="${cx.toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="${wk === state.selectedWeek ? "#f1f5f9" : COLORS.dim}" font-weight="${wk === state.selectedWeek ? "700" : "500"}" font-size="11" font-family="JetBrains Mono,ui-monospace,monospace">W${wk}</text>`;
    });

    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${svg}</svg>`;
    const tip = $("svgTooltip");
    container.querySelectorAll(".cot-bar").forEach((bar) => {
      const wk = parseInt(bar.dataset.week, 10);
      const fl = run.weeks[wk - 1].diagnostics.realized_cot_flows || {};
      bar.addEventListener("mouseenter", (e) => {
        const fmtFlow = (v) => {
          const n = Number(v || 0);
          const col = n >= 0 ? COLORS.greenBright : COLORS.redBright;
          return `<strong style="color:${col}">${fmtIntSigned(n)}</strong>`;
        };
        tip.innerHTML = [
          `<strong>Week ${wk} Net COT Flows (contracts)</strong>`,
          `<span style="color:${COLORS.accent}">Hedge Funds:</span> ${fmtFlow(fl.managed_money)}`,
          `<span style="color:${COLORS.amberBright}">Producers:</span> ${fmtFlow(fl.producer)}`,
          `<span style="color:${COLORS.teal}">Swap Dealers:</span> ${fmtFlow(fl.swap_dealer)}`,
        ].join("<br/>");
        tip.classList.remove("hidden");
        posTip(e);
      });
      bar.addEventListener("mousemove", posTip);
      bar.addEventListener("mouseleave", () => tip.classList.add("hidden"));
      bar.addEventListener("click", () => {
        stopTimelinePlayback();
        state.selectedWeek = wk;
        renderCanvas();
      });
    });
  }

  function posTip(e) {
    const tip = $("svgTooltip");
    tip.style.left = `${Math.min(window.innerWidth - 260, e.clientX + 14)}px`;
    tip.style.top = `${Math.min(window.innerHeight - 130, e.clientY + 14)}px`;
  }

  // ---------- Week Pills & Highlights ----------
  function renderWeekPills(run) {
    const wrap = $("weekPills");
    const html = [];
    for (let w = 0; w <= run.weeks.length; w++) {
      const rec = w > 0 ? run.weeks[w - 1] : null;
      const hasVar = Boolean(rec?.diagnostics?.var_clipped_personas?.length);
      let dotHtml = "";
      if (rec) {
        const wtiPrev = Number(rec.state_t?.wti_price || 0);
        const wtiNext = Number(rec.state_next?.wti_price || 0);
        const up = wtiNext >= wtiPrev;
        dotHtml = `<span class="wk-dot ${up ? "wk-dot-pos" : "wk-dot-neg"}"></span>`;
      }
      html.push(
        `<button type="button" class="week-pill ${w === state.selectedWeek ? "active" : ""}" data-week="${w}">${dotHtml}W${w}${hasVar ? `<span class="dot-var">!</span>` : ""}</button>`
      );
    }
    wrap.innerHTML = html.join("");
    wrap.querySelectorAll(".week-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopTimelinePlayback();
        state.selectedWeek = parseInt(btn.dataset.week, 10);
        renderCanvas();
      });
    });
    const forkBtn = $("forkWeekBtn");
    forkBtn.disabled = state.isRunning || !state.baseline;
    forkBtn.textContent = `+ Branch from Week ${state.selectedWeek}`;
    $("playTimelineBtn").disabled = state.isRunning || run.weeks.length === 0;
  }

  function renderHighlights(run) {
    const strip = $("calloutStrip");
    const items = (run.callouts || []).filter((c) => c.type === "var_cascade" || c.type === "say_do_gap").slice(0, 3);
    if (!items.length) {
      strip.classList.add("hidden");
      strip.innerHTML = "";
      return;
    }
    strip.classList.remove("hidden");
    strip.innerHTML = items
      .map(
        (c) => `
        <div class="highlight-pill ${c.type === "var_cascade" ? "danger" : "warn"}" data-week="${c.week ?? 1}">
          <strong>${esc(c.title)}</strong>
          <span>${esc(c.detail)}</span>
        </div>
      `
      )
      .join("");
    strip.querySelectorAll(".highlight-pill").forEach((el) => {
      el.addEventListener("click", () => {
        stopTimelinePlayback();
        const w = parseInt(el.dataset.week, 10);
        if (!Number.isNaN(w) && w <= state.baseline.weeks.length) {
          state.selectedWeek = w;
          renderCanvas();
        }
      });
    });
  }

  // ---------- Inspector Panels ----------
  function renderInspector(run, wkIdx, isAnon) {
    const dt = wkIdx === 0 ? run.initial_state.week_date : run.weeks[wkIdx - 1]?.state_next.week_date || "";
    $("inspectorWeekBadge").textContent = `Week ${wkIdx} · ${dt}`;
    renderChampionsPanel(run, wkIdx, isAnon);
    renderTradersPanel(run, wkIdx);
    renderEnginePanel(run, wkIdx);
  }

  function hasSayDoGap(act) {
    const stance = act.public_stance;
    const d = Number(act.actual_supply_delta_pct_spare || 0);
    if ((stance === "cut" || stance === "retaliate") && d >= -0.05) return true;
    if (stance === "hold_quota" && Math.abs(d) >= 0.15) return true;
    if ((stance === "expand" || stance === "release_spr") && d <= 0.05) return true;
    return false;
  }

  function renderChampionsPanel(run, wkIdx, isAnon) {
    const panel = $("panelChampions");
    let sourceWeek = wkIdx;
    let actions = [];
    for (let i = Math.min(wkIdx, run.weeks.length); i >= 1; i--) {
      const cand = run.weeks[i - 1]?.champion_actions || [];
      if (cand.length) {
        actions = cand;
        sourceWeek = i;
        break;
      }
    }
    if (!actions.length) {
      panel.innerHTML = `<div class="panel-note">Select Week 1 or later to see how each country responded.</div>`;
      return;
    }

    const st = wkIdx === 0 ? run.initial_state : run.weeks[wkIdx - 1]?.state_next || run.initial_state;
    const curWti = Number(st.wti_price || 0);
    const metaMap = Object.fromEntries((state.bootstrap?.champions || []).map((c) => [c.actor_id, c]));
    const note =
      sourceWeek === wkIdx
        ? `<div class="panel-note">Updated in Week ${sourceWeek}. Compare what each sovereign <strong>publicly said</strong> vs. <strong>physically supplied</strong>, alongside fiscal breakeven surplus/deficit.</div>`
        : `<div class="panel-note">Active stances carried forward from Week ${sourceWeek}.</div>`;

    const cards = actions
      .map((a) => {
        const meta = metaMap[a.actor] || { display_name: a.actor, spare_capacity_mbd: a.spare_capacity_mbd || 1 };
        const actorName = isAnon ? ANON_ACTOR_NAMES[a.actor] || a.actor : meta.display_name || a.actor;
        const mbd = Number(a.actual_supply_delta_mbd ?? a.actual_supply_delta_pct_spare * meta.spare_capacity_mbd);
        const doCls = mbd > 0.04 ? "text-pos" : mbd < -0.04 ? "text-neg" : "";
        const sayDo = hasSayDoGap(a);

        let fiscalHtml = "";
        if (!isAnon && meta.fiscal_breakeven_usd != null) {
          const margin = curWti - Number(meta.fiscal_breakeven_usd);
          const fCls = margin >= 0 ? "text-pos" : "text-neg";
          fiscalHtml = `
            <div class="stat-pair">
              <span>Fiscal Margin (vs $${Number(meta.fiscal_breakeven_usd).toFixed(0)})</span>
              <strong class="${fCls}">${fmtSignedDollar(margin, 1, "/bbl")}</strong>
            </div>
          `;
        }

        return `
          <div class="actor-card">
            <div class="actor-top">
              <div>
                <div class="actor-name">${esc(actorName)}</div>
                <div class="actor-role">Rerouting intent: ${esc(a.export_redirect_intent)}</div>
              </div>
              <div class="actor-badges">
                ${sayDo ? `<span class="tag tag-warn">Say–Do Gap</span>` : ""}
              </div>
            </div>
            <div class="actor-stats">
              <div class="stat-pair">
                <span>Public Stance (Say)</span>
                <strong>${esc(STANCE_LABELS[a.public_stance] || a.public_stance)}</strong>
              </div>
              <div class="stat-pair">
                <span>Physical Supply (Do)</span>
                <strong class="${doCls}">${fmtSigned(mbd, 2)} mb/d</strong>
              </div>
              ${fiscalHtml}
            </div>
            <p class="actor-quote">"${esc(a.reflection)}"</p>
          </div>
        `;
      })
      .join("");

    panel.innerHTML = `${note}<div class="actor-grid">${cards}</div>`;
  }

  function renderTradersPanel(run, wkIdx) {
    const panel = $("panelTraders");
    const rec = wkIdx > 0 ? run.weeks[wkIdx - 1] : null;
    const personasById = Object.fromEntries((state.bootstrap?.personas || []).map((p) => [p.persona_id, p]));

    if (!rec) {
      const initPos = run.initial_trader_positions || {};
      const cards = (state.bootstrap?.personas || [])
        .map((p) => traderCardHtml(p, Number(initPos[p.persona_id] || 0), null, false, null))
        .join("");
      panel.innerHTML = `<div class="panel-note">Starting CFTC trading desk books before the shock hits (Week 0).</div><div class="actor-grid">${cards}</div>`;
      return;
    }

    const pnl = computeDeskPnl(run, wkIdx);
    const clipped = new Set(rec.diagnostics.var_clipped_personas || []);
    const posNext = rec.trader_positions_next || {};

    const summaryStrip = `
      <div class="pnl-summary-strip">
        <span style="color:var(--text-muted);font-weight:600;">Desk Mark-to-Market P&amp;L (W1–W${wkIdx})</span>
        <div class="pnl-summary-items">
          <span>Portfolio: <strong class="${pnlClass(pnl.totalPct, 0.02)}">${fmtSigned(pnl.totalPct, 2, "%")}</strong></span>
          <span>Hedge Funds: <strong class="${pnlClass(pnl.mmPct, 0.02)}">${fmtSigned(pnl.mmPct, 2, "%")}</strong></span>
          <span>Commercials: <strong class="${pnlClass(pnl.commPct, 0.02)}">${fmtSigned(pnl.commPct, 2, "%")}</strong></span>
        </div>
      </div>
    `;

    const cards = rec.trader_actions
      .map((act) => {
        const p = personasById[act.persona_id] || { name: act.persona_id, cot_group: act.cot_group };
        const pStats = pnl.byId[act.persona_id] || { weeklyPct: 0, cumPct: 0 };
        return traderCardHtml(p, Number(posNext[act.persona_id] ?? 0), act, clipped.has(act.persona_id), pStats);
      })
      .join("");
    panel.innerHTML = `${summaryStrip}<div class="actor-grid">${cards}</div>`;
  }

  function traderCardHtml(persona, pos, act, isClipped, pStats) {
    const grp = COT_LABELS[persona.cot_group] || { label: persona.cot_group, color: COLORS.muted };
    const clamped = Math.max(-1, Math.min(1, pos));
    const leftPct = clamped >= 0 ? 50 : 50 + clamped * 50;
    const widthPct = Math.abs(clamped) * 50;
    const barColor = clamped >= 0 ? COLORS.green : COLORS.red;
    const posText =
      clamped > 0.05
        ? `Long ${Math.round(clamped * 100)}%`
        : clamped < -0.05
        ? `Short ${Math.round(Math.abs(clamped) * 100)}%`
        : "Neutral";
    const posTagCls = clamped > 0.05 ? "tag-pos" : clamped < -0.05 ? "tag-neg" : "";

    let moveHtml = "";
    if (act) {
      const d = Number(act.target_position_delta || 0);
      if (d > 0.02) {
        moveHtml = `<strong class="text-pos">Bought ${fmtSigned(d * 100, 0, "%")}</strong>`;
      } else if (d < -0.02) {
        moveHtml = `<strong class="text-neg">Sold ${fmtSigned(d * 100, 0, "%")}</strong>`;
      } else {
        moveHtml = `<strong style="color:var(--text-muted)">Held steady</strong>`;
      }
    }

    let cardTone = "";
    let pnlBadge = "";
    let pnlRowHtml = "";
    if (pStats) {
      const cum = pStats.cumPct;
      const wk = pStats.weeklyPct;
      if (cum > 0.1) cardTone = "pnl-profit";
      else if (cum < -0.1) cardTone = "pnl-loss";
      const cumTagCls = cum > 0.02 ? "tag-pos" : cum < -0.02 ? "tag-neg" : "";
      pnlBadge = `<span class="tag ${cumTagCls}">P&amp;L ${fmtSigned(cum, 2, "%")}</span>`;
      pnlRowHtml = `
        <div class="actor-stats">
          <div class="stat-pair">
            <span>Week Action</span>
            ${moveHtml}
          </div>
          <div class="stat-pair">
            <span>Weekly P&amp;L</span>
            <strong class="${pnlClass(wk, 0.01)}">${fmtSigned(wk, 2, "%")}</strong>
          </div>
          <div class="stat-pair">
            <span>Cumulative P&amp;L</span>
            <strong class="${pnlClass(cum, 0.01)}">${fmtSigned(cum, 2, "%")}</strong>
          </div>
        </div>
      `;
    }

    return `
      <div class="actor-card ${cardTone} ${isClipped ? "var-alert" : ""}">
        <div class="actor-top">
          <div>
            <div class="actor-name">${esc(persona.name)}</div>
            <div class="actor-role" style="color:${grp.color}">${esc(grp.label)}</div>
          </div>
          <div class="actor-badges">
            ${pnlBadge}
            ${isClipped ? `<span class="tag tag-neg">VaR Stop</span>` : `<span class="tag ${posTagCls}">${posText}</span>`}
          </div>
        </div>
        <div class="pos-track">
          <div class="pos-mid"></div>
          <div class="pos-fill" style="left:${leftPct}%;width:${widthPct}%;background:${barColor}"></div>
        </div>
        ${pnlRowHtml}
        ${act ? `<p class="actor-quote">"${esc(act.rationale)}"</p>` : ""}
      </div>
    `;
  }

  function renderEnginePanel(run, wkIdx) {
    const panel = $("panelEngine");
    const rec = wkIdx > 0 ? run.weeks[wkIdx - 1] : null;
    if (!rec) {
      panel.innerHTML = `<div class="panel-note">Select Week 1 or later to inspect physical supply &amp; inventory balance.</div>`;
      return;
    }
    const d = rec.diagnostics;
    const netStockChg = Number(d.next_stocks_kbbl) - Number(d.prev_stocks_kbbl);
    const shockCls = rec.net_supply_shock_mbd > 0.01 ? "text-pos" : rec.net_supply_shock_mbd < -0.01 ? "text-neg" : "";

    panel.innerHTML = `
      <div class="balance-grid">
        <div class="balance-box">
          <h4>US Distillate Inventory Balance (thousand barrels)</h4>
          <table class="kv-table">
            <tr><td>Starting Stocks</td><td>${Math.round(d.prev_stocks_kbbl).toLocaleString()}</td></tr>
            <tr><td>Refinery Production</td><td class="text-pos">+${Math.round(d.production_kbbl).toLocaleString()}</td></tr>
            <tr><td>Net Shock Impact</td><td class="${d.supply_shock_kbbl >= 0 ? "text-pos" : "text-neg"}">${fmtIntSigned(d.supply_shock_kbbl)}</td></tr>
            <tr><td>Domestic Demand</td><td class="text-neg">−${Math.round(d.demand_kbbl).toLocaleString()}</td></tr>
            <tr><td>Exports</td><td class="text-neg">−${Math.round(d.exports_kbbl).toLocaleString()}</td></tr>
            <tr>
              <td><strong>Ending Stocks</strong></td>
              <td><strong>${Math.round(d.next_stocks_kbbl).toLocaleString()}</strong> <span class="${pnlClass(netStockChg, 1)}" style="font-size:11.5px;">(${fmtIntSigned(netStockChg)})</span></td>
            </tr>
          </table>
        </div>
        <div class="balance-box">
          <h4>Weekly Shock &amp; Market Drivers</h4>
          <table class="kv-table">
            <tr><td>Net Global Supply Impulse</td><td class="${shockCls}">${fmtSigned(rec.net_supply_shock_mbd, 2)} mb/d</td></tr>
            <tr><td>Rerouting Mitigation</td><td class="text-accent">${Math.round(rec.active_redirect_mitigation * 100)}%</td></tr>
            <tr><td>Tightness Amplification</td><td class="${d.tightness_multiplier > 1.2 ? "text-warn" : ""}">${Number(d.tightness_multiplier).toFixed(2)}×</td></tr>
            <tr><td>Refinery Utilization</td><td>${Number(rec.state_next.refinery_util).toFixed(1)}%</td></tr>
            <tr><td>Conservation Error</td><td class="text-pos">${Number(d.conservation_residual_kbbl).toFixed(3)} kbbl ✓</td></tr>
          </table>
        </div>
      </div>
    `;
  }

  // ---------- Stress Tests Modal ----------
  function populateUcbModal(regimes) {
    const body = $("ucbModalBody");
    if (!regimes.length) {
      body.innerHTML = `<div class="panel-note">No stress-test report found.</div>`;
      return;
    }
    body.innerHTML = regimes
      .map((r, i) => {
        const isUpside = r.shock_mbd < 0;
        const moveCol = isUpside ? "text-pos" : "text-neg";
        const movePrefix = isUpside ? "+" : "−";
        return `
        <div class="ucb-row">
          <div>
            <div style="font-weight:700;font-size:13.5px;">#${i + 1} · ${esc(r.scenario_id.replace(/_/g, " "))}</div>
            <div class="actor-role">${fmtSigned(r.shock_mbd, 1)} mb/d · ${esc(r.framing)} · ${esc(r.inventory_regime)} stocks · ${esc(r.crowding_regime)} funds</div>
          </div>
          <div style="text-align:right;font-family:var(--font-mono);font-size:12.5px;">
            <div>Peak WTI <strong class="${moveCol}">${movePrefix}${Number(r.peak_wti_abs_move_pct).toFixed(1)}%</strong></div>
            <div class="actor-role">Impact ${Number(r.tail_impact).toFixed(1)}</div>
          </div>
          <button type="button" class="btn-primary ucb-sim-btn" data-idx="${i}">Simulate</button>
        </div>
      `;
      })
      .join("");

    body.querySelectorAll(".ucb-sim-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const r = regimes[parseInt(btn.dataset.idx, 10)];
        $("ucbModal").classList.add("hidden");
        clearBranchContext();
        const dirText =
          r.shock_mbd > 0
            ? `Major oil exporters announce a ${r.framing} ${fmtSigned(r.shock_mbd, 1)} mb/d supply unwind`
            : `Major oil exporter imposes a ${r.framing} ${Math.abs(r.shock_mbd).toFixed(1)} mb/d supply embargo`;
        const scenario = {
          title: `Stress Test: ${r.scenario_id.replace(/_/g, " ")}`,
          named_description: `${dirText} with ${r.inventory_regime} inventories and ${r.crowding_regime} fund positioning.`,
          anonymized_description: `${dirText} with ${r.inventory_regime} inventories and ${r.crowding_regime} positioning.`,
          initial_supply_shock_mbd: r.shock_mbd,
          framing: r.framing,
          duration_weeks: r.framing === "permanent" ? 8 : 2,
          horizon_weeks: 8,
          affected_actors: ALL_ACTORS,
          inventory_override: r.inventory_regime,
          crowding_override: r.crowding_override || r.crowding_regime,
          parser_source: "heuristic",
          rationale: "Selected from top automated stress-test regimes.",
        };
        appendUserMessage(`Run stress test: ${r.scenario_id.replace(/_/g, " ")}`);
        const card = renderConfirmationCard(scenario, null);
        card.querySelector(".run-btn")?.click();
      });
    });
  }

  init();
})();

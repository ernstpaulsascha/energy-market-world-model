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

  const STANCE_LABELS = {
    cut: "Cut supply",
    hold_quota: "Hold quota",
    expand: "Expand supply",
    retaliate: "Retaliate",
    release_spr: "Release reserves",
  };

  const COT_LABELS = {
    managed_money: { label: "Hedge Funds & CTAs", color: "#a855f7" },
    producer: { label: "Producers & Refiners", color: "#f59e0b" },
    swap_dealer: { label: "Bank Swap Dealers", color: "#f472b6" },
  };

  const state = {
    bootstrap: null,
    modelAlias: "mock-third",
    mode: "named",
    activeChart: "wti", // "wti" | "crack" | "flows"
    activeTab: "champions",
    isRunning: false,
    baseline: null,
    branch: null,
    selectedWeek: 0,
    branchContext: null,
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  const fmtSigned = (n, d = 2, suffix = "") => `${n >= 0 ? "+" : ""}${Number(n).toFixed(d)}${suffix}`;
  const fmtIntSigned = (n) => `${n >= 0 ? "+" : ""}${Math.round(n).toLocaleString()}`;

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
        `Baseline (${lm.week_date}): WTI $${lm.wti_price.toFixed(2)} · Diesel margin $${lm.crack_spread.toFixed(2)}`;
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

    window.addEventListener("resize", () => {
      if (state.baseline) renderMainChart();
    });
  }

  // ---------- Chat ----------
  function appendWelcome() {
    const div = document.createElement("div");
    div.className = "msg msg-assistant";
    div.innerHTML = `
      <div class="msg-bubble">
        What energy shock would you like to simulate? Type a scenario below or pick one of the examples.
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
    div.innerHTML = `<div class="msg-bubble" style="border-color:rgba(244,63,94,0.45);color:#fda4af;">${esc(message)}</div>`;
    $("chatMessages").appendChild(div);
    scrollChat();
  }

  function scrollChat() {
    const box = $("chatMessages");
    box.scrollTop = box.scrollHeight;
  }

  async function handleChatSubmit() {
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
      renderConfirmationCard(data.scenario, branchSnap);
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
    const tags = [
      `<span class="tag ${shock < 0 ? "tag-neg" : "tag-pos"}">${shockLabel}</span>`,
      `<span class="tag">${esc(scenario.framing)} · ${scenario.duration_weeks}w</span>`,
    ];
    if (scenario.inventory_override !== "live") {
      tags.push(`<span class="tag tag-warn">${esc(scenario.inventory_override)} stocks</span>`);
    }
    if (scenario.crowding_override !== "live") {
      tags.push(`<span class="tag tag-warn">${esc(scenario.crowding_override)} funds</span>`);
    }
    if (isBranch) {
      tags.unshift(`<span class="tag tag-purple">Branch from Week ${branchSnap.week_idx}</span>`);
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
      const open = drawer.classList.toggle("hidden");
      toggleBtn.textContent = open ? "Adjust parameters ▾" : "Hide parameters ▴";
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
    const wtiDir = s.end_wti_pct >= 0 ? "rises" : "falls";
    const crkDir = s.end_crack_chg >= 0 ? "widens" : "narrows";
    const varLine = s.var_cascade_weeks.length
      ? `<li><strong>Forced selling:</strong> Risk stops triggered in Week ${s.var_cascade_weeks.join(", ")}.</li>`
      : `<li><strong>Risk stops:</strong> No forced fund liquidations triggered.</li>`;

    const div = document.createElement("div");
    div.className = "msg msg-assistant";
    div.innerHTML = `
      <div class="msg-bubble">
        <strong>${runObj.is_branch ? `Branch finished` : `Simulation finished`}</strong> <span style="color:var(--text-dim);font-size:12px;">(${runObj.elapsed_seconds}s)</span>
        <ul class="summary-list">
          <li><strong>Oil (WTI)</strong> ${wtiDir} <strong>${fmtSigned(s.end_wti_pct, 1, "%")}</strong> to <strong>$${s.end_wti.toFixed(2)}</strong>.</li>
          <li><strong>Diesel margin</strong> ${crkDir} <strong>${fmtSigned(s.end_crack_chg, 2, "$")}</strong> to <strong>$${s.end_crack.toFixed(2)}</strong>.</li>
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
    $("chatInput").placeholder = "Ask a what-if scenario (e.g. 'What if OPEC+ cuts 2 mb/d permanently?')…";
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

  // ---------- Live SSE Stream ----------
  async function runSimulationStream(scenario, branchSnap) {
    state.isRunning = true;
    $("sendBtn").disabled = true;
    $("forkWeekBtn").disabled = true;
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
            $("progressStatus").textContent = `Simulating Week 1 of ${activeRun.horizon_weeks}…`;
            renderCanvas();
          } else if (parsed.event === "week" && activeRun) {
            activeRun.weeks.push(parsed.data);
            for (const c of parsed.data.callouts || []) {
              activeRun.callouts.push({ ...c, week: parsed.data.display_week });
            }
            const doneN = activeRun.weeks.length;
            if (!activeRun.is_branch) state.selectedWeek = doneN;
            $("progressStatus").textContent =
              doneN < activeRun.horizon_weeks ? `Simulating Week ${doneN + 1} of ${activeRun.horizon_weeks}…` : "Finishing…";
            renderCanvas();
          } else if (parsed.event === "done" && activeRun) {
            activeRun.summary = parsed.data.summary;
            activeRun.elapsed_seconds = parsed.data.elapsed_seconds;
            $("progressStatus").textContent = `Done · ${activeRun.elapsed_seconds}s`;
            renderCanvas();
            appendSummaryMessage(activeRun);
          } else if (parsed.event === "error") {
            throw new Error(parsed.data.message || "Simulation failed");
          }
        }
      }
    } catch (err) {
      $("progressStatus").textContent = "Error";
      appendError(err.message);
    } finally {
      state.isRunning = false;
      $("sendBtn").disabled = false;
      $("forkWeekBtn").disabled = !state.baseline;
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
    const shockText = shock < 0 ? `${Math.abs(shock).toFixed(1)} mb/d supply cut` : `+${shock.toFixed(1)} mb/d supply addition`;
    const parts = [shockText, `${run.scenario.framing} (${run.scenario.duration_weeks}w)`];
    if (run.scenario.inventory_override !== "live") parts.push(`${run.scenario.inventory_override} inventories`);
    if (run.scenario.crowding_override !== "live") parts.push(`${run.scenario.crowding_override} funds`);
    $("runSubtitle").textContent = parts.join("  ·  ");

    renderMetrics(run, state.selectedWeek, isAnon, scale);
    renderMainChart();
    renderWeekPills(run);
    renderHighlights(run);
    renderInspector(run, state.selectedWeek);
  }

  function renderMetrics(run, wkIdx, isAnon, scale) {
    const wti0 = run.initial_state.wti_price;
    const crk0 = run.initial_state.crack_spread;
    const st = wkIdx === 0 ? run.initial_state : run.weeks[wkIdx - 1]?.state_next || run.initial_state;
    const rec = wkIdx > 0 ? run.weeks[wkIdx - 1] : null;

    const wtiPct = (st.wti_price / wti0 - 1.0) * 100.0;
    const crkChg = (st.crack_spread - crk0) * scale;

    $("kpiWtiLabel").textContent = isAnon ? `Crude Index (Week ${wkIdx})` : `Oil Price · WTI (Week ${wkIdx})`;
    $("kpiWtiVal").textContent = isAnon ? `${(st.wti_price * scale).toFixed(1)}` : `$${st.wti_price.toFixed(2)}`;
    $("kpiWtiSub").textContent = `${fmtSigned(wtiPct, 1, "%")} vs start`;
    $("kpiWtiSub").className = `metric-delta ${wtiPct > 0.1 ? "text-pos" : wtiPct < -0.1 ? "text-neg" : ""}`;

    $("kpiCrackLabel").textContent = isAnon ? `Diesel Margin Index` : `Diesel Margin (Crack)`;
    $("kpiCrackVal").textContent = isAnon ? `${(st.crack_spread * scale).toFixed(1)}` : `$${st.crack_spread.toFixed(2)}`;
    $("kpiCrackSub").textContent = `${fmtSigned(crkChg, 2, isAnon ? " idx" : " $/bbl")} vs start`;
    $("kpiCrackSub").className = `metric-delta ${crkChg > 0.1 ? "text-pos" : crkChg < -0.1 ? "text-neg" : ""}`;

    const clipped = rec?.diagnostics?.var_clipped_personas || [];
    if (clipped.length) {
      $("kpiStressVal").textContent = "Forced Selling";
      $("kpiStressVal").className = "metric-value text-neg";
      $("kpiStressSub").textContent = `${clipped.length} fund(s) hit risk stop · Vol ${(st.realized_vol * 100).toFixed(0)}%`;
    } else if (st.distillate_inv_z <= -1.0) {
      $("kpiStressVal").textContent = "Tight Supply";
      $("kpiStressVal").className = "metric-value text-warn";
      $("kpiStressSub").textContent = `Stocks ${fmtSigned(st.distillate_inv_z, 1)}σ below norm · Vol ${(st.realized_vol * 100).toFixed(0)}%`;
    } else {
      $("kpiStressVal").textContent = "Orderly";
      $("kpiStressVal").className = "metric-value";
      $("kpiStressSub").textContent = `Stocks ${fmtSigned(st.distillate_inv_z, 1)}σ · Vol ${(st.realized_vol * 100).toFixed(0)}%`;
    }
  }

  function renderMainChart() {
    const run = state.baseline;
    if (!run) return;
    const isAnon = run.mode === "anonymized" || state.mode === "anonymized";
    const scale = isAnon ? 100.0 / Math.max(run.initial_state.wti_price, 1e-6) : 1.0;

    if (state.activeChart === "flows") {
      $("mainChartLegend").innerHTML = `
        <span class="leg-item"><i class="swatch bar" style="background:#a855f7"></i>Hedge Funds</span>
        <span class="leg-item"><i class="swatch bar" style="background:#f59e0b"></i>Producers</span>
        <span class="leg-item"><i class="swatch bar" style="background:#f472b6"></i>Swap Dealers</span>
      `;
      drawFlowsChart($("mainChartWrap"), run);
      return;
    }

    const isWti = state.activeChart === "wti";
    const color = isWti ? "#a855f7" : "#10b981";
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

    const leg = [`<span class="leg-item"><i class="swatch" style="background:${color}"></i>Simulated</span>`];
    if (branchSeries) leg.push(`<span class="leg-item"><i class="swatch dashed"></i>What-if branch</span>`);
    if (realizedSeries) leg.push(`<span class="leg-item"><i class="swatch dotted"></i>Actual history</span>`);
    $("mainChartLegend").innerHTML = leg.join("");

    const maxX = Math.max(run.horizon_weeks, branchSeries ? branchSeries[branchSeries.length - 1].x : 0);
    drawLineChart($("mainChartWrap"), {
      series,
      branchSeries,
      realizedSeries,
      maxX,
      color,
      unitPrefix: isAnon ? "" : "$",
      unitSuffix: isAnon ? "" : "",
    });
  }

  function drawLineChart(container, cfg) {
    const W = Math.max(360, container.clientWidth || 720);
    const H = Math.max(220, container.clientHeight || 270);
    const pad = { top: 18, right: 20, bottom: 28, left: 52 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const allYs = [
      ...cfg.series.map((p) => p.y),
      ...(cfg.branchSeries || []).map((p) => p.y),
      ...(cfg.realizedSeries || []).map((p) => p.y),
    ];
    let minY = Math.min(...allYs);
    let maxY = Math.max(...allYs);
    const span = Math.max(maxY - minY, Math.abs(minY) * 0.06, 2);
    minY -= span * 0.16;
    maxY += span * 0.16;

    const xScale = (x) => pad.left + (x / Math.max(1, cfg.maxX)) * plotW;
    const yScale = (y) => pad.top + plotH - ((y - minY) / Math.max(1e-6, maxY - minY)) * plotH;
    const toPath = (pts) => pts.map((p, i) => `${i === 0 ? "M" : "L"}${xScale(p.x).toFixed(1)},${yScale(p.y).toFixed(1)}`).join(" ");

    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const val = minY + ((maxY - minY) * i) / 4;
      const y = yScale(val);
      grid += `<line x1="${pad.left}" y1="${y}" x2="${W - pad.right}" y2="${y}" stroke="rgba(148,163,184,0.1)" />`;
      grid += `<text x="${pad.left - 10}" y="${y + 4}" text-anchor="end" fill="#68778f" font-size="11" font-family="ui-monospace,monospace">${cfg.unitPrefix}${val.toFixed(1)}</text>`;
    }
    for (let x = 0; x <= cfg.maxX; x++) {
      const px = xScale(x);
      grid += `<text x="${px}" y="${H - 6}" text-anchor="middle" fill="${x === state.selectedWeek ? "#eef2f8" : "#68778f"}" font-weight="${x === state.selectedWeek ? "700" : "400"}" font-size="11">Week ${x}</text>`;
    }

    const selX = xScale(Math.min(state.selectedWeek, cfg.maxX));
    const cursor = `<line x1="${selX}" y1="${pad.top}" x2="${selX}" y2="${H - pad.bottom}" stroke="rgba(148,163,184,0.28)" stroke-dasharray="3 3" />`;

    const basePath = toPath(cfg.series);
    const last = cfg.series[cfg.series.length - 1];
    const areaPath =
      cfg.series.length > 1
        ? `${basePath} L${xScale(last.x).toFixed(1)},${(H - pad.bottom).toFixed(1)} L${xScale(cfg.series[0].x).toFixed(1)},${(H - pad.bottom).toFixed(1)} Z`
        : "";

    const realPath = cfg.realizedSeries
      ? `<path d="${toPath(cfg.realizedSeries)}" fill="none" stroke="#f59e0b" stroke-width="2" stroke-dasharray="2 5" opacity="0.85"/>`
      : "";
    const branchPath = cfg.branchSeries
      ? `<path d="${toPath(cfg.branchSeries)}" fill="none" stroke="#f472b6" stroke-width="2.5" stroke-dasharray="6 4"/>`
      : "";

    const nodes = cfg.series
      .map((p) => {
        const cx = xScale(p.x);
        const cy = yScale(p.y);
        const isSel = p.x === state.selectedWeek;
        const hasVar = Boolean(p.rec?.diagnostics?.var_clipped_personas?.length);
        const ring = hasVar ? `<circle cx="${cx}" cy="${cy}" r="10" fill="rgba(244,63,94,0.18)" stroke="#f43f5e" stroke-width="1.5"/>` : "";
        return `
          ${ring}
          <circle class="chart-node" data-week="${p.x}" cx="${cx}" cy="${cy}" r="${isSel ? 6 : 4.5}"
            fill="${isSel ? "#ffffff" : cfg.color}" stroke="${cfg.color}" stroke-width="${isSel ? 2.5 : 1.5}" style="cursor:pointer"/>
        `;
      })
      .join("");

    const gradId = `g_${Math.random().toString(36).slice(2, 8)}`;
    container.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        <defs>
          <linearGradient id="${gradId}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="${cfg.color}" stop-opacity="0.20"/>
            <stop offset="100%" stop-color="${cfg.color}" stop-opacity="0.0"/>
          </linearGradient>
        </defs>
        ${grid}
        ${cursor}
        ${areaPath ? `<path d="${areaPath}" fill="url(#${gradId})"/>` : ""}
        ${realPath}
        <path d="${basePath}" fill="none" stroke="${cfg.color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
        ${branchPath}
        ${nodes}
      </svg>
    `;

    const tip = $("svgTooltip");
    container.querySelectorAll(".chart-node").forEach((node) => {
      const wk = parseInt(node.dataset.week, 10);
      const pt = cfg.series[wk];
      node.addEventListener("mouseenter", (e) => {
        const bPt = cfg.branchSeries?.find((b) => b.x === wk);
        const rPt = cfg.realizedSeries?.find((r) => r.x === wk);
        const lines = [`<strong>Week ${wk}</strong> · ${pt.state.week_date}`, `Simulated: ${cfg.unitPrefix}${pt.y.toFixed(2)}`];
        if (bPt) lines.push(`<span style="color:#c4b5fd">Branch: ${cfg.unitPrefix}${bPt.y.toFixed(2)}</span>`);
        if (rPt) lines.push(`<span style="color:#fcd34d">Actual: ${cfg.unitPrefix}${rPt.y.toFixed(2)}</span>`);
        if (pt.rec?.diagnostics?.var_clipped_personas?.length) {
          lines.push(`<span style="color:#fda4af">Forced selling triggered</span>`);
        }
        tip.innerHTML = lines.join("<br/>");
        tip.classList.remove("hidden");
        posTip(e);
      });
      node.addEventListener("mousemove", posTip);
      node.addEventListener("mouseleave", () => tip.classList.add("hidden"));
      node.addEventListener("click", () => {
        state.selectedWeek = wk;
        renderCanvas();
      });
    });
  }

  function drawFlowsChart(container, run) {
    const W = Math.max(360, container.clientWidth || 720);
    const H = Math.max(220, container.clientHeight || 270);
    const pad = { top: 18, right: 20, bottom: 28, left: 54 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    if (!run.weeks.length) {
      container.innerHTML = `<div style="display:grid;place-items:center;height:100%;color:var(--text-dim);">Waiting for Week 1 flows…</div>`;
      return;
    }

    const groups = ["managed_money", "producer", "swap_dealer"];
    const colors = { managed_money: "#a855f7", producer: "#f59e0b", swap_dealer: "#f472b6" };
    let maxAbs = 5000;
    for (const w of run.weeks) {
      for (const g of groups) maxAbs = Math.max(maxAbs, Math.abs(Number(w.diagnostics.realized_cot_flows?.[g] || 0)));
    }
    maxAbs *= 1.15;

    const zeroY = pad.top + plotH / 2;
    const yScale = (v) => zeroY - (v / maxAbs) * (plotH / 2);
    const slotW = plotW / Math.max(run.horizon_weeks, run.weeks.length);
    const barW = Math.max(8, Math.min(20, (slotW * 0.7) / 3));

    let svg = `
      <line x1="${pad.left}" y1="${zeroY}" x2="${W - pad.right}" y2="${zeroY}" stroke="rgba(148,163,184,0.28)" />
      <text x="${pad.left - 8}" y="${pad.top + 8}" text-anchor="end" fill="#68778f" font-size="11">+${Math.round(maxAbs / 1000)}k</text>
      <text x="${pad.left - 8}" y="${zeroY + 4}" text-anchor="end" fill="#68778f" font-size="11">0</text>
      <text x="${pad.left - 8}" y="${H - pad.bottom}" text-anchor="end" fill="#68778f" font-size="11">-${Math.round(maxAbs / 1000)}k</text>
    `;

    run.weeks.forEach((w, idx) => {
      const wk = idx + 1;
      const cx = pad.left + (idx + 0.5) * slotW;
      if (wk === state.selectedWeek) {
        svg += `<rect x="${cx - slotW * 0.44}" y="${pad.top}" width="${slotW * 0.88}" height="${plotH}" rx="6" fill="rgba(168,85,247,0.08)"/>`;
      }
      groups.forEach((g, gi) => {
        const val = Number(w.diagnostics.realized_cot_flows?.[g] || 0);
        const y = val >= 0 ? yScale(val) : zeroY;
        const h = Math.max(2, Math.abs(yScale(val) - zeroY));
        const bx = cx + (gi - 1.5) * (barW + 2) + 1;
        svg += `<rect class="cot-bar" data-week="${wk}" x="${bx.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${colors[g]}" style="cursor:pointer"/>`;
      });
      svg += `<text x="${cx}" y="${H - 6}" text-anchor="middle" fill="${wk === state.selectedWeek ? "#eef2f8" : "#68778f"}" font-size="11">W${wk}</text>`;
    });

    container.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${svg}</svg>`;
    const tip = $("svgTooltip");
    container.querySelectorAll(".cot-bar").forEach((bar) => {
      const wk = parseInt(bar.dataset.week, 10);
      const fl = run.weeks[wk - 1].diagnostics.realized_cot_flows || {};
      bar.addEventListener("mouseenter", (e) => {
        tip.innerHTML = [
          `<strong>Week ${wk} Net Buying / Selling</strong>`,
          `<span style="color:#c084fc">Hedge Funds: ${fmtIntSigned(fl.managed_money || 0)}</span>`,
          `<span style="color:#f59e0b">Producers: ${fmtIntSigned(fl.producer || 0)}</span>`,
          `<span style="color:#f472b6">Swap Dealers: ${fmtIntSigned(fl.swap_dealer || 0)}</span>`,
        ].join("<br/>");
        tip.classList.remove("hidden");
        posTip(e);
      });
      bar.addEventListener("mousemove", posTip);
      bar.addEventListener("mouseleave", () => tip.classList.add("hidden"));
      bar.addEventListener("click", () => {
        state.selectedWeek = wk;
        renderCanvas();
      });
    });
  }

  function posTip(e) {
    const tip = $("svgTooltip");
    tip.style.left = `${Math.min(window.innerWidth - 250, e.clientX + 14)}px`;
    tip.style.top = `${Math.min(window.innerHeight - 110, e.clientY + 14)}px`;
  }

  function renderWeekPills(run) {
    const wrap = $("weekPills");
    const html = [];
    for (let w = 0; w <= run.weeks.length; w++) {
      const rec = w > 0 ? run.weeks[w - 1] : null;
      const hasVar = Boolean(rec?.diagnostics?.var_clipped_personas?.length);
      html.push(
        `<button type="button" class="week-pill ${w === state.selectedWeek ? "active" : ""}" data-week="${w}">W${w}${hasVar ? `<span class="dot-var">!</span>` : ""}</button>`
      );
    }
    wrap.innerHTML = html.join("");
    wrap.querySelectorAll(".week-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedWeek = parseInt(btn.dataset.week, 10);
        renderCanvas();
      });
    });
    const forkBtn = $("forkWeekBtn");
    forkBtn.disabled = state.isRunning || !state.baseline;
    forkBtn.textContent = `+ Branch from Week ${state.selectedWeek}`;
  }

  function renderHighlights(run) {
    const strip = $("calloutStrip");
    // Show at most 3 high-signal callouts (prioritizing forced selling and Say-Do gaps)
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
        const w = parseInt(el.dataset.week, 10);
        if (!Number.isNaN(w) && w <= state.baseline.weeks.length) {
          state.selectedWeek = w;
          renderCanvas();
        }
      });
    });
  }

  // ---------- Inspector Panels ----------
  function renderInspector(run, wkIdx) {
    const dt = wkIdx === 0 ? run.initial_state.week_date : run.weeks[wkIdx - 1]?.state_next.week_date || "";
    $("inspectorWeekBadge").textContent = `Week ${wkIdx} · ${dt}`;
    renderChampionsPanel(run, wkIdx);
    renderTradersPanel(run, wkIdx);
    renderEnginePanel(run, wkIdx);
  }

  function renderChampionsPanel(run, wkIdx) {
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

    const metaMap = Object.fromEntries((state.bootstrap?.champions || []).map((c) => [c.actor_id, c]));
    const note =
      sourceWeek === wkIdx
        ? `<div class="panel-note">Updated in Week ${sourceWeek}. Compare what each country <strong>publicly said</strong> vs. what they <strong>physically did</strong>.</div>`
        : `<div class="panel-note">Active stances carried forward from Week ${sourceWeek}.</div>`;

    const cards = actions
      .map((a) => {
        const meta = metaMap[a.actor] || { display_name: a.actor, spare_capacity_mbd: a.spare_capacity_mbd || 1 };
        const mbd = Number(a.actual_supply_delta_mbd ?? a.actual_supply_delta_pct_spare * meta.spare_capacity_mbd);
        const doCls = mbd > 0.04 ? "text-pos" : mbd < -0.04 ? "text-neg" : "";
        return `
          <div class="actor-card">
            <div class="actor-top">
              <div>
                <div class="actor-name">${esc(meta.display_name || a.actor)}</div>
                <div class="actor-role">Rerouting intent: ${esc(a.export_redirect_intent)}</div>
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
        .map((p) => traderCardHtml(p, Number(initPos[p.persona_id] || 0), null, false))
        .join("");
      panel.innerHTML = `<div class="panel-note">Starting positions before the shock hits (Week 0).</div><div class="actor-grid">${cards}</div>`;
      return;
    }

    const clipped = new Set(rec.diagnostics.var_clipped_personas || []);
    const posNext = rec.trader_positions_next || {};
    const cards = rec.trader_actions
      .map((act) => {
        const p = personasById[act.persona_id] || { name: act.persona_id, cot_group: act.cot_group };
        return traderCardHtml(p, Number(posNext[act.persona_id] ?? 0), act, clipped.has(act.persona_id));
      })
      .join("");
    panel.innerHTML = `<div class="actor-grid">${cards}</div>`;
  }

  function traderCardHtml(persona, pos, act, isClipped) {
    const grp = COT_LABELS[persona.cot_group] || { label: persona.cot_group, color: "#9aa7bc" };
    const clamped = Math.max(-1, Math.min(1, pos));
    const leftPct = clamped >= 0 ? 50 : 50 + clamped * 50;
    const widthPct = Math.abs(clamped) * 50;
    const barColor = clamped >= 0 ? "#10b981" : "#f43f5e";
    const posText = clamped > 0.05 ? `Long ${Math.round(clamped * 100)}%` : clamped < -0.05 ? `Short ${Math.round(Math.abs(clamped) * 100)}%` : "Neutral";
    const moveText = act
      ? act.target_position_delta > 0.02
        ? `Bought ${fmtSigned(act.target_position_delta * 100, 0, "%")}`
        : act.target_position_delta < -0.02
        ? `Sold ${fmtSigned(act.target_position_delta * 100, 0, "%")}`
        : "Held steady"
      : "";

    return `
      <div class="actor-card ${isClipped ? "var-alert" : ""}">
        <div class="actor-top">
          <div>
            <div class="actor-name">${esc(persona.name)}</div>
            <div class="actor-role" style="color:${grp.color}">${esc(grp.label)}</div>
          </div>
          ${isClipped ? `<span class="tag tag-neg">Risk Stop</span>` : `<span class="tag">${posText}</span>`}
        </div>
        <div class="pos-track">
          <div class="pos-mid"></div>
          <div class="pos-fill" style="left:${leftPct}%;width:${widthPct}%;background:${barColor}"></div>
        </div>
        ${act ? `<div class="actor-role">Action: <strong style="color:var(--text)">${moveText}</strong></div>` : ""}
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
    panel.innerHTML = `
      <div class="balance-grid">
        <div class="balance-box">
          <h4>US Distillate Inventory Balance (thousand barrels)</h4>
          <table class="kv-table">
            <tr><td>Starting Stocks</td><td>${Math.round(d.prev_stocks_kbbl).toLocaleString()}</td></tr>
            <tr><td>Refinery Production</td><td class="text-pos">+${Math.round(d.production_kbbl).toLocaleString()}</td></tr>
            <tr><td>Net Shock Impact</td><td class="${d.supply_shock_kbbl >= 0 ? "text-pos" : "text-neg"}">${fmtIntSigned(d.supply_shock_kbbl)}</td></tr>
            <tr><td>Domestic Demand</td><td>−${Math.round(d.demand_kbbl).toLocaleString()}</td></tr>
            <tr><td>Exports</td><td>−${Math.round(d.exports_kbbl).toLocaleString()}</td></tr>
            <tr><td><strong>Ending Stocks</strong></td><td><strong>${Math.round(d.next_stocks_kbbl).toLocaleString()}</strong></td></tr>
          </table>
        </div>
        <div class="balance-box">
          <h4>Weekly Shock &amp; Market Drivers</h4>
          <table class="kv-table">
            <tr><td>Net Global Supply Impulse</td><td>${fmtSigned(rec.net_supply_shock_mbd, 2)} mb/d</td></tr>
            <tr><td>Rerouting Mitigation</td><td>${Math.round(rec.active_redirect_mitigation * 100)}%</td></tr>
            <tr><td>Tightness Amplification</td><td>${Number(d.tightness_multiplier).toFixed(2)}×</td></tr>
            <tr><td>Refinery Utilization</td><td>${Number(rec.state_next.refinery_util).toFixed(1)}%</td></tr>
            <tr><td>Conservation Error</td><td class="text-pos">${Number(d.conservation_residual_kbbl).toFixed(3)} kbbl</td></tr>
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
      .map(
        (r, i) => `
        <div class="ucb-row">
          <div>
            <div style="font-weight:700;font-size:13.5px;">#${i + 1} · ${esc(r.scenario_id.replace(/_/g, " "))}</div>
            <div class="actor-role">${fmtSigned(r.shock_mbd, 1)} mb/d · ${esc(r.framing)} · ${esc(r.inventory_regime)} stocks · ${esc(r.crowding_regime)} funds</div>
          </div>
          <div style="text-align:right;font-family:var(--font-mono);font-size:12.5px;">
            <div>Peak WTI <strong>${Number(r.peak_wti_abs_move_pct).toFixed(1)}%</strong></div>
            <div class="actor-role">Impact ${Number(r.tail_impact).toFixed(1)}</div>
          </div>
          <button type="button" class="btn-primary ucb-sim-btn" data-idx="${i}">Simulate</button>
        </div>
      `
      )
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

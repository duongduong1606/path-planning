(() => {
  const el = (id) => document.getElementById(id);

  const scenarioSelect = el("scenario-select");
  const profileSelect = el("profile-select");
  const hwaEngineSelect = el("hwa-engine-select");
  const scenarioDesc = el("scenario-desc");
  const variantControls = el("variant-controls");
  const btnPlay = el("btn-play");
  const btnStep = el("btn-step");
  const btnReset = el("btn-reset");
  const btnHwaToggle = el("btn-hwa-toggle");
  const btnNudgeLeft = el("btn-nudge-left");
  const btnNudgeRight = el("btn-nudge-right");
  const cilqrTuningCard = el("cilqr-tuning-card");
  const cilqrSpinboxList = el("cilqr-spinbox-list");
  const cilqrLiveBadge = el("cilqr-live-badge");
  const btnCilqrReset = el("btn-cilqr-reset");

  const roadCanvas = el("road-canvas");
  const chartD = el("chart-d");
  const chartVlat = el("chart-vlat");
  const chartDyn = el("chart-dyn");

  let scenariosMeta = [];
  let state = null;
  let playing = true;
  let speedMul = 1.0;
  const CILQR_PARAMS = [
    { key: "w_d",        label: "w_d",        desc: "Bám tâm làn",      unit: "",     min: 0.0,   max: 50.0, def: 0.42, step: 0.05 },
    { key: "w_psi",      label: "w_psi",      desc: "Bám góc hướng",    unit: "",     min: 0.0,   max: 50.0, def: 3.20, step: 0.20 },
    { key: "w_u",        label: "w_u",        desc: "Độ mượt đánh lái", unit: "",     min: 0.001, max: 20.0, def: 0.10, step: 0.02 },
    { key: "w_ay",       label: "w_ay",       desc: "Trọng số a_y",     unit: "",     min: 0.0,   max: 50.0, def: 3.60, step: 0.20 },
    { key: "nn_weight",  label: "nn_weight",  desc: "Tin tưởng NN",     unit: "",     min: 0.0,   max: 20.0, def: 4.00, step: 0.25 },
    { key: "ay_limit",   label: "ay_limit",   desc: "Giới hạn a_y",     unit: "m/s²", min: 0.5,   max: 6.0,  def: 2.50, step: 0.10 },
    { key: "jerk_limit", label: "jerk_limit", desc: "Giới hạn Jerk",    unit: "m/s³", min: 0.5,   max: 15.0, def: 5.00, step: 0.25 },
  ];
  const cilqrInputs = {};
  let cilqrValues = Object.fromEntries(CILQR_PARAMS.map((p) => [p.key, p.def]));

  function formatSpinVal(val, unit) {
    const numStr = Number(val).toFixed(2);
    return unit ? `${numStr} ${unit}` : numStr;
  }

  function parseSpinVal(raw, fallback) {
    const m = String(raw).replace(",", ".").match(/-?\d+(\.\d+)?/);
    if (!m) return fallback;
    const v = parseFloat(m[0]);
    return Number.isFinite(v) ? v : fallback;
  }

  async function commitCilqrParam(param, rawVal) {
    const clamped = Math.max(param.min, Math.min(param.max, Math.round(rawVal * 10000) / 10000));
    cilqrValues[param.key] = clamped;
    if (cilqrInputs[param.key]) {
      cilqrInputs[param.key].value = formatSpinVal(clamped, param.unit);
    }
    state = await apiPost("/api/control", {
      action: "set_cilqr_tuning",
      tuning: { [param.key]: clamped },
    });
    updateUI();
  }

  function buildCilqrSpinboxes() {
    if (!cilqrSpinboxList) return;
    cilqrSpinboxList.innerHTML = "";
    for (const p of CILQR_PARAMS) {
      const row = document.createElement("div");
      row.className = "spinbox-row";

      const meta = document.createElement("div");
      meta.className = "spinbox-meta";
      meta.innerHTML = `<span class="spinbox-name">${p.label}</span><span class="spinbox-desc">${p.desc}</span>`;

      const box = document.createElement("div");
      box.className = "win-spinbox";

      const inp = document.createElement("input");
      inp.type = "text";
      inp.className = "win-spinbox-input";
      inp.value = formatSpinVal(cilqrValues[p.key], p.unit);
      inp.setAttribute("aria-label", p.label);
      cilqrInputs[p.key] = inp;

      const arrows = document.createElement("div");
      arrows.className = "win-spinbox-arrows";

      const btnUp = document.createElement("button");
      btnUp.type = "button";
      btnUp.className = "win-spinbox-btn";
      btnUp.textContent = "▲";
      btnUp.title = `+${p.step}`;

      const btnDown = document.createElement("button");
      btnDown.type = "button";
      btnDown.className = "win-spinbox-btn";
      btnDown.textContent = "▼";
      btnDown.title = `-${p.step}`;

      btnUp.addEventListener("click", () => {
        commitCilqrParam(p, cilqrValues[p.key] + p.step);
      });
      btnDown.addEventListener("click", () => {
        commitCilqrParam(p, cilqrValues[p.key] - p.step);
      });

      inp.addEventListener("keydown", (ev) => {
        if (ev.key === "ArrowUp") {
          ev.preventDefault();
          commitCilqrParam(p, cilqrValues[p.key] + p.step);
        } else if (ev.key === "ArrowDown") {
          ev.preventDefault();
          commitCilqrParam(p, cilqrValues[p.key] - p.step);
        } else if (ev.key === "Enter") {
          ev.preventDefault();
          commitCilqrParam(p, parseSpinVal(inp.value, cilqrValues[p.key]));
          inp.blur();
        }
      });

      inp.addEventListener("blur", () => {
        const parsed = parseSpinVal(inp.value, cilqrValues[p.key]);
        if (Math.abs(parsed - cilqrValues[p.key]) > 1e-6) {
          commitCilqrParam(p, parsed);
        } else {
          inp.value = formatSpinVal(cilqrValues[p.key], p.unit);
        }
      });

      inp.addEventListener("wheel", (ev) => {
        if (document.activeElement !== inp) return;
        ev.preventDefault();
        const dir = ev.deltaY < 0 ? 1 : -1;
        commitCilqrParam(p, cilqrValues[p.key] + dir * p.step);
      }, { passive: false });

      arrows.appendChild(btnUp);
      arrows.appendChild(btnDown);
      box.appendChild(inp);
      box.appendChild(arrows);
      row.appendChild(meta);
      row.appendChild(box);
      cilqrSpinboxList.appendChild(row);
    }
  }

  function syncCilqrSpinboxesFromState() {
    if (!state || !state.cilqr_tuning) return;
    for (const p of CILQR_PARAMS) {
      if (state.cilqr_tuning[p.key] != null) {
        cilqrValues[p.key] = state.cilqr_tuning[p.key];
        const inp = cilqrInputs[p.key];
        if (inp && document.activeElement !== inp) {
          inp.value = formatSpinVal(cilqrValues[p.key], p.unit);
        }
      }
    }
    if (cilqrTuningCard) {
      cilqrTuningCard.style.display = state.cilqr_tuning_supported ? "" : "none";
    }
    if (cilqrLiveBadge) {
      if (state.cilqr_tuning_supported) {
        cilqrLiveBadge.textContent = "LIVE C11";
        cilqrLiveBadge.classList.remove("inactive");
      } else {
        cilqrLiveBadge.textContent = "Chọn Nano v4 / TCN v11";
        cilqrLiveBadge.classList.add("inactive");
      }
    }
  }
  let history = [];
  const MAX_HIST = 320; // ~8 seconds @ 40 Hz
  let inFlight = false;

  async function apiGet(url) {
    const r = await fetch(url);
    return r.json();
  }

  async function apiPost(url, body) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    return r.json();
  }

  function renderVariantsUI(meta, currentVariants) {
    variantControls.innerHTML = "";
    if (!meta || !meta.variants) return;
    for (const [k, opts] of Object.entries(meta.variants)) {
      const wrap = document.createElement("div");
      wrap.className = "variant-group";
      const lbl = document.createElement("span");
      lbl.textContent = k + ":";
      const sel = document.createElement("select");
      for (const opt of opts) {
        const o = document.createElement("option");
        o.value = opt;
        o.textContent = opt;
        if (currentVariants && currentVariants[k] === opt) o.selected = true;
        sel.appendChild(o);
      }
      sel.addEventListener("change", async () => {
        state = await apiPost("/api/control", { action: "set_variants", variants: { [k]: sel.value } });
        history = [];
        updateUI();
      });
      wrap.appendChild(lbl);
      wrap.appendChild(sel);
      variantControls.appendChild(wrap);
    }
  }

  async function init() {
    const data = await apiGet("/api/scenarios");
    scenariosMeta = data.scenarios;
    state = data.state;

    scenarioSelect.innerHTML = "";
    for (const sc of scenariosMeta) {
      const opt = document.createElement("option");
      opt.value = sc.key;
      opt.textContent = sc.title;
      scenarioSelect.appendChild(opt);
    }
    scenarioSelect.value = state.scenario_key;
    const meta = scenariosMeta.find((s) => s.key === state.scenario_key);
    scenarioDesc.textContent = meta ? meta.description : "";
    renderVariantsUI(meta, state.variants);
    buildCilqrSpinboxes();
    syncCilqrSpinboxesFromState();
    updateUI();
    requestAnimationFrame(loop);
  }

  scenarioSelect.addEventListener("change", async () => {
    const key = scenarioSelect.value;
    const meta = scenariosMeta.find((s) => s.key === key);
    scenarioDesc.textContent = meta ? meta.description : "";
    state = await apiPost("/api/control", { action: "set_scenario", scenario: key });
    history = [];
    renderVariantsUI(meta, state.variants);
    updateUI();
  });

  if (profileSelect) {
    profileSelect.addEventListener("change", async () => {
      state = await apiPost("/api/control", { action: "set_vehicle_profile", profile: profileSelect.value });
      history = [];
      updateUI();
    });
  }

  if (hwaEngineSelect) {
    hwaEngineSelect.addEventListener("change", async () => {
      state = await apiPost("/api/control", { action: "set_hwa_engine", engine: hwaEngineSelect.value });
      history = [];
      updateUI();
    });
  }

  btnPlay.addEventListener("click", () => {
    playing = !playing;
    btnPlay.textContent = playing ? "⏸ Pause" : "▶ Play";
  });

  btnStep.addEventListener("click", async () => {
    playing = false;
    btnPlay.textContent = "▶ Play";
    state = await apiPost("/api/step", { steps: 1 });
    pushHistory(state);
    updateUI();
  });

  btnReset.addEventListener("click", async () => {
    state = await apiPost("/api/control", { action: "reset" });
    history = [];
    updateUI();
  });

  btnHwaToggle.addEventListener("click", async () => {
    const next = !state.hwa_enabled;
    state = await apiPost("/api/control", { action: "set_hwa", enabled: next });
    updateUI();
  });

  btnNudgeLeft.addEventListener("click", async () => {
    state = await apiPost("/api/control", { action: "nudge", dir: 1.0 });
  });
  btnNudgeRight.addEventListener("click", async () => {
    state = await apiPost("/api/control", { action: "nudge", dir: -1.0 });
  });

  document.querySelectorAll(".speed-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".speed-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      speedMul = parseFloat(b.dataset.speed);
    });
  });

  if (btnCilqrReset) {
    btnCilqrReset.addEventListener("click", async () => {
      state = await apiPost("/api/control", { action: "reset_cilqr_tuning" });
      syncCilqrSpinboxesFromState();
      updateUI();
    });
  }

  function pushHistory(s) {
    history.push({
      t: s.t_s,
      d: s.d_center,
      vlat: s.v_lat,
      ay: s.ay_mps2,
      steer: s.steer_deg,
    });
    if (history.length > MAX_HIST) history.shift();
  }

  function updateUI() {
    if (!state) return;
    el("hdr-t").textContent = state.t_s.toFixed(2) + " s";
    el("hdr-v").textContent = (state.v_ego * 3.6).toFixed(1) + " km/h";
    if (el("hdr-acc")) {
      el("hdr-acc").textContent = state.acc_mode === "FOLLOW" && state.lead_gap_m != null
        ? `FOLLOW (${state.lead_gap_m.toFixed(1)}m)`
        : "CRUISE";
    }
    el("hdr-cycle").textContent = state.cycle_ms.toFixed(2) + " ms";

    const badge = el("active-fn-badge");
    if (badge) {
      badge.textContent = "ACTIVE: " + state.active_function;
      badge.className = "fn-badge fn-" + state.active_function.toLowerCase();
    }

    btnHwaToggle.textContent = state.hwa_enabled ? "HWA: ON" : "HWA: OFF";
    btnHwaToggle.className = "m3-toggle " + (state.hwa_enabled ? "on" : "off");

    const elkPill = el("elk-status-pill");
    elkPill.textContent = (state.elk_active_mode === "SCANNING" && state.hwa_enabled)
      ? "ELK ONLY (LKA OFF)"
      : state.elk_active_mode;
    elkPill.className = "m3-badge " + (
      state.elk_active_mode === "ELK" ? "elk" :
      state.elk_active_mode === "LKA" ? "lka" :
      state.elk_active_mode === "CUT_OFF" ? "cutoff" : "scan"
    );

    const dEl = el("val-d");
    const vEl = el("val-vlat");
    dEl.textContent = Math.abs(state.d_center).toFixed(3) + " m";
    vEl.textContent = Math.abs(state.v_lat).toFixed(3) + " m/s";
    syncCilqrSpinboxesFromState();
    dEl.parentElement.className = "cutoff-item" + (Math.abs(state.d_center) < 0.10 ? " ok" : "");
    vEl.parentElement.className = "cutoff-item" + (Math.abs(state.v_lat) < 0.15 ? " ok" : "");

    if (profileSelect && state.vehicle_profile) profileSelect.value = state.vehicle_profile;
    if (hwaEngineSelect && state.hwa_engine) hwaEngineSelect.value = state.hwa_engine;
    el("val-hwa-ms").textContent = (state.hwa_compute_ms || 0).toFixed(2) + " ms";
    el("val-elk-ms").textContent = (state.elk_compute_ms || 0).toFixed(2) + " ms";
    el("val-mpc").textContent = (state.mpc_status || "ok") + (state.supervisor_limited ? " [SUP]" : "");
    el("val-steer").textContent = state.steer_deg.toFixed(2) + "° / " + (state.steer_cmd_deg || 0).toFixed(2) + "°";
    el("val-ay").textContent = state.ay_mps2.toFixed(2) + " / " + (state.slip_deg || 0).toFixed(1) + "°";
    el("val-mu").textContent = (state.mu || 1.0).toFixed(2) + " (" + (state.bank_deg || 0).toFixed(1) + "°)";
    el("val-wind").textContent = (state.crosswind_mps || 0).toFixed(1) + " m/s";
    el("val-width").textContent = (state.true_left_w + state.true_right_w).toFixed(2) + " m";

    const flagsBox = el("edge-flags");
    flagsBox.innerHTML = "";
    if (!state.edge_flags || state.edge_flags.length === 0) {
      const sp = document.createElement("span");
      sp.className = "flag-ok";
      sp.textContent = "Nominal Tracking";
      flagsBox.appendChild(sp);
    } else {
      for (const f of state.edge_flags) {
        const sp = document.createElement("span");
        sp.className = "flag-warn";
        sp.textContent = f;
        flagsBox.appendChild(sp);
      }
    }

    drawRoad();
    drawCharts();
  }

  function resizeCanvas(c) {
    const dpr = window.devicePixelRatio || 1;
    const rect = c.getBoundingClientRect();
    if (c.width !== Math.floor(rect.width * dpr) || c.height !== Math.floor(rect.height * dpr)) {
      c.width = Math.floor(rect.width * dpr);
      c.height = Math.floor(rect.height * dpr);
    }
    return { w: c.width, h: c.height, dpr };
  }

  function drawRoad() {
    const { w, h } = resizeCanvas(roadCanvas);
    const ctx = roadCanvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    if (!state) return;

    // World view: x forward [-10m .. +52m], y left [-8.5m .. +8.5m] for balanced aspect ratio
    const xMin = -10, xMax = 52;
    const scaleX = w / (xMax - xMin);
    const scaleY = h / 17.0;
    const toPx = (x, y) => [
      (x - xMin) * scaleX,
      h * 0.5 - y * scaleY,
    ];

    // Helper: road centerline y(x) relative to ego
    const trueY = (x, offset) => state.true_c2 * x * x - state.d_center + offset;
    const rawY = (x, c0, c2) => c2 * x * x + c0;

    // Draw asphalt band
    ctx.fillStyle = "#111827";
    ctx.beginPath();
    for (let x = xMin; x <= xMax; x += 2) {
      const [px, py] = toPx(x, trueY(x, state.true_left_w + 3.5));
      if (x === xMin) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    for (let x = xMax; x >= xMin; x -= 2) {
      const [px, py] = toPx(x, trueY(x, -(state.true_right_w + 3.5)));
      ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fill();

    // Draw lane lines (truth)
    function drawLine(yFn, color, width, dashed) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dashed ? [14, 12] : []);
      ctx.beginPath();
      for (let x = xMin; x <= xMax; x += 2) {
        const [px, py] = toPx(x, yFn(x));
        if (x === xMin) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Road center reference (faint)
    drawLine((x) => trueY(x, 0), "rgba(148,163,184,0.22)", 1.2, true);
    // True left & right boundaries (fade out when perception reports LOST)
    const leftCol = state.left_line_lost ? "rgba(226,232,240,0.12)" : "#e2e8f0";
    const rightCol = state.right_line_lost ? "rgba(226,232,240,0.12)" : "#e2e8f0";
    drawLine((x) => trueY(x, state.true_left_w), leftCol, state.left_line_lost ? 1.2 : 2.2, state.left_type === "dashed" || state.left_line_lost);
    drawLine((x) => trueY(x, -state.true_right_w), rightCol, state.right_line_lost ? 1.2 : 2.2, (state.right_type === "dashed" && state.mixed_divider_d === null) || state.right_line_lost);

    // Mixed lane 4.5m divider
    if (state.mixed_divider_d !== null) {
      drawLine((x) => trueY(x, state.mixed_divider_d), "#38bdf8", 2.2, true);
    }

    // Raw perception faulty lines (orange dashed) only on perception-fault / widening / mixed-lane cases
    const hasPerceptionFault = ["lcc_line_fault", "lcc_curvature_error", "elk_widening_lane", "elk_mixed_45m"].includes(state.scenario_key);
    if (hasPerceptionFault && state.edge_flags && state.edge_flags.length > 0) {
      drawLine((x) => rawY(x, state.raw_left_c0, state.raw_c2), "#fb923c", 2.0, true);
      drawLine((x) => rawY(x, state.raw_right_c0, state.raw_c2), "#fb923c", 2.0, true);
    }

    // Draw Trajectories: rotate from Ego BASE_LINK into road display frame by psi_deg
    const psiRad = (state.psi_deg * Math.PI) / 180.0;
    const cPsi = Math.cos(psiRad), sPsi = Math.sin(psiRad);
    function drawTraj(pts, color, width, dashed) {
      if (!pts || pts.length < 2) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dashed ? [8, 6] : []);
      ctx.beginPath();
      pts.forEach(([x, y], idx) => {
        const xr = x * cPsi - y * sPsi;
        const yr = x * sPsi + y * cPsi;
        const [px, py] = toPx(xr, yr);
        if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    }

    if (state.hwa_enabled) {
      drawTraj(state.hwa_traj, "#14b8a6", state.active_function === "HWA" ? 3.8 : 1.8, state.active_function !== "HWA");
    }
    if (state.elk_traj && state.elk_traj.length > 1) {
      const col = state.elk_active_mode === "ELK" ? "#ef4444" : "#f59e0b";
      drawTraj(state.elk_traj, col, 4.2, false);
    }

    function roundBox(x, y, rw, rh, r) {
      const rad = Math.min(r, Math.abs(rw) * 0.45, Math.abs(rh) * 0.45);
      ctx.beginPath();
      if (ctx.roundRect) {
        ctx.roundRect(x, y, rw, rh, rad);
      } else {
        ctx.rect(x, y, rw, rh);
      }
    }

    function drawWheel(wx, wy, ww, wh, angleRad) {
      ctx.save();
      ctx.translate(wx, wy);
      if (angleRad) ctx.rotate(angleRad);
      ctx.fillStyle = "#090d16";
      ctx.strokeStyle = "#475569";
      ctx.lineWidth = 1.0;
      roundBox(-ww / 2, -wh / 2, ww, wh, 2.5);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    function drawCarModel(bw, bh, cTop, cBot, borderCol, steerCanvasRad, isEgo) {
      // Soft ground shadow
      ctx.save();
      ctx.fillStyle = "rgba(0, 0, 0, 0.45)";
      roundBox(-bw * 0.50 + 2, -bh * 0.50 + 3, bw, bh, bh * 0.24);
      ctx.fill();
      ctx.restore();

      // Headlight beams for Ego
      if (isEgo) {
        const beamGrad = ctx.createLinearGradient(bw * 0.48, 0, bw * 1.65, 0);
        beamGrad.addColorStop(0, "rgba(254, 249, 195, 0.24)");
        beamGrad.addColorStop(1, "rgba(254, 249, 195, 0.0)");
        ctx.fillStyle = beamGrad;
        ctx.beginPath();
        ctx.moveTo(bw * 0.46, -bh * 0.36);
        ctx.lineTo(bw * 1.65, -bh * 0.68);
        ctx.lineTo(bw * 1.65, bh * 0.68);
        ctx.lineTo(bw * 0.46, bh * 0.36);
        ctx.closePath();
        ctx.fill();
      }

      // 4 Wheels (rear fixed, front steerable)
      const ww = bw * 0.21, wh = bh * 0.17;
      drawWheel(-bw * 0.30, -bh * 0.48, ww, wh, 0);
      drawWheel(-bw * 0.30, bh * 0.48, ww, wh, 0);
      drawWheel(bw * 0.30, -bh * 0.48, ww, wh, steerCanvasRad);
      drawWheel(bw * 0.30, bh * 0.48, ww, wh, steerCanvasRad);

      // Side mirrors
      ctx.fillStyle = cTop;
      ctx.strokeStyle = borderCol;
      ctx.lineWidth = 1.0;
      for (const sgn of [-1, 1]) {
        roundBox(bw * 0.14, sgn * bh * 0.48 - (sgn > 0 ? 1 : bh * 0.13), bw * 0.08, bh * 0.14, 2);
        ctx.fill();
        ctx.stroke();
      }

      // Aerodynamic car body
      const grad = ctx.createLinearGradient(-bw * 0.5, -bh * 0.5, bw * 0.5, bh * 0.5);
      grad.addColorStop(0, cBot);
      grad.addColorStop(0.5, cTop);
      grad.addColorStop(1, cBot);
      ctx.fillStyle = grad;
      ctx.strokeStyle = borderCol;
      ctx.lineWidth = isEgo ? 1.8 : 1.3;
      ctx.beginPath();
      ctx.moveTo(-bw * 0.48, -bh * 0.42);
      ctx.quadraticCurveTo(-bw * 0.52, 0, -bw * 0.48, bh * 0.42);
      ctx.lineTo(bw * 0.34, bh * 0.44);
      ctx.quadraticCurveTo(bw * 0.51, bh * 0.38, bw * 0.51, 0);
      ctx.quadraticCurveTo(bw * 0.51, -bh * 0.38, bw * 0.34, -bh * 0.44);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      // Hood crease lines
      ctx.strokeStyle = "rgba(255,255,255,0.16)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(bw * 0.22, -bh * 0.26); ctx.lineTo(bw * 0.45, -bh * 0.20);
      ctx.moveTo(bw * 0.22, bh * 0.26); ctx.lineTo(bw * 0.45, bh * 0.20);
      ctx.stroke();

      // Greenhouse: front windshield + roof + rear window
      ctx.fillStyle = "#0f172a";
      ctx.beginPath();
      ctx.moveTo(-bw * 0.34, -bh * 0.33);
      ctx.lineTo(bw * 0.22, -bh * 0.35);
      ctx.lineTo(bw * 0.22, bh * 0.35);
      ctx.lineTo(-bw * 0.34, bh * 0.33);
      ctx.closePath();
      ctx.fill();

      // Roof panel inside cabin
      ctx.fillStyle = cTop;
      roundBox(-bw * 0.21, -bh * 0.28, bw * 0.27, bh * 0.56, 3);
      ctx.fill();

      // Windshield glare highlight
      ctx.fillStyle = "rgba(186, 230, 253, 0.22)";
      ctx.beginPath();
      ctx.moveTo(bw * 0.08, -bh * 0.30);
      ctx.lineTo(bw * 0.20, -bh * 0.33);
      ctx.lineTo(bw * 0.20, bh * 0.05);
      ctx.lineTo(bw * 0.08, bh * 0.15);
      ctx.closePath();
      ctx.fill();

      // Headlights (front +x) & Taillights (rear -x)
      ctx.fillStyle = "#fef08a";
      roundBox(bw * 0.44, -bh * 0.37, bw * 0.06, bh * 0.16, 2); ctx.fill();
      roundBox(bw * 0.44, bh * 0.21, bw * 0.06, bh * 0.16, 2); ctx.fill();

      ctx.fillStyle = "#ef4444";
      roundBox(-bw * 0.50, -bh * 0.38, bw * 0.05, bh * 0.18, 2); ctx.fill();
      roundBox(-bw * 0.50, bh * 0.20, bw * 0.05, bh * 0.18, 2); ctx.fill();
    }

    function drawTruckModel(bw, bh) {
      // Shadow
      ctx.fillStyle = "rgba(0,0,0,0.48)";
      roundBox(-bw * 0.5 + 3, -bh * 0.5 + 4, bw, bh, 4);
      ctx.fill();

      // 6 Wheel sets (tandem rear + steer front)
      const ww = bw * 0.09, wh = bh * 0.15;
      for (const xw of [-bw * 0.38, -bw * 0.25, bw * 0.38]) {
        drawWheel(xw, -bh * 0.49, ww, wh, 0);
        drawWheel(xw, bh * 0.49, ww, wh, 0);
      }

      // Trailer box (-0.50 .. +0.23)
      const tGrad = ctx.createLinearGradient(0, -bh * 0.46, 0, bh * 0.46);
      tGrad.addColorStop(0, "#475569");
      tGrad.addColorStop(0.5, "#94a3b8");
      tGrad.addColorStop(1, "#475569");
      ctx.fillStyle = tGrad;
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 1.3;
      roundBox(-bw * 0.50, -bh * 0.46, bw * 0.73, bh * 0.92, 3);
      ctx.fill();
      ctx.stroke();

      // Trailer roof ribs
      ctx.strokeStyle = "rgba(15, 23, 42, 0.35)";
      ctx.lineWidth = 1;
      for (let rx = -bw * 0.42; rx <= bw * 0.16; rx += bw * 0.09) {
        ctx.beginPath();
        ctx.moveTo(rx, -bh * 0.42);
        ctx.lineTo(rx, bh * 0.42);
        ctx.stroke();
      }

      // Hitch bar
      ctx.fillStyle = "#1e293b";
      ctx.fillRect(bw * 0.22, -bh * 0.16, bw * 0.06, bh * 0.32);

      // Tractor cab (+0.26 .. +0.50)
      ctx.fillStyle = "#7c3aed";
      ctx.strokeStyle = "#ddd6fe";
      ctx.lineWidth = 1.3;
      roundBox(bw * 0.26, -bh * 0.43, bw * 0.24, bh * 0.86, 5);
      ctx.fill();
      ctx.stroke();

      // Cab windshield
      ctx.fillStyle = "#0f172a";
      roundBox(bw * 0.37, -bh * 0.36, bw * 0.08, bh * 0.72, 2);
      ctx.fill();

      // Lights
      ctx.fillStyle = "#fef08a";
      ctx.fillRect(bw * 0.47, -bh * 0.36, bw * 0.03, bh * 0.15);
      ctx.fillRect(bw * 0.47, bh * 0.21, bw * 0.03, bh * 0.15);
      ctx.fillStyle = "#ef4444";
      ctx.fillRect(-bw * 0.50, -bh * 0.40, bw * 0.025, bh * 0.16);
      ctx.fillRect(-bw * 0.50, bh * 0.24, bw * 0.025, bh * 0.16);
    }

    function drawMotorbikeModel(bw, bh) {
      // Front & rear tires
      ctx.fillStyle = "#090d16";
      roundBox(-bw * 0.48, -bh * 0.16, bw * 0.28, bh * 0.32, 2); ctx.fill();
      roundBox(bw * 0.20, -bh * 0.16, bw * 0.28, bh * 0.32, 2); ctx.fill();

      // Bike body
      ctx.fillStyle = "#f59e0b";
      ctx.strokeStyle = "#fef3c7";
      ctx.lineWidth = 1.1;
      roundBox(-bw * 0.30, -bh * 0.28, bw * 0.62, bh * 0.56, 4);
      ctx.fill();
      ctx.stroke();

      // Handlebars
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.moveTo(bw * 0.18, -bh * 0.48);
      ctx.lineTo(bw * 0.14, bh * 0.48);
      ctx.stroke();

      // Rider shoulders & helmet
      ctx.fillStyle = "#1e293b";
      roundBox(-bw * 0.16, -bh * 0.38, bw * 0.24, bh * 0.76, 4);
      ctx.fill();
      ctx.fillStyle = "#fde047";
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.0;
      ctx.beginPath();
      ctx.arc(-bw * 0.02, 0, Math.max(3.2, bh * 0.26), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Headlight & taillight
      ctx.fillStyle = "#fef08a";
      ctx.fillRect(bw * 0.30, -bh * 0.12, bw * 0.08, bh * 0.24);
      ctx.fillStyle = "#ef4444";
      ctx.fillRect(-bw * 0.34, -bh * 0.12, bw * 0.06, bh * 0.24);
    }

    // Draw traffic objects oriented along local road tangent with realistic aspect ratio
    for (const o of state.objects) {
      const yObj = trueY(o.s_rel, o.d_world);
      const [cx, cy] = toPx(o.s_rel, yObj);
      const bh = o.width * scaleY * 0.88;
      const minAspect = o.kind === "truck" ? 3.5 : (o.kind === "motorbike" ? 2.1 : 2.15);
      const bw = Math.max(o.length * scaleX, bh * minAspect);
      const dyDx = 2.0 * state.true_c2 * o.s_rel;
      const screenAngle = -Math.atan2(dyDx * scaleY, scaleX);

      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(screenAngle);
      if (o.kind === "truck") {
        drawTruckModel(bw, bh);
      } else if (o.kind === "motorbike") {
        drawMotorbikeModel(bw, bh);
      } else {
        drawCarModel(bw, bh, "#64748b", "#334155", "#cbd5e1", 0, false);
      }
      ctx.restore();

      ctx.fillStyle = "#cbd5e1";
      ctx.font = "600 10px sans-serif";
      ctx.fillText(o.kind.toUpperCase(), cx - bw * 0.35, cy - bh * 0.62 - 4);
    }

    // Draw Ego vehicle with natural car proportions (no "EGO" text on roof)
    const [ex, ey] = toPx(0, 0);
    const eh = 1.92 * scaleY * 0.88;
    const ew = Math.max(4.6 * scaleX, eh * 2.15);
    const steerCanvasRad = -(state.steer_deg * Math.PI) / 180.0;
    ctx.save();
    ctx.translate(ex, ey);
    ctx.rotate(-(state.psi_deg * Math.PI) / 180.0);
    ctx.translate(ew * 0.24, 0);
    drawCarModel(ew, eh, "#1a73e8", "#0b57d0", "#a8c7fa", steerCanvasRad, true);
    ctx.restore();
  }

  function drawMiniChart(canvas, seriesList, minHalfRange, thresholdVal, unit) {
    const { w, h, dpr } = resizeCanvas(canvas);
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    // Dynamic auto-zoom: tight default range for readability, expands smoothly on large excursions
    let maxAbs = minHalfRange;
    for (const pt of history) {
      for (const s of seriesList) {
        const av = Math.abs(pt[s.key] || 0);
        if (av * 1.18 > maxAbs) maxAbs = av * 1.18;
      }
    }
    const yMin = -maxAbs;
    const yMax = maxAbs;
    const padY = 6 * dpr;
    const toY = (v) => padY + ((yMax - v) / (yMax - yMin)) * (h - 2 * padY);

    // Soft M3 tonal cut-off band
    if (thresholdVal !== null) {
      ctx.fillStyle = "rgba(47, 93, 62, 0.11)";
      const yHi = toY(thresholdVal);
      const yLo = toY(-thresholdVal);
      ctx.fillRect(0, yHi, w, yLo - yHi);
    }

    // Zero line
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, toY(0));
    ctx.lineTo(w, toY(0));
    ctx.stroke();

    // Threshold lines (+/- thresholdVal)
    if (thresholdVal !== null) {
      ctx.save();
      ctx.strokeStyle = "rgba(47, 93, 62, 0.65)";
      ctx.setLineDash([5, 4]);
      for (const tv of [thresholdVal, -thresholdVal]) {
        ctx.beginPath();
        ctx.moveTo(0, toY(tv));
        ctx.lineTo(w, toY(tv));
        ctx.stroke();
      }
      ctx.restore();
    }

    // Compact Y-axis scale labels
    ctx.fillStyle = "#737373";
    ctx.font = `${Math.round(10 * dpr)}px "JetBrains Mono", monospace`;
    const fmt = (v) => (v >= 0 ? "+" : "") + v.toFixed(2) + (unit ? " " + unit : "");
    ctx.fillText(fmt(yMax), 4 * dpr, 11 * dpr);
    ctx.fillText(fmt(yMin), 4 * dpr, h - 4 * dpr);

    if (history.length < 2) return;
    for (const s of seriesList) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2.2 * dpr;
      ctx.lineJoin = "round";
      ctx.beginPath();
      history.forEach((pt, i) => {
        const px = (i / (MAX_HIST - 1)) * w;
        const py = toY(pt[s.key]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }
  }

  function drawCharts() {
    drawMiniChart(chartD, [{ key: "d", color: "#262626" }], 0.25, 0.10, "m");
    drawMiniChart(chartVlat, [{ key: "vlat", color: "#525252" }], 0.35, 0.15, "m/s");
    drawMiniChart(chartDyn, [{ key: "ay", color: "#262626" }, { key: "steer", color: "#8a8a8a" }], 1.2, null, "");
  }

  let lastTime = performance.now();
  let accMs = 0;

  async function loop(now) {
    const dtMs = now - lastTime;
    lastTime = now;
    if (playing && !inFlight) {
      accMs += dtMs * speedMul;
      if (accMs >= 25.0) {
        const steps = Math.min(4, Math.floor(accMs / 25.0));
        accMs -= steps * 25.0;
        inFlight = true;
        try {
          state = await apiPost("/api/step", { steps });
          pushHistory(state);
          updateUI();
        } finally {
          inFlight = false;
        }
      }
    }
    requestAnimationFrame(loop);
  }

  init();
})();

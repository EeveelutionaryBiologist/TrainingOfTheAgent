/*
 * viewer.js — the replay page: load a transcript, replay it frame by frame with js/core/recorder.js, draw every
 * frame with the game's own renderer, and (when `transcript.telemetry` is present) stream frame-exact Cortex
 * decisions, thoughts/raw outputs, Hippocampus memory writes, and component activations alongside the replay.
 */
(function () {
  'use strict';
  const B = window.BOTA, host = window.BotaViewerHost, Recorder = window.BotaRecorder;
  const W = B.C.W, H = B.C.H, FPS = 60;
  const $ = (id) => document.getElementById(id);
  const ui = {
    pick: $('pick'), file: $('file'), title: $('title'), badge: $('badge'), canvas: $('game'), drop: $('drop'),
    stage: $('stage'), restart: $('restart'), back: $('back'), play: $('play'), frame: $('frame'), decision: $('decision'),
    speed: $('speed'), clock: $('clock'), keys: $('keys'), seek: $('seek'), pos: $('pos'), state: $('state'),
    note: $('note'), meta: $('meta'),
    toggleTrace: $('toggle-trace'), overlayWrap: $('overlay-wrap'), intentOverlay: $('intent-overlay'),
    tracePane: $('trace-pane'), traceFeed: $('trace-feed'), traceCount: $('trace-count'),
    traceFilters: $('trace-filters'), activeIntent: $('active-intent'),
    nodeCortex: $('node-cortex'), nodeHip: $('node-hip'), nodeCereb: $('node-cereb'),
    subCortex: $('sub-cortex'), subHip: $('sub-hip'), subCereb: $('sub-cereb'),
  };
  const ctx = ui.canvas.getContext('2d');

  // What main.js would do, minus keyboard and the frame loop. Nothing the replay does is persisted.
  B.storage.save = function () {};
  B.audio.muted = true;
  B.game = new B.Game();

  let info = null;          // /api/info
  let T = null;             // the transcript
  let label = '';
  let rp = null;            // Recorder.Replayer
  let verdict = null;       // result of rp.finish() once the end is reached
  let playing = false;
  let speed = 1;
  let target = null;        // frame being sought, or null
  let acc = 0, last = null;
  const tapSeen = new Map(); // key code → frame it was last pressed (taps last one frame; shown a little longer)

  // ---- telemetry state ------------------------------------------------------------------------------------
  let traceEvents = [];     // sorted array of telemetry events from T.telemetry.events
  let traceFilter = 'all';  // 'all' | 'cortex' | 'hippocampus'
  let traceOpen = true;     // user toggle when telemetry exists
  let renderedIdx = 0;      // count of traceEvents already processed into traceFeed
  let lastSyncFrame = -1;   // detects backward seek so we cleanly rebuild the feed
  let autoScroll = true;    // pauses when user scrolls up in the feed
  let curIntent = null;     // latest dispatched Cortex intent at rp.frame
  let lastCortexFrame = -999;
  let lastHipFrame = -999;
  let lastCortexTrigger = 'idle';
  let lastHipSummary = 'F1 (0,0)';

  const KEYS = [
    ['KeyW', 'W'], ['KeyA', 'A'], ['KeyS', 'S'], ['KeyD', 'D'],
    ['ArrowUp', '↑'], ['ArrowLeft', '←'], ['ArrowDown', '↓'], ['ArrowRight', '→'],
    ['KeyE', 'E'], ['Space', '␣'],
  ];
  const TAPS = new Set(['KeyE', 'Space']);
  ui.keys.innerHTML = KEYS.map(([code, text], i) => `${i === 4 || i === 8 ? '<i></i>' : ''}<kbd data-code="${code}" title="${code}">${text}</kbd>`).join('');
  const keyEls = new Map([...ui.keys.querySelectorAll('kbd')].map((el) => [el.dataset.code, el]));

  // ---- helpers --------------------------------------------------------------------------------------------
  function note(text, kind) { ui.note.textContent = text || ''; ui.note.className = kind || ''; }

  const fmt = (frames) => {
    const s = frames / FPS, m = Math.floor(s / 60);
    return `${m}:${(s - m * 60).toFixed(2).padStart(5, '0')}`;
  };

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // ---- telemetry rendering --------------------------------------------------------------------------------
  function setTracePaneVisible(show) {
    const has = traceEvents.length > 0;
    ui.toggleTrace.hidden = !has;
    ui.overlayWrap.hidden = !has;
    const open = has && show;
    ui.tracePane.hidden = !open;
    ui.toggleTrace.classList.toggle('on', open);
    fit();
  }

  function buildEventCard(ev) {
    const card = el('div', `ev ${ev.source || ''}`);
    card.dataset.frame = String(ev.frame ?? 0);
    card.title = `Jump to frame ${ev.frame ?? 0} (${fmt(ev.frame ?? 0)})`;

    const head = el('div', 'ev-head');
    const isCortex = ev.source === 'cortex';
    head.appendChild(el('span', 'ev-tag', isCortex ? 'CORTEX' : 'MEM'));
    if (isCortex && ev.trigger) head.appendChild(el('span', 'ev-trigger mono', ev.trigger));
    else if (!isCortex && ev.op) head.appendChild(el('span', 'ev-trigger mono', ev.op));
    if (ev.depth !== undefined && Array.isArray(ev.room)) {
      head.appendChild(el('span', 'mono', `F${ev.depth} (${ev.room[0]},${ev.room[1]})`));
    }
    head.appendChild(el('span', 'ev-time mono', fmt(ev.frame ?? 0)));
    card.appendChild(head);

    if (isCortex) {
      const it = ev.intent || {};
      const mode = it.mode || 'COMBAT';
      const cmd = el('div', 'ev-cmd mono');
      cmd.appendChild(el('span', `mode-${mode}`, mode));
      if (it.label) cmd.appendChild(document.createTextNode(` · ${it.label}`));
      else if (it.door_dir) cmd.appendChild(document.createTextNode(` · ${it.door_dir}`));
      card.appendChild(cmd);
      if (it.reason) card.appendChild(el('div', 'ev-reason', it.reason));
      if (ev.thinking) card.appendChild(el('div', 'ev-thought', ev.thinking));
      if (ev.notes) card.appendChild(el('div', 'ev-notes', `Notes: ${ev.notes}`));
      if (ev.raw || ev.llm) {
        const det = document.createElement('details');
        det.className = 'ev-raw';
        det.addEventListener('click', (e) => e.stopPropagation());
        const metaParts = [];
        if (ev.llm && ev.llm.model) metaParts.push(ev.llm.model);
        if (ev.llm && ev.llm.latency_ms !== undefined) metaParts.push(`${ev.llm.latency_ms} ms`);
        if (ev.llm && ev.llm.completion_tokens) metaParts.push(`${ev.llm.completion_tokens} tok`);
        if (ev.llm && ev.llm.fallback) metaParts.push('FALLBACK');
        det.appendChild(el('summary', 'mono', `Raw output${metaParts.length ? ` (${metaParts.join(' · ')})` : ''}`));
        const pre = el('pre', 'mono', ev.raw || JSON.stringify(ev.llm, null, 2));
        det.appendChild(pre);
        card.appendChild(det);
      }
    } else {
      card.appendChild(el('div', 'ev-cmd', ev.summary || ev.op || 'memory write'));
      if (ev.data && ev.data.notes) card.appendChild(el('div', 'ev-notes', ev.data.notes));
    }

    card.addEventListener('click', () => {
      if (!rp) return;
      playing = false;
      seek(Number(card.dataset.frame));
    });
    return card;
  }

  function resetTraceDisplay() {
    renderedIdx = 0;
    lastSyncFrame = -1;
    curIntent = null;
    lastCortexFrame = -999;
    lastHipFrame = -999;
    lastCortexTrigger = 'idle';
    lastHipSummary = 'F1 (0,0)';
    ui.traceFeed.innerHTML = '';
    autoScroll = true;
  }

  function syncTrace(frame) {
    if (!traceEvents.length) return;
    if (frame < lastSyncFrame) resetTraceDisplay();
    lastSyncFrame = frame;

    const frag = document.createDocumentFragment();
    let appended = 0;
    while (renderedIdx < traceEvents.length && (traceEvents[renderedIdx].frame ?? 0) <= frame) {
      const ev = traceEvents[renderedIdx++];
      if (ev.source === 'cortex') {
        lastCortexFrame = ev.frame ?? frame;
        lastCortexTrigger = ev.trigger || 'plan';
        if (ev.intent) curIntent = ev.intent;
      } else if (ev.source === 'hippocampus') {
        lastHipFrame = ev.frame ?? frame;
        if (ev.depth !== undefined && Array.isArray(ev.room)) {
          lastHipSummary = `F${ev.depth} (${ev.room[0]},${ev.room[1]})`;
        }
      }
      if (traceFilter === 'all' || ev.source === traceFilter) {
        frag.appendChild(buildEventCard(ev));
        appended++;
      }
    }
    if (appended > 0) {
      ui.traceFeed.appendChild(frag);
      if (autoScroll) ui.traceFeed.scrollTop = ui.traceFeed.scrollHeight;
    }

    // Update 3-component activation LEDs & active intent banner
    const fskip = frameSkip();
    const cortexActive = frame - lastCortexFrame >= 0 && frame - lastCortexFrame < 28;
    const hipActive = frame - lastHipFrame >= 0 && frame - lastHipFrame < 20;
    const playingNow = rp && frame >= T.startFrame && !rp.done;
    const cerebPulse = playingNow && ((frame - T.startFrame) % fskip < Math.max(2, Math.ceil(fskip / 2)));

    ui.nodeCortex.classList.toggle('active', cortexActive);
    ui.nodeHip.classList.toggle('active', hipActive);
    ui.nodeCereb.classList.toggle('active', cerebPulse);

    ui.subCortex.textContent = lastCortexTrigger;
    ui.subHip.textContent = lastHipSummary;
    const mode = curIntent ? curIntent.mode : 'COMBAT';
    ui.subCereb.textContent = mode === 'GOTO_POINT' ? 'GOTO' : mode === 'BOMB_POINT' ? 'BOMB' : mode;

    if (curIntent) {
      const parts = [curIntent.mode];
      if (curIntent.label) parts.push(curIntent.label);
      if (curIntent.reason) parts.push(curIntent.reason);
      ui.activeIntent.textContent = parts.join(' · ');
    } else {
      ui.activeIntent.textContent = frame < T.startFrame ? 'Floor intro / setup…' : 'COMBAT · reactive control';
    }
    ui.traceCount.textContent = `${renderedIdx} / ${traceEvents.length}`;
  }

  function drawIntentOverlay() {
    if (!rp || !curIntent || !traceEvents.length || !ui.intentOverlay.checked) return;
    if (curIntent.mode !== 'GOTO_POINT' && curIntent.mode !== 'BOMB_POINT') return;
    const rawTx = Array.isArray(curIntent.target) ? curIntent.target[0] : curIntent.target_x;
    const rawTy = Array.isArray(curIntent.target) ? curIntent.target[1] : curIntent.target_y;
    if (typeof rawTx !== 'number' || typeof rawTy !== 'number') return;
    const g = B.game;
    if (!g || !g.player || g.state !== 'play') return;
    const sc = B.renderScale || 1;
    const hudH = (B.C && B.C.HUD_H) || 64;
    const px = g.player.x * sc, py = (g.player.y + hudH) * sc;
    const tx = rawTx * sc, ty = (rawTy + hudH) * sc;
    const col = curIntent.mode === 'BOMB_POINT' ? '#ff7b6b' : '#f2c14e';

    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.globalAlpha = 0.72;
    ctx.lineWidth = Math.max(1.5, 2 * sc);
    ctx.setLineDash([6 * sc, 5 * sc]);
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(tx, ty);
    ctx.stroke();

    ctx.setLineDash([]);
    const r = (12 + 3 * Math.sin(rp.frame * 0.25)) * sc;
    ctx.beginPath();
    ctx.arc(tx, ty, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(tx, ty, 3 * sc, 0, Math.PI * 2);
    ctx.fill();

    if (curIntent.label) {
      ctx.font = `600 ${Math.max(10, Math.round(11 * sc))}px ui-monospace, monospace`;
      ctx.textAlign = 'center';
      ctx.globalAlpha = 0.9;
      ctx.fillText(curIntent.label, tx, ty - r - 5 * sc);
    }
    ctx.restore();
  }

  // ---- loading --------------------------------------------------------------------------------------------
  function needsReload(t) {
    const want = t.meta && t.meta.detMath !== undefined ? !!t.meta.detMath : true;
    return want !== host.detMath ? want : null;
  }

  function reloadWithMath(detMath, hash) {
    const url = new URL(location.href);
    if (detMath) url.searchParams.delete('math'); else url.searchParams.set('math', 'native');
    url.hash = hash;
    location.replace(url.href);   // the query changes, so this loads the page anew
  }

  function load(t, name, source) {
    try { Recorder.validate(t); } catch (err) { note(`Not a transcript: ${err.message}`, 'bad'); return; }
    const math = needsReload(t);
    if (math !== null) {
      if (source && source.id !== undefined) return reloadWithMath(math, `t=${source.id}`);
      try { sessionStorage.setItem('bota.viewer.pending', JSON.stringify({ name, t })); } catch (e) {
        note('This recording was made with a different math setting and is too large to carry over a reload; reopen it after reloading with ' + (math ? 'no ?math parameter' : '?math=native'), 'bad');
        return;
      }
      return reloadWithMath(math, 'local');
    }
    T = t; label = name;
    target = null;
    ui.badge.hidden = true;
    ui.drop.hidden = true;
    ui.seek.max = String(T.endFrame);
    const sc = T.scenario, r = T.result || {};
    ui.title.textContent = `${name} · ${sc.kind} · seed ${sc.seed} · ${r.reason || '?'} after ${r.decisions ?? '?'} decisions`;

    const tel = T.telemetry && Array.isArray(T.telemetry.events) ? T.telemetry : null;
    traceEvents = tel ? tel.events.slice().sort((a, b) => (a.frame ?? 0) - (b.frame ?? 0)) : [];
    resetTraceDisplay();
    setTracePaneVisible(traceOpen);

    ui.meta.textContent = JSON.stringify({
      meta: T.meta, scenario: T.scenario, result: T.result, frameSkip: T.frameSkip,
      startFrame: T.startFrame, endFrame: T.endFrame, keyEvents: T.keys.length / 3,
      telemetry: tel ? { cortex: tel.cortex, cerebellum: tel.cerebellum, events: traceEvents.length } : null,
      tampered: T.tampered, signature: T.signature,
    }, null, 2);
    const warn = [];
    if (T.tampered) warn.push('control calls changed this episode, so the replay will not match it');
    if (T.meta && T.meta.game && info && T.meta.game.commit !== info.game.commit) warn.push(`recorded on game ${String(T.meta.game.commit).slice(0, 7)}, viewing on ${info.game.commit.slice(0, 7)}`);
    if (info && !info.game.pinned) warn.push('the game checkout is not the pinned version');
    note(warn.join('; '), warn.length ? 'warn' : '');
    rebuild();
    playing = false;
    syncTrace(rp.frame);
    render();
  }

  function rebuild() {
    if (rp) rp.sim.releaseAll();
    rp = new Recorder.Replayer({ B, host }, T);
    verdict = null;
    tapSeen.clear();
    acc = 0;
  }

  async function fetchInfo() {
    try {
      const res = await fetch('/api/info');
      info = await res.json();
    } catch (e) { info = null; return; }
    const keep = ui.pick.value;
    ui.pick.length = 1;
    for (const t of info.transcripts) {
      const o = document.createElement('option');
      o.value = String(t.id);
      o.textContent = `${t.name} — ${t.kind}, ${t.reason || '?'}, ${t.decisions ?? '?'} decisions${t.hasTelemetry ? ' · trace' : ''}${t.tampered ? ', tampered' : ''}`;
      ui.pick.appendChild(o);
    }
    ui.pick.value = keep;
  }

  async function loadById(id) {
    try {
      const res = await fetch(`/api/transcripts/${id}`);
      if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
      const t = await res.json();
      const s = info && info.transcripts.find((x) => String(x.id) === String(id));
      ui.pick.value = String(id);
      history.replaceState(null, '', `#t=${id}`);
      load(t, s ? s.name : `#${id}`, { id });
    } catch (err) { note(`Could not load recording ${id}: ${err.message}`, 'bad'); }
  }

  function loadFile(file) {
    const reader = new FileReader();
    reader.onload = () => {
      let t;
      try { t = JSON.parse(reader.result); } catch (err) { note(`${file.name} is not JSON: ${err.message}`, 'bad'); return; }
      ui.pick.value = '';
      history.replaceState(null, '', location.pathname + location.search);
      load(t, file.name, null);
    };
    reader.readAsText(file);
  }

  // ---- stepping -------------------------------------------------------------------------------------------
  function advance(n, budget) {
    if (!rp) return 0;
    const t0 = host.realNow();
    let done = 0;
    while (done < n && !rp.done) {
      rp.step();
      done++;
      for (const code of rp.held) if (TAPS.has(code)) tapSeen.set(code, rp.frame);
      if ((done & 63) === 0 && host.realNow() - t0 > budget) break;
    }
    if (rp.done && !verdict) finish();
    return done;
  }

  function finish() {
    verdict = rp.finish();
    playing = false;
    ui.badge.hidden = false;
    ui.badge.textContent = verdict.ok ? '✓ ended in the recorded state' : '✗ differs from the recording';
    ui.badge.className = 'badge ' + (verdict.ok ? 'ok' : 'bad');
    ui.badge.title = `recorded ${verdict.expected}\nreplayed ${verdict.signature}`;
  }

  const cur = () => (target === null ? rp.frame : target);

  function seek(frame) {
    if (!rp) return;
    const f = Math.max(0, Math.min(T.endFrame, Math.round(frame)));
    if (f < rp.frame || verdict) { rebuild(); ui.badge.hidden = true; }
    target = f;
  }

  function togglePlay() {
    if (!rp) return;
    if (!playing && (rp.done || verdict)) { seek(0); }
    playing = !playing;
    acc = 0;
  }

  // ---- drawing --------------------------------------------------------------------------------------------
  function fit() {
    const pad = 16;
    const s = Math.max(0.1, Math.min((ui.stage.clientWidth - pad) / W, (ui.stage.clientHeight - pad) / H));
    const dpr = window.devicePixelRatio || 1;
    ui.canvas.style.width = Math.floor(W * s) + 'px';
    ui.canvas.style.height = Math.floor(H * s) + 'px';
    ui.canvas.width = Math.round(W * s * dpr);
    ui.canvas.height = Math.round(H * s * dpr);
    B.renderScale = ui.canvas.width / W;
    render();
  }

  function render() {
    if (!rp) { ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = '#0d0b0a'; ctx.fillRect(0, 0, ui.canvas.width, ui.canvas.height); return; }
    try {
      B.Renderer.frame(ctx, B.game);
      drawIntentOverlay();
    } catch (err) { note(`render failed: ${err.message}`, 'bad'); }
  }

  function updateUi() {
    const has = !!rp;
    for (const elBtn of [ui.restart, ui.back, ui.play, ui.frame, ui.decision, ui.seek]) elBtn.disabled = !has;
    if (!has) return;
    const f = rp.frame, g = B.game;
    ui.play.textContent = playing ? '⏸\uFE0E' : '▶\uFE0E';
    if (document.activeElement !== ui.seek) ui.seek.value = String(target === null ? f : target);
    ui.clock.textContent = `${fmt(f)} / ${fmt(T.endFrame)}`;
    const agent = f < T.startFrame ? `setup, agent from frame ${T.startFrame}` : `agent playing since frame ${T.startFrame}`;
    ui.pos.textContent = `frame ${f} / ${T.endFrame} · ${agent}${target !== null ? ' · seeking…' : ''}`;
    ui.state.textContent = g ? `state ${g.state} · floor ${g.depth}${g.player ? ` · health ${g.player.health}/${g.player.maxHealth}` : ''}` : '';
    for (const [code, kEl] of keyEls) {
      const tapped = TAPS.has(code) && tapSeen.has(code) && f - tapSeen.get(code) < 12;
      kEl.classList.toggle('on', rp.held.has(code) || tapped);
    }
    syncTrace(f);
  }

  function tick(ts) {
    const dt = last === null ? 0 : Math.min(0.1, (ts - last) / 1000);
    last = ts;
    if (rp) {
      let stepped = 0;
      if (target !== null) {
        stepped = advance(target - rp.frame, 12);
        if (rp.frame >= target || rp.done) target = null;
      } else if (playing && !rp.done) {
        acc += dt * speed * FPS;
        const n = Math.floor(acc);
        acc -= n;
        stepped = advance(n, 12);
      }
      if (stepped || target === null) render();
    }
    updateUi();
    requestAnimationFrame(tick);
  }

  // ---- controls -------------------------------------------------------------------------------------------
  const frameSkip = () => (T && T.frameSkip) || 4;
  ui.pick.addEventListener('change', () => { if (ui.pick.value !== '') loadById(ui.pick.value); });
  setInterval(() => { if (document.activeElement !== ui.pick) fetchInfo(); }, 5000);
  ui.file.addEventListener('change', () => { if (ui.file.files[0]) loadFile(ui.file.files[0]); ui.file.value = ''; });
  ui.restart.addEventListener('click', () => { playing = false; seek(0); });
  ui.back.addEventListener('click', () => { playing = false; seek(cur() - frameSkip()); });
  ui.play.addEventListener('click', togglePlay);
  ui.frame.addEventListener('click', () => { playing = false; seek(cur() + 1); });
  ui.decision.addEventListener('click', () => { playing = false; seek(cur() + frameSkip()); });
  ui.speed.addEventListener('change', () => { speed = Number(ui.speed.value); });
  ui.seek.addEventListener('input', () => seek(Number(ui.seek.value)));
  ui.toggleTrace.addEventListener('click', () => { traceOpen = !traceOpen; setTracePaneVisible(traceOpen); });
  ui.intentOverlay.addEventListener('change', () => render());
  ui.traceFeed.addEventListener('scroll', () => {
    const gap = ui.traceFeed.scrollHeight - ui.traceFeed.scrollTop - ui.traceFeed.clientHeight;
    autoScroll = gap < 36;
  });
  ui.traceFilters.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-filter]');
    if (!btn) return;
    traceFilter = btn.dataset.filter;
    for (const p of ui.traceFilters.querySelectorAll('.pill')) p.classList.toggle('active', p === btn);
    const f = rp ? rp.frame : 0;
    resetTraceDisplay();
    syncTrace(f);
  });

  const speeds = [...ui.speed.options].map((o) => o.value);
  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLSelectElement || (e.target instanceof HTMLInputElement && e.target.type !== 'range')) return;
    if (!rp) return;
    const k = e.key;
    if (k === ' ') togglePlay();
    else if (k === 'ArrowRight') { playing = false; seek(cur() + (e.shiftKey ? frameSkip() : 1)); }
    else if (k === 'ArrowLeft') { playing = false; seek(cur() - (e.shiftKey ? frameSkip() : 1)); }
    else if (k === 'Home') { playing = false; seek(0); }
    else if (k === 'End') { playing = false; seek(T.endFrame); }
    else if (k === '[' || k === ']') {
      const i = Math.max(0, Math.min(speeds.length - 1, speeds.indexOf(ui.speed.value) + (k === ']' ? 1 : -1)));
      ui.speed.value = speeds[i]; speed = Number(speeds[i]);
    } else return;
    e.preventDefault();
  });
  window.addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('dragging'); });
  window.addEventListener('dragleave', () => document.body.classList.remove('dragging'));
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    document.body.classList.remove('dragging');
    if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]);
  });
  new ResizeObserver(fit).observe(ui.stage);

  // ---- start ----------------------------------------------------------------------------------------------
  window.addEventListener('hashchange', () => {
    const h = location.hash.slice(1);
    if (h.startsWith('t=') && h.slice(2) !== ui.pick.value) loadById(h.slice(2));
  });
  (async () => {
    await fetchInfo();
    const hash = location.hash.slice(1);
    if (hash.startsWith('t=')) loadById(hash.slice(2));
    else if (hash === 'local') {
      let pending = null;
      try { pending = JSON.parse(sessionStorage.getItem('bota.viewer.pending')); sessionStorage.removeItem('bota.viewer.pending'); } catch (e) { /* none */ }
      if (pending) load(pending.t, pending.name, null);
    } else if (info && info.transcripts.length === 1) loadById(info.transcripts[0].id);
    fit();
    requestAnimationFrame(tick);
  })();
})();

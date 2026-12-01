"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  };
  const nf = new Intl.NumberFormat("nb-NO");
  const count = (n, one, many) => `${nf.format(n)} ${n === 1 ? one : many}`;

  const S = { status: null, view: "login" };
  let L = null; // tilstand for pågående økt

  // ------------------------------------------------------------------ felles
  async function api(path, opts = {}) {
    const init = { method: opts.method || "GET", credentials: "same-origin", headers: {} };
    if (opts.json !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(opts.json);
    }
    if (opts.body) init.body = opts.body;
    let res;
    try {
      res = await fetch(path, init);
    } catch (_) {
      throw new Error("Fikk ikke kontakt med serveren. Sjekk nettforbindelsen.");
    }
    let data = null;
    try {
      data = await res.json();
    } catch (_) {
      /* tomt svar */
    }
    if (res.status === 401 && path !== "/api/login") {
      show("login");
      throw new Error("Du er logget ut. Logg inn på nytt.");
    }
    if (!res.ok) throw new Error((data && data.detail) || `Serveren svarte med feil ${res.status}.`);
    return data;
  }

  let toastTimer = 0;
  function toast(message, isError) {
    const node = $("toast");
    node.textContent = message;
    node.classList.toggle("is-error", !!isError);
    node.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => (node.hidden = true), isError ? 6000 : 3500);
  }

  function show(view) {
    S.view = view;
    for (const section of document.querySelectorAll(".view")) section.hidden = section.id !== `v-${view}`;
    const tabbed = view === "home" || view === "kb" || view === "setup";
    $("tabs").hidden = !tabbed;
    document.body.classList.toggle("is-live", view === "live");
    for (const tab of $("tabs").querySelectorAll("button")) {
      if (tab.dataset.view === view) tab.setAttribute("aria-current", "page");
      else tab.removeAttribute("aria-current");
    }
    window.scrollTo(0, 0);
  }

  async function refreshStatus() {
    S.status = await api("/api/status");
    const name = S.status.app || "Svarklar";
    document.title = name;
    for (const node of document.querySelectorAll("[data-app-name]")) node.textContent = name;
    return S.status;
  }

  // ------------------------------------------------------------- innlogging
  $("login-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const error = $("login-error");
    error.hidden = true;
    try {
      await api("/api/login", { method: "POST", json: { code: $("login-code").value } });
      $("login-code").value = "";
      await enterApp();
    } catch (err) {
      error.textContent = err.message;
      error.hidden = false;
    }
  });

  async function enterApp() {
    const status = await refreshStatus();
    if (!status.authed) {
      $("login-form").hidden = !status.access_configured;
      $("login-closed").hidden = status.access_configured;
      show("login");
      return;
    }
    renderHome();
    show("home");
  }

  // ---------------------------------------------------------------- forside
  function check(title, sub, state) {
    const li = el("li", `is-${state}`);
    li.append(el("span", "dot"), el("span", "check-title", title), el("span", "check-sub", sub));
    return li;
  }

  function renderHome() {
    const s = S.status;
    const list = $("checks");
    list.replaceChildren();
    list.append(
      s.stt.configured
        ? check("Tale-til-tekst", `${s.stt.provider} ${s.stt.model} via ${s.stt.host}`, "ok")
        : check("Tale-til-tekst", "Mangler nøkkel. Legg inn SONIOX_API_KEY i Railway.", "off"),
      s.llm.configured
        ? check("Språkmodell", `${s.llm.model} via ${s.llm.host}`, "ok")
        : check("Språkmodell", "Mangler nøkkel. Legg inn LLM_API_KEY i Railway.", "off")
    );
    const kb = s.kb;
    if (!kb.chunks) {
      list.append(check("Fagbase", "Tom. Uten dokumenter bygger svarene bare på generell kunnskap.", "warn"));
    } else {
      const pending = kb.embedder && kb.embedded < kb.chunks ? ", indekseres fortsatt" : "";
      list.append(check("Fagbase", `${count(kb.documents, "dokument", "dokumenter")}, ${count(kb.chunks, "tekstbit", "tekstbiter")}${pending}`, "ok"));
    }
    if (!kb.persistent) {
      list.append(check("Lagring", "Fagbasen lagres ikke varig. Koble til Postgres (DATABASE_URL) i Railway.", "warn"));
    }
    $("btn-start").disabled = !s.stt.configured;
    $("start-hint").hidden = s.stt.configured && s.llm.configured;
  }

  $("btn-start").addEventListener("click", () => startLive("mic"));
  $("btn-demo").addEventListener("click", () => startLive("demo"));

  for (const tab of $("tabs").querySelectorAll("button")) {
    tab.addEventListener("click", async () => {
      const view = tab.dataset.view;
      try {
        if (view === "home") {
          await refreshStatus();
          renderHome();
        } else if (view === "kb") {
          await loadDocs();
        } else if (view === "setup") {
          await loadSetup();
        }
        show(view);
      } catch (err) {
        toast(err.message, true);
      }
    });
  }

  // ------------------------------------------------------------------- lyd
  function micErrorText(err) {
    const name = err && err.name;
    if (name === "NotAllowedError" || name === "SecurityError")
      return "Mikrofonen er blokkert. Tillat mikrofon for denne siden i nettleseren, og start på nytt.";
    if (name === "NotFoundError") return "Fant ingen mikrofon på denne enheten.";
    if (name === "NotReadableError") return "Mikrofonen er opptatt i en annen app. Lukk den og prøv igjen.";
    return "Fikk ikke startet lydopptak. Bruk nyeste Safari eller Chrome.";
  }

  async function startAudio() {
    if (!navigator.mediaDevices || !window.AudioContext && !window.webkitAudioContext) {
      throw new Error("no-audio");
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true },
    });
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = new Ctx({ latencyHint: "interactive" });
    if (!ctx.audioWorklet) {
      stream.getTracks().forEach((t) => t.stop());
      throw new Error("no-worklet");
    }
    await ctx.audioWorklet.addModule("/worklet.js");
    const source = ctx.createMediaStreamSource(stream);
    // Én utgang koblet til høyttaleren via et volum på null. Det spilles ingen lyd,
    // men Safari kjører bare lydnoder som henger sammen med utgangen.
    const node = new AudioWorkletNode(ctx, "pcm-downsampler", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      channelCount: 1,
    });
    const mute = ctx.createGain();
    mute.gain.value = 0;
    node.port.onmessage = (ev) => {
      if (!L) return;
      L.level = Math.min(1, ev.data.level * 9);
      if (L.ready && L.ws && L.ws.readyState === 1 && L.ws.bufferedAmount < 1_000_000) L.ws.send(ev.data.pcm);
    };
    source.connect(node);
    node.connect(mute);
    mute.connect(ctx.destination);
    if (ctx.state === "suspended") await ctx.resume();
    return { stream, ctx, source, node, mute };
  }

  function stopAudio() {
    if (!L || !L.audio) return;
    const { stream, ctx, source, node, mute } = L.audio;
    try {
      node.port.onmessage = null;
      source.disconnect();
      node.disconnect();
      mute.disconnect();
      stream.getTracks().forEach((t) => t.stop());
      ctx.close();
    } catch (_) {
      /* allerede lukket */
    }
    L.audio = null;
  }

  async function keepAwake() {
    try {
      if (L && "wakeLock" in navigator) L.wake = await navigator.wakeLock.request("screen");
    } catch (_) {
      /* ikke kritisk */
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (!L || document.visibilityState !== "visible") return;
    keepAwake();
    if (L.audio && L.audio.ctx.state === "suspended") L.audio.ctx.resume();
  });

  // ------------------------------------------------------------------- økt
  function resetLiveUi() {
    $("idle").hidden = false;
    $("idle").textContent = "Lytter. Forslaget kommer når noen stiller et spørsmål.";
    $("cue").hidden = true;
    $("cue").className = "cue";
    $("coach").hidden = true;
    $("latency").hidden = true;
    $("transcript").replaceChildren();
    $("timer").textContent = "0:00";
    $("mode").textContent = "Kobler til …";
    $("mic-dot").className = "mic-dot is-off";
    $("cal").hidden = true;
    $("summary").hidden = true;
    $("drawer").classList.remove("is-open");
    $("drawer-toggle").setAttribute("aria-expanded", "false");
  }

  async function startLive(mode) {
    if (L) return;
    L = { mode, ready: false, ended: false, turns: new Map(), order: [], tail: [], card: null, level: 0, rtt: null, summary: null, endReason: "" };
    resetLiveUi();
    show("live");
    if (mode === "mic") {
      try {
        L.audio = await startAudio();
      } catch (err) {
        L = null;
        show("home");
        toast(micErrorText(err), true);
        return;
      }
    }
    keepAwake();
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = "arraybuffer";
    L.ws = ws;
    ws.onopen = () => ws.send(JSON.stringify({ t: "start", mode }));
    ws.onmessage = (ev) => {
      if (typeof ev.data === "string") handle(JSON.parse(ev.data));
    };
    ws.onclose = () => {
      if (L && !L.ended) finishLive(L.ready ? "Mistet forbindelsen til serveren." : "Fikk ikke kontakt med serveren.");
    };
    L.pingId = setInterval(() => {
      if (ws.readyState === 1) ws.send(JSON.stringify({ t: "ping", ts: performance.now(), rtt: L.rtt }));
    }, 2000);
    L.frameId = requestAnimationFrame(drawLevel);
  }

  function drawLevel() {
    if (!L) return;
    $("mic-dot").style.setProperty("--level", L.level.toFixed(2));
    $("cal-level").style.setProperty("--level", L.level.toFixed(2));
    L.frameId = requestAnimationFrame(drawLevel);
  }

  function send(msg) {
    if (L && L.ws && L.ws.readyState === 1) L.ws.send(JSON.stringify(msg));
  }

  const MODES = { idle: "Lytter", question: "Spørsmål", answer: "Du svarer" };
  const modeText = (mode) => MODES[mode] || MODES.idle;

  function handle(msg) {
    if (!L) return;
    switch (msg.t) {
      case "ready":
        L.ready = true;
        L.startedAt = performance.now();
        L.timerId = setInterval(tick, 1000);
        $("mic-dot").className = msg.mode === "demo" ? "mic-dot is-demo" : "mic-dot";
        $("mode").textContent = modeText("idle");
        if (msg.needs_cal) openCal();
        break;
      case "pong":
        if (typeof msg.ts === "number") L.rtt = Math.round(performance.now() - msg.ts);
        break;
      case "mode":
        $("mode").textContent = modeText(msg.mode);
        break;
      case "tr":
        if (msg.full) {
          L.turns = new Map();
          L.order = [];
        }
        for (const turn of msg.turns) {
          if (!L.turns.has(turn.id)) L.order.push(turn.id);
          L.turns.set(turn.id, turn);
        }
        if (L.order.length > 60) {
          for (const id of L.order.splice(0, L.order.length - 60)) L.turns.delete(id);
        }
        L.tail = msg.tail || [];
        renderTranscript();
        break;
      case "block":
        if (L.card) {
          L.card.stale = true;
          L.card.follow = null;
          renderCard();
        }
        break;
      case "sg_start":
        L.card = { id: msg.id, early: !!msg.spec, text: "", sources: msg.sources || [], q: msg.q || "", by: msg.by || "", done: false, follow: null, stale: false };
        renderCard();
        if (msg.upd) pulse();
        break;
      case "sg_delta":
        if (L.card && L.card.id === msg.id) {
          L.card.text += msg.d;
          renderCard();
        }
        break;
      case "sg_end":
        if (L.card && L.card.id === msg.id) {
          L.card.done = true;
          renderCard();
        }
        break;
      case "sg_lock":
        if (L.card && L.card.id === msg.id) {
          const wasEarly = L.card.early;
          L.card.early = false;
          if (msg.q) L.card.q = msg.q; // nå kjenner vi hele spørsmålet
          renderCard();
          if (wasEarly) pulse();
        }
        showLatency(msg.m);
        break;
      case "sg_rev":
        showLatency(msg.m);
        break;
      case "sg_drop":
        if (msg.clear) {
          L.card = null;
          $("cue").hidden = true;
          $("coach").hidden = true;
          $("idle").textContent = "Ingenting å svare på akkurat nå.";
          $("idle").hidden = false;
        }
        break;
      case "follow":
        if (L.card && !L.card.stale) {
          L.card.follow = msg;
          renderCard();
        }
        break;
      case "cal":
        onCal(msg);
        break;
      case "info":
        toast(msg.msg);
        break;
      case "err":
        if (msg.fatal) {
          L.endReason = msg.msg;
          if (!L.ready) finishLive(msg.msg);
        } else {
          toast(msg.msg, true);
        }
        break;
      case "summary":
        L.summary = msg;
        break;
      case "ended":
        finishLive(L.endReason || msg.msg || "");
        break;
    }
  }

  function tick() {
    if (!L || !L.startedAt) return;
    if (L.mode === "demo") {
      $("timer").textContent = "Demo";
      return;
    }
    const s = Math.floor((performance.now() - L.startedAt) / 1000);
    $("timer").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  }

  function showLatency(m) {
    const chip = $("latency");
    let text = m.early ? "klar i forkant" : `${nf.format(m.e2e_ms)} ms`;
    if (m.revised && m.final_ms != null) text = `justert ${nf.format(m.final_ms)} ms`;
    chip.textContent = text;
    const value = m.revised && m.final_ms != null ? m.final_ms : m.e2e_ms;
    chip.classList.toggle("is-fast", value <= 300);
    chip.classList.toggle("is-slow", value > 700);
    chip.title = "Tid fra spørsmålet var ferdig stilt til første linje var på skjermen";
    chip.hidden = false;
  }

  function pulse() {
    const cue = $("cue");
    cue.classList.remove("just-ready");
    void cue.offsetWidth; // start animasjonen på nytt
    cue.classList.add("just-ready");
  }

  // ------------------------------------------------------------ svarkortet
  const RE_CORE = /^\**\s*KJERNE\s*\**\s*:\s*(.*)$/i;
  const RE_AVOID = /^\**\s*UNNG[ÅA]\s*\**\s*:\s*(.*)$/i;
  const RE_BULLET = /^(?:[•\-–*·]|\d+[.)])\s+(.*)$/;
  const RE_REF = /\[(\d+|GK)\]/gi;

  function parseCard(text, done) {
    const out = { line: "", points: [], avoid: "" };
    const lines = text.split("\n");
    lines.forEach((raw, i) => {
      const s = raw.trim();
      if (!s) return;
      const last = i === lines.length - 1 && !done;
      // en halvskrevet etikett («KJER», «UNN») skal ikke blinke forbi som tekst
      if (last && s.length < 8 && ("KJERNE:".startsWith(s.toUpperCase()) || "UNNGÅ:".startsWith(s.toUpperCase()))) return;
      if (last && /^[•\-–*·]$/.test(s)) return;
      let m;
      if ((m = s.match(RE_CORE))) out.line = m[1];
      else if ((m = s.match(RE_AVOID))) out.avoid = m[1];
      else if ((m = s.match(RE_BULLET))) out.points.push(m[1]);
      else if (!out.line) out.line = s;
      else out.points.push(s);
    });
    return out;
  }

  function fillWithRefs(node, text, used) {
    node.replaceChildren();
    let own = false;
    let cited = false;
    let lastIndex = 0;
    text.replace(RE_REF, (match, ref, offset) => {
      if (offset > lastIndex) node.append(text.slice(lastIndex, offset).replace(/\s+$/, ""));
      lastIndex = offset + match.length;
      if (ref.toUpperCase() === "GK") {
        own = true;
      } else {
        cited = true;
        used.add(Number(ref));
        node.append(el("sup", "ref", ref));
      }
      return match;
    });
    const rest = text.slice(lastIndex).replace(/\s*\[[^\]]*$/, ""); // halvferdig «[1»
    if (rest.trim()) node.append(rest);
    return { own: own || !cited, cited };
  }

  function renderCard() {
    const card = L && L.card;
    const cue = $("cue");
    if (!card) {
      cue.hidden = true;
      $("coach").hidden = true;
      return;
    }
    const parsed = parseCard(card.text, card.done);
    if (!parsed.line && !parsed.points.length) return;
    $("idle").hidden = true;
    cue.hidden = false;
    cue.classList.toggle("is-early", card.early);
    cue.classList.toggle("is-stale", card.stale);

    // Slutten av spørsmålet er det som teller; vis de siste ordene.
    let tail = card.q;
    if (tail.length > 96) {
      tail = tail.slice(-96);
      tail = `…${tail.slice(tail.indexOf(" ") + 1)}`;
    }
    $("asked").textContent = card.by ? `${card.by}: ${tail}` : tail;

    const used = new Set();
    const covered = new Set((card.follow && card.follow.covered) || []);
    const line = $("line");
    fillWithRefs(line, parsed.line, used);
    line.classList.toggle("is-covered", covered.has(0));

    const points = $("points");
    points.replaceChildren();
    parsed.points.forEach((text, i) => {
      const li = el("li");
      const info = fillWithRefs(li, text, used);
      if (info.own) li.classList.add("is-own");
      if (covered.has(i + 1)) li.classList.add("is-covered");
      points.append(li);
    });

    const avoid = $("avoid");
    avoid.hidden = !parsed.avoid;
    avoid.textContent = parsed.avoid ? `Unngå: ${parsed.avoid.replace(RE_REF, "").trim()}` : "";

    const now = $("now");
    const obs = $("obs");
    const follow = card.follow;
    if (follow && follow.next) {
      now.replaceChildren(el("span", "now-label", follow.done ? "Rund av" : "Si nå"), follow.next);
      now.classList.toggle("is-done", !!follow.done);
      now.hidden = false;
    } else {
      now.hidden = true;
    }
    obs.hidden = !(follow && follow.obs);
    obs.textContent = follow && follow.obs ? follow.obs : "";
    $("coach").hidden = now.hidden && obs.hidden;

    const sources = $("sources");
    sources.replaceChildren();
    const names = card.sources.filter((s) => used.has(s.n));
    if (names.length) {
      const unique = [...new Map(names.map((s) => [s.title, s])).values()];
      sources.append(el("span", "src-ok", "Fra fagbasen: "), unique.map((s) => s.title).join(", "));
    } else if (card.done) {
      sources.append(el("span", "src-own", "Ikke dekket av fagbasen. "), "Bygger på generell kunnskap.");
    }
  }

  // -------------------------------------------------------------- transkript
  function shortLabel(item) {
    if (item.role === "candidate") return "Du";
    const m = /Intervjuer (\w)/.exec(item.label || "");
    return m ? m[1] : "?";
  }

  function transcriptRow(item, live) {
    const li = el("li", live || item.live ? "is-live" : "");
    const who = el("button", item.role === "candidate" ? "who is-me" : "who", shortLabel(item));
    who.type = "button";
    who.setAttribute("aria-label", `${item.label}. Trykk for å bytte mellom deg og intervjuer.`);
    who.addEventListener("click", () =>
      send({ t: "role", sp: item.sp, role: item.role === "candidate" ? "interviewer" : "candidate" })
    );
    li.append(who, el("span", "said", item.text));
    return li;
  }

  function renderTranscript() {
    const list = $("transcript");
    const open = $("drawer").classList.contains("is-open");
    const ids = open ? L.order.slice(-30) : L.order.slice(-2);
    const rows = ids.map((id) => transcriptRow(L.turns.get(id), false));
    for (const item of L.tail) rows.push(transcriptRow(item, true));
    const nearBottom = list.scrollHeight - list.scrollTop - list.clientHeight < 48;
    list.replaceChildren(...(open ? rows : rows.slice(-2)));
    if (open && nearBottom) list.scrollTop = list.scrollHeight;
  }

  $("drawer-toggle").addEventListener("click", () => {
    const open = $("drawer").classList.toggle("is-open");
    $("drawer-toggle").setAttribute("aria-expanded", String(open));
    if (L) {
      renderTranscript();
      if (open) $("transcript").scrollTop = $("transcript").scrollHeight;
    }
  });

  $("btn-me").addEventListener("click", () => {
    send({ t: "me" });
    toast("Den som snakker nå, er merket som deg.");
  });
  $("btn-regen").addEventListener("click", () => send({ t: "regen" }));
  $("btn-stop").addEventListener("click", () => {
    if (!L) return;
    if (L.ready) send({ t: "stop" });
    else finishLive("");
  });

  // ------------------------------------------------------------- kalibrering
  function openCal() {
    $("cal-status").textContent = "Lytter …";
    $("cal-retry").hidden = true;
    $("cal").hidden = false;
    send({ t: "cal" });
  }

  function onCal(msg) {
    if ($("cal").hidden) return;
    if (msg.status === "ok") {
      $("cal-status").textContent = "Fant stemmen din.";
      setTimeout(() => ($("cal").hidden = true), 800);
    } else if (msg.status === "timeout") {
      $("cal-status").textContent = "Hørte ingenting. Sjekk at mikrofonen er tillatt og ikke dekket til.";
      $("cal-retry").hidden = false;
    }
  }

  $("cal-retry").addEventListener("click", openCal);
  $("cal-skip").addEventListener("click", () => {
    $("cal").hidden = true;
    send({ t: "cal_cancel" });
    toast("Trykk «Det er meg nå» første gang du svarer.");
  });

  // ---------------------------------------------------------------- avslutning
  function stat(label, value) {
    const wrap = el("div", "stat");
    wrap.append(el("dt", "", label), el("dd", "", value));
    return wrap;
  }

  function finishLive(reason) {
    if (!L || L.ended) return;
    L.ended = true;
    clearInterval(L.pingId);
    clearInterval(L.timerId);
    cancelAnimationFrame(L.frameId);
    stopAudio();
    if (L.wake) L.wake.release().catch(() => {});
    try {
      L.ws.close();
    } catch (_) {
      /* allerede lukket */
    }
    const wasReady = L.ready;
    const summary = L.summary;
    L = null;
    if (!wasReady) {
      show("home");
      if (reason) toast(reason, true);
      return;
    }
    $("cal").hidden = true;
    $("mic-dot").className = "mic-dot is-off";
    $("mode").textContent = "Avsluttet";
    const note = $("summary-reason");
    const sim = (summary && summary.sim) || {};
    let noteText = reason;
    if (sim.stt) {
      const what = sim.llm ? "hermet talegjenkjenning og hermet språkmodell" : "hermet talegjenkjenning";
      noteText = `Dette var en demo med ${what}. Tallene viser hvordan motoren arbeider, ikke hva du får med ekte tjenester og ekte stemmer.`;
    }
    note.hidden = !noteText;
    note.textContent = noteText;
    const stats = $("summary-stats");
    const list = $("summary-list");
    stats.replaceChildren();
    list.replaceChildren();
    if (summary && summary.questions) {
      stats.append(
        stat("Spørsmål med forslag", nf.format(summary.questions)),
        stat("Median til første linje", `${nf.format(summary.median_ms)} ms`),
        stat("Innen 300 ms", `${summary.under_300} av ${summary.questions}`),
        stat("Justert i etterkant", nf.format(summary.revised || 0))
      );
      summary.metrics.forEach((m, i) => {
        const li = el("li", m.e2e_ms <= 300 ? "is-fast" : "");
        const bar = el("span", "lat-bar");
        const fill = el("span");
        fill.style.setProperty("--w", Math.min(1, m.e2e_ms / 1500).toFixed(3));
        bar.append(fill);
        let value = m.early ? "i forkant" : `${nf.format(m.e2e_ms)} ms`;
        if (m.revised) value += ", justert";
        li.append(el("span", "num", String(i + 1)), bar, el("span", "lat-val", value));
        list.append(li);
      });
    } else {
      stats.append(stat("Spørsmål med forslag", "0"));
    }
    $("summary").hidden = false;
  }

  $("summary-close").addEventListener("click", async () => {
    $("summary").hidden = true;
    try {
      await refreshStatus();
      renderHome();
    } catch (_) {
      /* vises ved neste handling */
    }
    show("home");
  });

  // ----------------------------------------------------------------- fagbase
  function renderDocs(data) {
    const stats = data.stats;
    $("kb-stats").textContent = stats.chunks
      ? `${count(data.documents.length, "dokument", "dokumenter")}, ${count(stats.chunks, "tekstbit", "tekstbiter")}`
      : "";
    const list = $("kb-docs");
    list.replaceChildren();
    for (const doc of data.documents) {
      const li = el("li", "row");
      const main = el("div", "row-main");
      main.append(el("p", "row-title", doc.title));
      let sub = `${count(doc.n_chunks, "tekstbit", "tekstbiter")}, ${nf.format(doc.n_chars)} tegn`;
      if (doc.status === "indexing") sub = "Leses inn …";
      if (doc.status === "error") sub = `Kunne ikke leses inn. ${doc.error || ""}`;
      main.append(el("p", doc.status === "error" ? "row-sub is-off" : "row-sub", sub));
      const remove = el("button", "btn btn-outline btn-small", "Fjern");
      remove.type = "button";
      let armed = false;
      remove.addEventListener("click", async () => {
        if (!armed) {
          armed = true;
          remove.textContent = "Bekreft";
          remove.classList.add("btn-stop");
          setTimeout(() => {
            armed = false;
            remove.textContent = "Fjern";
            remove.classList.remove("btn-stop");
          }, 3500);
          return;
        }
        try {
          await api(`/api/kb/docs/${doc.id}`, { method: "DELETE" });
          toast(`Fjernet «${doc.title}».`);
          await loadDocs();
        } catch (err) {
          toast(err.message, true);
        }
      });
      li.append(main, remove);
      list.append(li);
    }
    $("kb-empty").hidden = data.documents.length > 0;
  }

  async function loadDocs() {
    renderDocs(await api("/api/kb/docs"));
  }

  $("kb-files").addEventListener("change", async (ev) => {
    const files = [...ev.target.files];
    if (!files.length) return;
    const progress = $("kb-progress");
    progress.replaceChildren();
    for (const file of files) {
      const li = el("li", "", `Leser «${file.name}» …`);
      progress.append(li);
      const form = new FormData();
      form.append("files", file, file.name);
      try {
        const res = await api("/api/kb/upload", { method: "POST", body: form });
        const r = res.results[0];
        li.className = r.ok ? "is-ok" : "is-off";
        li.textContent = r.ok ? `«${file.name}» er lagt til: ${count(r.n_chunks, "tekstbit", "tekstbiter")}.` : `«${file.name}»: ${r.error}`;
      } catch (err) {
        li.className = "is-off";
        li.textContent = `«${file.name}»: ${err.message}`;
      }
    }
    ev.target.value = "";
    await loadDocs().catch(() => {});
  });

  $("kb-paste-toggle").addEventListener("click", () => {
    const form = $("kb-paste");
    form.hidden = !form.hidden;
    $("kb-paste-toggle").setAttribute("aria-expanded", String(!form.hidden));
    if (!form.hidden) $("kb-paste-title").focus();
  });

  $("kb-paste").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    try {
      const res = await api("/api/kb/text", { method: "POST", json: { title: $("kb-paste-title").value, text: $("kb-paste-text").value } });
      toast(`Lagret i fagbasen: ${count(res.n_chunks, "tekstbit", "tekstbiter")}.`);
      $("kb-paste-title").value = "";
      $("kb-paste-text").value = "";
      $("kb-paste").hidden = true;
      $("kb-paste-toggle").setAttribute("aria-expanded", "false");
      await loadDocs();
    } catch (err) {
      toast(err.message, true);
    }
  });

  $("kb-search").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const q = $("kb-q").value.trim();
    if (!q) return;
    try {
      const res = await api("/api/kb/search", { method: "POST", json: { q } });
      const hits = $("kb-hits");
      hits.replaceChildren();
      const timing = $("kb-timing");
      timing.hidden = false;
      if (!res.hits.length) {
        timing.textContent = "Ingen treff. Da ville svaret blitt merket som generell kunnskap.";
        return;
      }
      const total = (res.timing.embed_ms || 0) + (res.timing.search_ms || 0);
      const kind = res.timing.mode === "hybrid" ? "meningssøk og ordsøk" : "kun ordsøk";
      timing.textContent = `Søket tok ${nf.format(Math.round(total * 10) / 10)} ms (${kind}).`;
      for (const hit of res.hits) {
        const li = el("li");
        li.append(el("p", "hit-title", hit.title), el("p", "hit-text", hit.text));
        hits.append(li);
      }
    } catch (err) {
      toast(err.message, true);
    }
  });

  // ------------------------------------------------------------------ oppsett
  async function loadSetup() {
    const [settings, status] = await Promise.all([api("/api/settings"), refreshStatus()]);
    $("set-scenario").value = settings.scenario;
    $("set-scenario").placeholder = settings.default_scenario;
    for (const radio of document.querySelectorAll('input[name="style"]')) radio.checked = radio.value === settings.style;
    for (const radio of document.querySelectorAll('input[name="lang"]')) radio.checked = radio.value === settings.lang;
    const kb = status.kb;
    $("diag-kb").textContent = kb.embed_status || "";
    if (!status.llm.configured) setDiag("diag-llm", "Mangler nøkkel. Legg inn LLM_API_KEY i Railway.", "off");
    if (!status.stt.configured) setDiag("diag-stt", "Mangler nøkkel. Legg inn SONIOX_API_KEY i Railway.", "off");
  }

  function setDiag(id, text, state) {
    const node = $(id);
    node.textContent = text;
    node.className = state ? `row-sub is-${state}` : "row-sub";
  }

  $("setup-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const style = document.querySelector('input[name="style"]:checked');
    const lang = document.querySelector('input[name="lang"]:checked');
    try {
      await api("/api/settings", {
        method: "PUT",
        json: { scenario: $("set-scenario").value, style: style && style.value, lang: lang && lang.value },
      });
      toast("Oppsett lagret.");
    } catch (err) {
      toast(err.message, true);
    }
  });

  $("btn-diag-llm").addEventListener("click", async (ev) => {
    const button = ev.currentTarget;
    button.disabled = true;
    setDiag("diag-llm", "Tester fem kall …");
    try {
      const res = await api("/api/diag/llm", { method: "POST" });
      if (res.ok) {
        const t = res.ttft_ms;
        setDiag("diag-llm", `${res.model}: første ord etter ${nf.format(t.median)} ms (median av ${res.runs}, fra ${nf.format(t.min)} til ${nf.format(t.max)}).`, "ok");
      } else {
        setDiag("diag-llm", res.error, "off");
      }
    } catch (err) {
      setDiag("diag-llm", err.message, "off");
    }
    button.disabled = false;
  });

  $("btn-diag-stt").addEventListener("click", async (ev) => {
    const button = ev.currentTarget;
    button.disabled = true;
    setDiag("diag-stt", "Kobler til …");
    try {
      const res = await api("/api/diag/stt", { method: "POST" });
      if (res.ok) setDiag("diag-stt", `Tilkoblet på ${nf.format(res.connect_ms)} ms.`, "ok");
      else setDiag("diag-stt", res.error, "off");
    } catch (err) {
      setDiag("diag-stt", err.message, "off");
    }
    button.disabled = false;
  });

  $("btn-logout").addEventListener("click", async () => {
    await api("/api/logout", { method: "POST" }).catch(() => {});
    await enterApp().catch(() => show("login"));
  });

  enterApp().catch((err) => {
    show("login");
    toast(err.message, true);
  });
})();

/* Voice Cloner — local UI for Qwen3-TTS long-form voice cloning. */

const $ = (id) => document.getElementById(id);
const api = async (path, opts = {}) => {
  const res = await fetch(path, opts);
  const body = res.headers.get("content-type")?.includes("json") ? await res.json() : null;
  if (!res.ok) throw new Error(body?.detail || `${res.status} ${res.statusText}`);
  return body;
};
const escapeHtml = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

/* Reading passages come from the server (voice_cloner/passages.py) — they are
   built to cover the vowels that differ most between accents, since the clone
   can only reproduce what the reference actually contains. */
let READ_PASSAGES = [];

const state = {
  mode: "clone",
  voices: [],
  activeVoiceId: null,
  expandedVoiceId: null,
  suggestedStyles: [],
  pollHandle: null,
  speakers: [],
};

/* =======================================================================
   Capture widget — record or upload a clip plus its transcript.
   Used by both "new voice" and "add emotion take".
   ===================================================================== */

function createCapture(host) {
  host.innerHTML = "";
  const node = $("capture-template").content.cloneNode(true);
  host.appendChild(node);
  const root = host.querySelector(".capture");

  const ui = {
    root,
    mode: "record",
    blob: null,
    file: null,
    recorder: null,
    timerHandle: null,
    startedAt: 0,
    readPrompt: root.querySelector(".read-prompt"),
    text: root.querySelector(".voice-text"),
    preview: root.querySelector(".record-preview"),
    label: root.querySelector(".record-label"),
    timer: root.querySelector(".timer"),
    btn: root.querySelector(".record-btn"),
  };

  ui.promptIndex = 0;
  ui.pickPrompt = () => {
    if (!READ_PASSAGES.length) return;
    const passage = READ_PASSAGES[ui.promptIndex % READ_PASSAGES.length];
    ui.promptIndex += 1;
    ui.readPrompt.textContent = passage.text;
    ui.text.value = passage.text;
    const covers = root.querySelector(".read-covers");
    if (covers) covers.textContent = `${passage.title} — covers ${passage.covers}`;
  };

  ui.payload = () => {
    if (ui.mode === "long") return { blob: ui.sliceBlob, text: ui.sliceText };
    return { blob: ui.mode === "record" ? ui.blob : ui.file, text: ui.text.value.trim() };
  };

  ui.reset = () => {
    ui.blob = null;
    ui.file = null;
    ui.preview.hidden = true;
    ui.label.textContent = "Start recording";
    ui.timer.textContent = "0.0s";
    root.querySelector(".voice-file").value = "";
    ui.pickPrompt();
  };

  root.querySelectorAll(".tab").forEach((tab) =>
    tab.addEventListener("click", () => {
      root.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
      ui.mode = tab.dataset.cmode;
      for (const name of ["record", "upload", "long"]) {
        root.querySelector(`[data-body="${name}"]`).classList.toggle("hidden", ui.mode !== name);
      }
      // The shared transcript box is only meaningful for record/upload; the
      // long-recording flow derives its transcript from the chosen slice.
      root.querySelector("[data-always]").classList.toggle("hidden", ui.mode === "long");
      if (ui.mode === "record") ui.pickPrompt();
      else if (ui.mode === "upload") ui.text.value = "";
    })
  );

  root.querySelector(".reroll").addEventListener("click", ui.pickPrompt);

  root.querySelector(".voice-file").addEventListener("change", (e) => {
    ui.file = e.target.files[0] || null;
  });

  ui.btn.addEventListener("click", async () => {
    if (ui.recorder && ui.recorder.state === "recording") {
      ui.recorder.stop();
      return;
    }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
    } catch (err) {
      alert(`Microphone blocked: ${err.message}`);
      return;
    }
    const parts = [];
    const recorder = new MediaRecorder(stream);
    ui.recorder = recorder;
    recorder.ondataavailable = (e) => e.data.size && parts.push(e.data);
    recorder.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      ui.blob = new Blob(parts, { type: recorder.mimeType });
      ui.preview.src = URL.createObjectURL(ui.blob);
      ui.preview.hidden = false;
      ui.btn.classList.remove("recording");
      ui.label.textContent = "Re-record";
      clearInterval(ui.timerHandle);
    };
    recorder.start();
    ui.startedAt = Date.now();
    ui.btn.classList.add("recording");
    ui.label.textContent = "Stop";
    ui.timerHandle = setInterval(() => {
      ui.timer.textContent = `${((Date.now() - ui.startedAt) / 1000).toFixed(1)}s`;
    }, 100);
  });

  /* ---------------------------------------------- long-recording flow */
  ui.session = null;
  ui.sliceBlob = null;
  ui.sliceText = "";

  const longFile = root.querySelector(".long-file");
  const longText = root.querySelector(".long-transcript");
  const longMsg = root.querySelector(".long-msg");
  const result = root.querySelector(".slice-result");
  const firstIn = root.querySelector(".slice-first");
  const lastIn = root.querySelector(".slice-last");

  const setLongMsg = (text, kind = "") => {
    longMsg.textContent = text;
    longMsg.className = `msg long-msg ${kind}`;
  };

  async function applySlice(slice) {
    root.querySelector(".slice-transcript").textContent = slice.transcript;
    root.querySelector(".slice-warn").textContent = slice.warning || "";
    root.querySelector(".slice-range").textContent =
      `— ${slice.duration}s, ${slice.start}s to ${slice.end}s`;
    firstIn.value = slice.first_sentence;
    lastIn.value = slice.last_sentence;

    // Hold the actual bytes so the normal Save button can post them unchanged.
    const res = await fetch(slice.audio_url);
    ui.sliceBlob = new File([await res.blob()], "reference.wav", { type: "audio/wav" });
    ui.sliceText = slice.transcript;
    root.querySelector(".slice-audio").src = URL.createObjectURL(ui.sliceBlob);
    result.classList.remove("hidden");
  }

  root.querySelector(".analyze-btn").addEventListener("click", async () => {
    const file = longFile.files[0];
    const transcript = longText.value.trim();
    if (!file) return setLongMsg("Pick your recording first.", "err");
    if (!transcript) return setLongMsg("Paste the transcript too.", "err");

    setLongMsg("Analysing…");
    const form = new FormData();
    form.append("transcript", transcript);
    form.append("audio", file, file.name);
    try {
      const info = await api("/api/reference/analyze", { method: "POST", body: form });
      ui.session = info.id;
      ui.sentenceCount = info.sentences.length;
      firstIn.max = lastIn.max = info.sentences.length;
      root.querySelector(".slice-stats").textContent =
        `${info.total_seconds}s recording · ${info.sentences.length} sentences · ${info.pause_count} pauses found`;
      await applySlice(info.proposal);
      setLongMsg("Play it and read along. Adjust the sentence range if it drifts.", "ok");
    } catch (err) {
      setLongMsg(err.message, "err");
    }
  });

  async function reslice() {
    if (!ui.session) return;
    const first = Math.max(1, Number(firstIn.value) || 1);
    const last = Math.max(first, Number(lastIn.value) || first);
    setLongMsg("Re-cutting…");
    try {
      const slice = await api("/api/reference/slice", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ id: ui.session, first_sentence: first, last_sentence: last }),
      });
      await applySlice(slice);
      setLongMsg("Updated.", "ok");
    } catch (err) {
      setLongMsg(err.message, "err");
    }
  }
  firstIn.addEventListener("change", reslice);
  lastIn.addEventListener("change", reslice);

  ui.pickPrompt();
  return ui;
}

let voiceCapture = null;
let takeCapture = null;

/* =======================================================================
   Status
   ===================================================================== */

async function refreshStatus() {
  try {
    const s = await api("/api/status");
    $("status-text").textContent = s.loaded
      ? `${s.device} · ${s.loaded_kinds.join(", ")}`
      : `${s.model.split("/").pop()} · not loaded`;
    $("status-dot").className = `dot ${s.loaded ? "ready" : ""}`;

    if (!$("render-language").options.length) {
      for (const lang of s.languages) $("render-language").add(new Option(lang, lang));
      $("render-language").value = "English";
    }

    if (s.passages && !READ_PASSAGES.length) {
      READ_PASSAGES = s.passages;
      if (voiceCapture) voiceCapture.pickPrompt();
    }

    if (!state.suggestedStyles.length) {
      state.suggestedStyles = s.suggested_styles;
      $("style-suggestions").innerHTML = s.suggested_styles
        .map((x) => `<option value="${x.name}">${escapeHtml(x.hint)}</option>`)
        .join("");
    }

    if (!$("instruct-presets").children.length) {
      $("instruct-presets").innerHTML = s.instruct_presets
        .map((p) => `<button class="chip" type="button" data-text="${escapeHtml(p.text)}">${escapeHtml(p.name)}</button>`)
        .join("");
      $("instruct-presets").querySelectorAll(".chip").forEach((chip) =>
        chip.addEventListener("click", () => ($("preset-instruct").value = chip.dataset.text))
      );
    }
  } catch {
    $("status-text").textContent = "server unreachable";
    $("status-dot").className = "dot error";
  }
}

/* =======================================================================
   Voices and their emotion takes
   ===================================================================== */

async function refreshVoices() {
  const { voices } = await api("/api/voices");
  state.voices = voices;
  const list = $("voice-list");

  if (!voices.length) {
    list.innerHTML = `<p class="empty">No voices yet — record a reference clip below.</p>`;
    state.activeVoiceId = null;
    renderStyleChips();
    return;
  }
  if (!state.activeVoiceId || !voices.some((v) => v.id === state.activeVoiceId)) {
    state.activeVoiceId = voices[0].id;
  }

  list.innerHTML = "";
  for (const v of voices) {
    const isActive = v.id === state.activeVoiceId;
    const isOpen = v.id === state.expandedVoiceId;
    const el = document.createElement("div");
    el.className = `voice${isActive ? " active" : ""}`;
    el.innerHTML = `
      <div class="voice-row">
        <div class="voice-info">
          <div class="voice-name">${escapeHtml(v.name)}</div>
          <div class="style-pills">
            ${v.styles.map((s) => `<span class="pill${s === "neutral" ? " base" : ""}">${escapeHtml(s)}</span>`).join("")}
          </div>
        </div>
        <button class="icon-btn expand" title="Manage takes">${isOpen ? "▾" : "▸"}</button>
        <button class="icon-btn del" title="Delete voice">✕</button>
      </div>
      <div class="takes ${isOpen ? "" : "hidden"}">
        ${v.takes
          .map(
            (t) => `<div class="take">
              <span class="take-style">${escapeHtml(t.style)}</span>
              <audio src="${t.audio_url}" preload="none" controls></audio>
              <span class="take-dur" title="${escapeHtml(t.pace_note || "")}">${t.duration_seconds}s · ${t.wpm} wpm${t.pace_note ? " ⚠" : ""}</span>
              <button class="icon-btn del-take" data-style="${escapeHtml(t.style)}" title="Delete take">✕</button>
            </div>`
          )
          .join("")}
        <button class="ghost add-take-btn">+ Add emotion take</button>
      </div>`;

    el.querySelector(".voice-row").addEventListener("click", (e) => {
      if (e.target.closest(".expand") || e.target.closest(".del")) return;
      state.activeVoiceId = v.id;
      refreshVoices();
    });
    el.querySelector(".expand").addEventListener("click", (e) => {
      e.stopPropagation();
      state.expandedVoiceId = isOpen ? null : v.id;
      refreshVoices();
    });
    el.querySelector(".del").addEventListener("click", async (e) => {
      e.stopPropagation();
      if (!confirm(`Delete "${v.name}" and all its takes? The recordings are removed too.`)) return;
      await api(`/api/voices/${v.id}`, { method: "DELETE" });
      refreshVoices();
    });
    el.querySelectorAll(".del-take").forEach((btn) =>
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        if (v.takes.length === 1) return alert("A voice needs at least one take. Delete the voice instead.");
        await api(`/api/voices/${v.id}/takes/${btn.dataset.style}`, { method: "DELETE" });
        refreshVoices();
      })
    );
    el.querySelector(".add-take-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      state.activeVoiceId = v.id;
      openTakeForm(v);
    });

    list.appendChild(el);
  }
  renderStyleChips();
}

function activeVoice() {
  return state.voices.find((v) => v.id === state.activeVoiceId) || null;
}

function openTakeForm(voice) {
  $("take-target").textContent = `Add an emotion take to "${voice.name}"`;
  $("take-style").value = "";
  $("style-hint").textContent = "";
  takeCapture = createCapture($("take-capture-host"));
  $("new-take").classList.remove("collapsed");
  $("new-voice").classList.add("collapsed");
  $("take-style").focus();
}

$("take-style").addEventListener("input", (e) => {
  const match = state.suggestedStyles.find((s) => s.name === e.target.value.trim().toLowerCase());
  $("style-hint").textContent = match ? match.hint : "";
});

async function saveVoice() {
  const name = $("voice-name").value.trim();
  const { blob, text } = voiceCapture.payload();
  if (!name) return setMsg("voice-msg", "Give the voice a name.", "err");
  if (!blob) return setMsg("voice-msg", "Record or upload a reference clip first.", "err");
  if (!text) return setMsg("voice-msg", "The transcript is required.", "err");

  const form = new FormData();
  form.append("name", name);
  form.append("ref_text", text);
  form.append("language", $("render-language").value || "English");
  form.append("style", "neutral");
  form.append("audio", blob, blob.name || "reference.webm");

  setMsg("voice-msg", "Saving…");
  $("save-voice").disabled = true;
  try {
    const created = await api("/api/voices", { method: "POST", body: form });
    setMsg("voice-msg", created.pace_note
      ? `Saved "${created.name}" — ${created.pace_note}`
      : `Saved "${created.name}" at ${created.wpm} wpm.`,
      created.pace_note ? "warn" : "ok");
    state.activeVoiceId = created.id;
    $("voice-name").value = "";
    voiceCapture.reset();
    $("new-voice").classList.add("collapsed");
    await refreshVoices();
  } catch (err) {
    setMsg("voice-msg", err.message, "err");
  } finally {
    $("save-voice").disabled = false;
  }
}

async function saveTake() {
  const voice = activeVoice();
  const style = $("take-style").value.trim().toLowerCase().replace(/\s+/g, "-");
  const { blob, text } = takeCapture.payload();
  if (!voice) return setMsg("take-msg", "No voice selected.", "err");
  if (!style) return setMsg("take-msg", "Name the emotion, e.g. excited.", "err");
  if (!blob) return setMsg("take-msg", "Record or upload the clip first.", "err");
  if (!text) return setMsg("take-msg", "The transcript is required.", "err");

  const form = new FormData();
  form.append("ref_text", text);
  form.append("style", style);
  form.append("audio", blob, blob.name || "take.webm");

  setMsg("take-msg", "Saving…");
  $("save-take").disabled = true;
  try {
    const saved = await api(`/api/voices/${voice.id}/takes`, { method: "POST", body: form });
    setMsg("take-msg", saved.pace_note
      ? `Saved "${style}" — ${saved.pace_note}`
      : `Saved "${style}" at ${saved.wpm} wpm.`,
      saved.pace_note ? "warn" : "ok");
    $("new-take").classList.add("collapsed");
    state.expandedVoiceId = voice.id;
    await refreshVoices();
  } catch (err) {
    setMsg("take-msg", err.message, "err");
  } finally {
    $("save-take").disabled = false;
  }
}

function setMsg(id, text, kind = "") {
  const el = $(id);
  el.textContent = text;
  el.className = `msg ${kind}`;
}

/* =======================================================================
   Emotion tag chips — insert [style] at the cursor
   ===================================================================== */

function renderStyleChips() {
  const bar = $("tag-bar");
  const voice = activeVoice();
  const styles = state.mode === "clone" ? voice?.styles || [] : [];

  if (state.mode !== "clone" || styles.length < 2) {
    bar.classList.add("hidden");
    return;
  }
  bar.classList.remove("hidden");
  $("style-chips").innerHTML = styles
    .map((s) => `<button class="chip" type="button" data-style="${escapeHtml(s)}">[${escapeHtml(s)}]</button>`)
    .join("");
  $("style-chips")
    .querySelectorAll(".chip")
    .forEach((chip) => chip.addEventListener("click", () => insertTag(chip.dataset.style)));
}

function insertTag(style) {
  const box = $("script");
  const tag = `[${style}] `;
  const { selectionStart: start, selectionEnd: end, value } = box;
  box.value = value.slice(0, start) + tag + value.slice(end);
  box.focus();
  box.selectionStart = box.selectionEnd = start + tag.length;
  updateCounter();
}

/* =======================================================================
   Script + settings
   ===================================================================== */

function updateCounter() {
  const spoken = $("script").value.replace(/\[\s*[A-Za-z][\w \-]{0,30}?\s*\]/g, " ");
  const words = (spoken.match(/\b[\w']+\b/g) || []).length;
  const secs = (words / 150) * 60;
  $("script-counter").textContent =
    `${words} words · ~${Math.floor(secs / 60)}:${String(Math.round(secs % 60)).padStart(2, "0")}`;
}

function sampling() {
  const seedRaw = $("seed").value.trim();
  const topK = Number($("top-k").value);
  return {
    temperature: Number($("temperature").value),
    top_p: Number($("top-p").value),
    top_k: topK > 0 ? topK : null,
    repetition_penalty: Number($("repetition-penalty").value),
    seed: seedRaw === "" ? null : Number(seedRaw),
  };
}

function renderBody() {
  return {
    voice_id: state.activeVoiceId,
    script: $("script").value,
    language: $("render-language").value,
    max_chars: Number($("max-chars").value),
    sentence_pause: Number($("sentence-pause").value),
    paragraph_pause: Number($("paragraph-pause").value),
    sampling: sampling(),
  };
}

async function showPlan() {
  const plan = await api("/api/plan", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(renderBody()),
  });
  const el = $("plan");
  el.classList.remove("hidden");
  const missing = plan.styles_missing.length
    ? `<div class="plan-warn">No take for: ${plan.styles_missing.map(escapeHtml).join(", ")} — these fall back to your default voice.</div>`
    : "";
  el.innerHTML = `
    <div class="plan-head">${plan.chunk_count} chunk${plan.chunk_count === 1 ? "" : "s"} · est. ${plan.estimated_seconds}s of speech</div>
    ${missing}
    <div class="plan-list">${plan.chunks
      .map(
        (c, i) => `<div class="plan-item">
            <span class="plan-num">${i + 1}</span>
            <span class="plan-text">${
              c.style && c.style !== "neutral" ? `<span class="pill inline">${escapeHtml(c.style)}</span> ` : ""
            }${escapeHtml(c.text)}</span>
            <span class="plan-pause">${c.pause_after ? `+${c.pause_after}s` : "end"}</span>
          </div>`
      )
      .join("")}</div>`;
}

/* =======================================================================
   Rendering
   ===================================================================== */

async function startRender(kind) {
  let endpoint, body;

  if (state.mode === "preset") {
    endpoint = "/api/custom-voice/render";
    body = { ...renderBody(), speaker: $("preset-speaker").value, instruct: $("preset-instruct").value.trim() || null };
  } else {
    if (!state.activeVoiceId) return alert("Select or create a voice first.");
    endpoint = kind === "preview" ? "/api/preview" : "/api/render";
    body = renderBody();
  }
  if (kind !== "preview" && !$("script").value.trim()) return alert("The script is empty.");

  beginProgress();
  try {
    const job = await api(endpoint, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
    });
    pollJob(job.id);
  } catch (err) {
    $("progress-msg").textContent = err.message;
    setBusy(false);
  }
}

async function designVoice() {
  const instruct = $("design-instruct").value.trim();
  const text = $("design-text").value.trim();
  if (!instruct) return setMsg("design-msg", "Describe the voice first.", "err");
  if (!text) return setMsg("design-msg", "Give it a line to speak.", "err");

  setMsg("design-msg", "");
  beginProgress();
  $("design-btn").disabled = true;
  try {
    const job = await api("/api/design", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        text,
        instruct,
        language: $("render-language").value,
        save_as: $("design-save-as").value.trim() || null,
        sampling: sampling(),
      }),
    });
    pollJob(job.id, () => {
      $("design-btn").disabled = false;
      refreshVoices();
    });
  } catch (err) {
    setMsg("design-msg", err.message, "err");
    setBusy(false);
    $("design-btn").disabled = false;
  }
}

function beginProgress() {
  setBusy(true);
  $("result").classList.add("hidden");
  $("warnings").classList.add("hidden");
  $("progress").classList.remove("hidden");
  $("bar-fill").style.width = "2%";
  $("progress-msg").textContent = "Queued…";
}

function pollJob(jobId, onFinish) {
  clearInterval(state.pollHandle);
  state.pollHandle = setInterval(async () => {
    let job;
    try {
      job = await api(`/api/jobs/${jobId}`);
    } catch {
      return;
    }

    $("progress-msg").textContent = `${job.message}${job.elapsed ? ` · ${job.elapsed}s elapsed` : ""}`;
    $("status-dot").className = "dot busy";

    if (job.total) $("bar-fill").style.width = `${Math.max(3, (job.current / job.total) * 100)}%`;
    else if (job.status === "loading") $("bar-fill").style.width = "8%";

    if (job.status !== "done" && job.status !== "error") return;

    clearInterval(state.pollHandle);
    setBusy(false);
    refreshStatus();
    if (onFinish) onFinish();

    if (job.warnings?.length) {
      $("warnings").classList.remove("hidden");
      $("warnings").innerHTML = job.warnings.map((w) => `<p>${escapeHtml(w)}</p>`).join("");
    }

    if (job.status === "error") {
      $("progress-msg").textContent = `Failed — ${job.error}`;
      $("bar-fill").style.width = "0%";
      return;
    }

    $("bar-fill").style.width = "100%";
    $("result").classList.remove("hidden");
    $("result-audio").src = `${job.audio_url}?t=${Date.now()}`;
    $("download-link").href = job.audio_url;
    const styles = [...new Set((job.chunks || []).map((c) => c.style))].filter((s) => s !== "neutral");
    $("result-meta-text").textContent =
      `${job.duration_seconds}s · ${job.total || 1} chunk${job.total === 1 ? "" : "s"}` +
      `${styles.length ? ` · ${styles.join(", ")}` : ""} · rendered in ${job.elapsed}s`;
    refreshOutputs();
  }, 700);
}

function setBusy(busy) {
  for (const id of ["render-btn", "preview-btn", "plan-btn"]) $(id).disabled = busy;
  $("render-btn").textContent = busy ? "Rendering…" : "Render VO";
}

async function refreshOutputs() {
  const { outputs } = await api("/api/outputs");
  const list = $("output-list");
  list.innerHTML = outputs.length
    ? outputs
        .map(
          (o) => `<li><a href="${o.url}" download>${escapeHtml(o.name)}</a>
            <span class="out-meta">${o.size_kb} KB · ${o.modified.replace("T", " ")}</span></li>`
        )
        .join("")
    : `<li class="empty">Nothing rendered yet.</li>`;
}

async function loadSpeakers() {
  const select = $("preset-speaker");
  select.innerHTML = `<option>loading…</option>`;
  try {
    const { speakers } = await api("/api/speakers");
    state.speakers = speakers;
    select.innerHTML = "";
    for (const s of speakers) {
      select.add(new Option(`${s.name} — ${s.language}`, s.name));
    }
    showSpeakerHint();
  } catch {
    select.innerHTML = `<option value="Ryan">Ryan</option>`;
  }
}

function showSpeakerHint() {
  const chosen = state.speakers.find((s) => s.name === $("preset-speaker").value);
  $("speaker-hint").textContent = chosen ? chosen.description : "";
}

/* =======================================================================
   Wiring
   ===================================================================== */

document.querySelectorAll(".mtab").forEach((tab) =>
  tab.addEventListener("click", () => {
    document.querySelectorAll(".mtab").forEach((t) => t.classList.toggle("active", t === tab));
    state.mode = tab.dataset.mode;
    for (const [mode, id] of [["clone", "pane-clone"], ["preset", "pane-preset"], ["design", "pane-design"]]) {
      $(id).classList.toggle("hidden", state.mode !== mode);
    }
    $("panel-script").classList.toggle("hidden", state.mode === "design");
    if (state.mode === "preset" && $("preset-speaker").options.length <= 1) loadSpeakers();
    renderStyleChips();
  })
);

$("toggle-new-voice").addEventListener("click", () => {
  const panel = $("new-voice");
  panel.classList.toggle("collapsed");
  $("new-take").classList.add("collapsed");
  if (!panel.classList.contains("collapsed") && !voiceCapture) {
    voiceCapture = createCapture($("capture-host"));
  }
});
$("save-voice").addEventListener("click", saveVoice);
$("save-take").addEventListener("click", saveTake);
$("cancel-take").addEventListener("click", () => $("new-take").classList.add("collapsed"));
$("design-btn").addEventListener("click", designVoice);
$("preset-speaker").addEventListener("change", showSpeakerHint);

$("script").addEventListener("input", updateCounter);
$("plan-btn").addEventListener("click", () => showPlan().catch((e) => alert(e.message)));
$("preview-btn").addEventListener("click", () => startRender("preview"));
$("render-btn").addEventListener("click", () => startRender("render"));

for (const [slider, label, digits] of [
  ["max-chars", "chunk-size-val", 0],
  ["sentence-pause", "sent-pause-val", 2],
  ["paragraph-pause", "para-pause-val", 2],
  ["temperature", "temp-val", 2],
  ["top-p", "topp-val", 2],
  ["top-k", "topk-val", 0],
  ["repetition-penalty", "rep-val", 2],
]) {
  $(slider).addEventListener("input", (e) => ($(label).textContent = Number(e.target.value).toFixed(digits)));
}

updateCounter();
refreshStatus();
refreshVoices();
refreshOutputs();
setInterval(refreshStatus, 15000);

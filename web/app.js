/* Voice Cloner — local UI for Qwen3-TTS long-form voice cloning. */

const $ = (id) => document.getElementById(id);
const api = async (path, opts = {}) => {
  const res = await fetch(path, opts);
  const body = res.headers.get("content-type")?.includes("json") ? await res.json() : null;
  if (!res.ok) throw new Error(body?.detail || `${res.status} ${res.statusText}`);
  return body;
};

/* Phonetically varied passages — reading one of these gives the cloner a
   reference clip whose transcript we already know exactly, which is what the
   ICL path needs. */
const READ_PROMPTS = [
  "The quick brown fox jumps over the lazy dog while five wizards make toxic brew. She sells seashells by the shore, and the judge was pleased with the vivid explanation.",
  "In nineteen eighty-four, roughly thirty thousand people gathered downtown. Six major changes were announced, though the third one surprised almost everybody there.",
  "Honestly, I think the hardest part is just getting started. Once you're moving, the rhythm takes over, and the whole thing feels a lot less complicated than it looked.",
  "Zebras and giraffes wandered through the churchyard at dusk. The photographer, thrilled by the unusual light, adjusted her lens and waited quietly for the shot.",
];

const state = {
  voices: [],
  activeVoiceId: null,
  recorder: null,
  recordedBlob: null,
  recordTimer: null,
  recordStart: 0,
  uploadFile: null,
  mode: "record",
  pollHandle: null,
};

/* ------------------------------------------------------------------ status */

async function refreshStatus() {
  try {
    const s = await api("/api/status");
    $("status-text").textContent = s.loaded ? s.device : `${s.model.split("/").pop()} · not loaded`;
    $("status-dot").className = `dot ${s.loaded ? "ready" : ""}`;
    for (const sel of ["voice-language", "render-language"]) {
      if ($(sel).options.length) continue;
      for (const lang of s.languages) {
        const opt = new Option(lang, lang);
        $(sel).add(opt);
      }
      $(sel).value = "English";
    }
  } catch (err) {
    $("status-text").textContent = "server unreachable";
    $("status-dot").className = "dot error";
  }
}

/* ------------------------------------------------------------------ voices */

async function refreshVoices() {
  const { voices } = await api("/api/voices");
  state.voices = voices;
  const list = $("voice-list");

  if (!voices.length) {
    list.innerHTML = `<p class="empty">No voices yet — record or upload a reference clip below.</p>`;
    state.activeVoiceId = null;
    return;
  }

  if (!state.activeVoiceId || !voices.some((v) => v.id === state.activeVoiceId)) {
    state.activeVoiceId = voices[0].id;
  }

  list.innerHTML = "";
  for (const v of voices) {
    const el = document.createElement("div");
    el.className = `voice${v.id === state.activeVoiceId ? " active" : ""}`;
    el.innerHTML = `
      <div class="voice-info">
        <div class="voice-name">${escapeHtml(v.name)}</div>
        <div class="voice-meta">${v.duration_seconds}s · ${v.language} · ${escapeHtml(v.ref_text.slice(0, 60))}${v.ref_text.length > 60 ? "…" : ""}</div>
      </div>
      <audio src="${v.audio_url}" preload="none" controls></audio>
      <button class="icon-btn del" title="Delete voice">✕</button>`;

    el.addEventListener("click", (e) => {
      if (e.target.closest("audio") || e.target.closest(".del")) return;
      state.activeVoiceId = v.id;
      refreshVoices();
    });
    el.querySelector(".del").addEventListener("click", async (e) => {
      e.stopPropagation();
      if (!confirm(`Delete voice "${v.name}"? The reference recording is removed too.`)) return;
      await api(`/api/voices/${v.id}`, { method: "DELETE" });
      refreshVoices();
    });
    list.appendChild(el);
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* --------------------------------------------------------------- recording */

function pickReadPrompt() {
  const text = READ_PROMPTS[Math.floor(Math.random() * READ_PROMPTS.length)];
  $("read-prompt").textContent = text;
  $("voice-text").value = text;
}

async function toggleRecording() {
  const btn = $("record-btn");

  if (state.recorder && state.recorder.state === "recording") {
    state.recorder.stop();
    return;
  }

  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (err) {
    setMsg("voice-msg", `Microphone blocked: ${err.message}`, "err");
    return;
  }

  const chunks = [];
  const recorder = new MediaRecorder(stream);
  state.recorder = recorder;
  recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  recorder.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    state.recordedBlob = new Blob(chunks, { type: recorder.mimeType });
    $("record-preview").src = URL.createObjectURL(state.recordedBlob);
    $("record-preview").hidden = false;
    btn.classList.remove("recording");
    $("record-label").textContent = "Re-record";
    clearInterval(state.recordTimer);
  };

  recorder.start();
  state.recordStart = Date.now();
  btn.classList.add("recording");
  $("record-label").textContent = "Stop";
  state.recordTimer = setInterval(() => {
    $("record-timer").textContent = `${((Date.now() - state.recordStart) / 1000).toFixed(1)}s`;
  }, 100);
}

/* ------------------------------------------------------------- save a voice */

async function saveVoice() {
  const name = $("voice-name").value.trim();
  const refText = $("voice-text").value.trim();
  const blob = state.mode === "record" ? state.recordedBlob : state.uploadFile;

  if (!name) return setMsg("voice-msg", "Give the voice a name.", "err");
  if (!blob) return setMsg("voice-msg", "Record or upload a reference clip first.", "err");
  if (!refText) return setMsg("voice-msg", "The transcript is required.", "err");

  const form = new FormData();
  form.append("name", name);
  form.append("ref_text", refText);
  form.append("language", $("voice-language").value);
  form.append("audio", blob, blob.name || "reference.webm");

  setMsg("voice-msg", "Saving…");
  $("save-voice").disabled = true;
  try {
    const created = await api("/api/voices", { method: "POST", body: form });
    setMsg("voice-msg", `Saved "${created.name}" (${created.duration_seconds.toFixed(1)}s).`, "ok");
    state.activeVoiceId = created.id;
    state.recordedBlob = null;
    state.uploadFile = null;
    $("voice-name").value = "";
    $("voice-file").value = "";
    $("record-preview").hidden = true;
    $("record-label").textContent = "Start recording";
    $("record-timer").textContent = "0.0s";
    pickReadPrompt();
    $("new-voice").classList.add("collapsed");
    await refreshVoices();
  } catch (err) {
    setMsg("voice-msg", err.message, "err");
  } finally {
    $("save-voice").disabled = false;
  }
}

function setMsg(id, text, kind = "") {
  const el = $(id);
  el.textContent = text;
  el.className = `msg ${kind}`;
}

/* ------------------------------------------------------------------ script */

function updateCounter() {
  const words = ($("script").value.match(/\b[\w']+\b/g) || []).length;
  const secs = (words / 150) * 60;
  const mins = Math.floor(secs / 60);
  $("script-counter").textContent = `${words} words · ~${mins}:${String(Math.round(secs % 60)).padStart(2, "0")}`;
}

function renderBody() {
  return {
    voice_id: state.activeVoiceId,
    script: $("script").value,
    language: $("render-language").value,
    max_chars: Number($("max-chars").value),
    sentence_pause: Number($("sentence-pause").value),
    paragraph_pause: Number($("paragraph-pause").value),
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
  el.innerHTML = `
    <div class="plan-head">${plan.chunk_count} chunk${plan.chunk_count === 1 ? "" : "s"} · est. ${plan.estimated_seconds}s of speech</div>
    <div class="plan-list">${plan.chunks
      .map(
        (c, i) => `<div class="plan-item">
            <span class="plan-num">${i + 1}</span>
            <span>${escapeHtml(c.text)}</span>
            <span class="plan-pause">${c.pause_after ? `+${c.pause_after}s` : "end"}</span>
          </div>`
      )
      .join("")}</div>`;
}

/* ------------------------------------------------------------------ render */

async function startRender(endpoint) {
  if (!state.activeVoiceId) return alert("Select or create a voice first.");
  if (!$("script").value.trim() && endpoint === "/api/render") return alert("The script is empty.");

  setBusy(true);
  $("result").classList.add("hidden");
  $("progress").classList.remove("hidden");
  $("bar-fill").style.width = "2%";
  $("progress-msg").textContent = "Queued…";

  try {
    const job = await api(endpoint, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(renderBody()),
    });
    pollJob(job.id);
  } catch (err) {
    $("progress-msg").textContent = err.message;
    setBusy(false);
  }
}

function pollJob(jobId) {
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

    if (job.total) {
      $("bar-fill").style.width = `${Math.max(3, (job.current / job.total) * 100)}%`;
    } else if (job.status === "loading") {
      $("bar-fill").style.width = "8%";
    }

    if (job.status === "done" || job.status === "error") {
      clearInterval(state.pollHandle);
      setBusy(false);
      refreshStatus();

      if (job.status === "error") {
        $("progress-msg").textContent = `Failed — ${job.error}`;
        $("bar-fill").style.width = "0%";
        return;
      }

      $("bar-fill").style.width = "100%";
      $("result").classList.remove("hidden");
      $("result-audio").src = `${job.audio_url}?t=${Date.now()}`;
      $("download-link").href = job.audio_url;
      $("result-meta-text").textContent =
        `${job.duration_seconds}s of audio · ${job.total || 1} chunk${job.total === 1 ? "" : "s"} · rendered in ${job.elapsed}s`;
      refreshOutputs();
    }
  }, 700);
}

function setBusy(busy) {
  for (const id of ["render-btn", "preview-btn", "plan-btn"]) $(id).disabled = busy;
  $("render-btn").textContent = busy ? "Rendering…" : "Render VO";
}

async function refreshOutputs() {
  const { outputs } = await api("/api/outputs");
  const list = $("output-list");
  if (!outputs.length) {
    list.innerHTML = `<li class="empty">Nothing rendered yet.</li>`;
    return;
  }
  list.innerHTML = outputs
    .map(
      (o) => `<li>
        <a href="${o.url}" download>${escapeHtml(o.name)}</a>
        <span class="out-meta">${o.size_kb} KB · ${o.modified.replace("T", " ")}</span>
      </li>`
    )
    .join("");
}

/* ------------------------------------------------------------------- wiring */

$("toggle-new-voice").addEventListener("click", () => $("new-voice").classList.toggle("collapsed"));
$("record-btn").addEventListener("click", toggleRecording);
$("reroll-prompt").addEventListener("click", pickReadPrompt);
$("save-voice").addEventListener("click", saveVoice);
$("voice-file").addEventListener("change", (e) => {
  state.uploadFile = e.target.files[0] || null;
  if (state.uploadFile && !$("voice-name").value) {
    $("voice-name").value = state.uploadFile.name.replace(/\.[^.]+$/, "");
  }
});

document.querySelectorAll(".tab").forEach((tab) =>
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
    state.mode = tab.dataset.mode;
    $("mode-record").classList.toggle("hidden", state.mode !== "record");
    $("mode-upload").classList.toggle("hidden", state.mode !== "upload");
    if (state.mode === "upload") $("voice-text").value = "";
    else pickReadPrompt();
  })
);

$("script").addEventListener("input", updateCounter);
$("plan-btn").addEventListener("click", () => showPlan().catch((e) => alert(e.message)));
$("preview-btn").addEventListener("click", () => startRender("/api/preview"));
$("render-btn").addEventListener("click", () => startRender("/api/render"));

for (const [slider, label, digits] of [
  ["max-chars", "chunk-size-val", 0],
  ["sentence-pause", "sent-pause-val", 2],
  ["paragraph-pause", "para-pause-val", 2],
]) {
  $(slider).addEventListener("input", (e) => ($(label).textContent = Number(e.target.value).toFixed(digits)));
}

pickReadPrompt();
updateCounter();
refreshStatus();
refreshVoices();
refreshOutputs();
setInterval(refreshStatus, 15000);

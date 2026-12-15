const $ = (id) => document.getElementById(id);
const COLORS = ["#6c8cff", "#ff8a5c", "#4fd1a5", "#f5c542", "#d36cff", "#5cc8ff", "#ff6b9a", "#9be15d"];

let selectedFile = null;
let current = null;        // { job, result }
let speakerNames = {};     // original label -> display name
let pollTimer = null;

// ---------- helpers ----------
const fmt = (t, sep = ".") => {
  const ms = Math.round((t % 1) * 1000);
  t = Math.floor(t);
  const h = String(Math.floor(t / 3600)).padStart(2, "0");
  const m = String(Math.floor((t % 3600) / 60)).padStart(2, "0");
  const s = String(t % 60).padStart(2, "0");
  return `${h}:${m}:${s}${sep}${String(ms).padStart(3, "0")}`;
};
const short = (t) => fmt(t).slice(0, 8);
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const colorOf = (spk) => COLORS[(current.result.speakers.indexOf(spk)) % COLORS.length];
const nameOf = (spk) => speakerNames[spk] || spk;

// ---------- upload ----------
const dz = $("dropzone");
["dragenter", "dragover"].forEach((e) => dz.addEventListener(e, (ev) => { ev.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((e) => dz.addEventListener(e, (ev) => { ev.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (ev) => ev.dataTransfer.files[0] && pickFile(ev.dataTransfer.files[0]));
$("file").addEventListener("change", (ev) => ev.target.files[0] && pickFile(ev.target.files[0]));

function pickFile(f) {
  selectedFile = f;
  $("dz-text").textContent = `${f.name} (${(f.size / 1048576).toFixed(1)} MB)`;
  $("start").disabled = false;
}

$("start").addEventListener("click", () => {
  if (!selectedFile) return;
  const fd = new FormData();
  fd.append("file", selectedFile);
  fd.append("model", $("model").value);
  fd.append("language", $("language").value);
  fd.append("script", $("script").value);
  fd.append("num_speakers", $("speakers").value);

  $("start").disabled = true;
  showProgress(0, "Uploading…");
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/jobs");
  xhr.upload.onprogress = (e) => e.lengthComputable && showProgress(0, `Uploading… ${Math.round((e.loaded / e.total) * 100)}%`);
  xhr.onload = () => {
    if (xhr.status !== 200) { showProgress(0, "Upload failed: " + xhr.responseText, true); $("start").disabled = false; return; }
    const { id } = JSON.parse(xhr.responseText);
    loadHistory();
    poll(id);
  };
  xhr.onerror = () => { showProgress(0, "Upload failed", true); $("start").disabled = false; };
  xhr.send(fd);
});

function showProgress(p, msg, isError = false) {
  $("progress").hidden = false;
  $("bar-fill").style.width = `${Math.round(p * 100)}%`;
  $("status-text").textContent = msg;
  $("status-text").classList.toggle("error", isError);
}

function poll(id) {
  clearTimeout(pollTimer);
  fetch(`/api/jobs/${id}`).then((r) => r.json()).then((job) => {
    if (job.status === "done") {
      showProgress(1, "Done ✓");
      $("start").disabled = !selectedFile;
      loadHistory();
      showResult(job);
    } else if (job.status === "error") {
      showProgress(job.progress || 0, "Error: " + job.message, true);
      $("start").disabled = !selectedFile;
      loadHistory();
    } else {
      showProgress(job.progress || 0, job.message || job.status);
      pollTimer = setTimeout(() => poll(id), 1500);
    }
  }).catch(() => (pollTimer = setTimeout(() => poll(id), 3000)));
}

// ---------- results ----------
function showResult(job) {
  current = { job, result: job.result };
  speakerNames = JSON.parse(localStorage.getItem(`names-${job.id}`) || "{}");
  $("result-card").hidden = false;
  const r = job.result;
  $("result-title").textContent =
    `${job.filename} · ${r.speakers.length} speaker(s) · lang: ${r.language} · ${short(r.duration)}`;

  const isVideo = (job.content_type || "").startsWith("video");
  $("player").innerHTML = `<${isVideo ? "video" : "audio"} id="media" controls src="/api/jobs/${job.id}/media"></${isVideo ? "video" : "audio"}>`;
  $("media").addEventListener("timeupdate", highlight);

  renderLegend();
  renderTimeline();
  $("result-card").scrollIntoView({ behavior: "smooth" });
}

function renderLegend() {
  $("speakers-legend").innerHTML = current.result.speakers.map((s) => `
    <div class="legend-item">
      <span class="dot" style="background:${colorOf(s)}"></span>
      <input data-spk="${esc(s)}" value="${esc(nameOf(s))}" title="Click to rename" />
    </div>`).join("");
  $("speakers-legend").querySelectorAll("input").forEach((inp) =>
    inp.addEventListener("input", () => {
      speakerNames[inp.dataset.spk] = inp.value || inp.dataset.spk;
      localStorage.setItem(`names-${current.job.id}`, JSON.stringify(speakerNames));
      renderTimeline();
    }));
}

function renderTimeline() {
  const segs = current.result.segments;
  if (!segs.length) { $("timeline").innerHTML = `<p class="empty">No speech detected.</p>`; return; }
  $("timeline").innerHTML = segs.map((s, i) => `
    <div class="row" data-i="${i}" style="border-left-color:${colorOf(s.speaker)}">
      <div class="ts">${short(s.start)} → ${short(s.end)}</div>
      <div class="spk" style="color:${colorOf(s.speaker)}">${esc(nameOf(s.speaker))}</div>
      <div class="txt">${esc(s.text)}</div>
    </div>`).join("");
  $("timeline").querySelectorAll(".row").forEach((row) =>
    row.addEventListener("click", () => {
      const m = $("media");
      m.currentTime = segs[row.dataset.i].start;
      m.play();
    }));
}

let lastActive = -1;
function highlight() {
  const t = $("media").currentTime;
  const i = current.result.segments.findIndex((s) => t >= s.start && t <= s.end + 0.3);
  if (i === lastActive) return;
  $("timeline").querySelector(".row.active")?.classList.remove("active");
  if (i >= 0) {
    const row = $("timeline").querySelector(`.row[data-i="${i}"]`);
    row.classList.add("active");
    row.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
  lastActive = i;
}

// ---------- exports ----------
document.querySelectorAll(".exports button").forEach((b) => b.addEventListener("click", () => exportAs(b.dataset.fmt)));

function exportAs(kind) {
  const segs = current.result.segments.map((s) => ({ ...s, speaker: nameOf(s.speaker) }));
  let content, mime;
  if (kind === "txt") {
    content = segs.map((s) => `[${short(s.start)} - ${short(s.end)}] ${s.speaker}: ${s.text}`).join("\n");
    mime = "text/plain";
  } else if (kind === "srt") {
    content = segs.map((s, i) => `${i + 1}\n${fmt(s.start, ",")} --> ${fmt(s.end, ",")}\n${s.speaker}: ${s.text}\n`).join("\n");
    mime = "application/x-subrip";
  } else {
    content = JSON.stringify({ ...current.result, segments: segs, speakers: current.result.speakers.map(nameOf) }, null, 2);
    mime = "application/json";
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([content], { type: mime }));
  a.download = `${current.job.filename.replace(/\.[^.]+$/, "")}.${kind}`;
  a.click();
  URL.revokeObjectURL(a.href);
}

// ---------- history ----------
function loadHistory() {
  fetch("/api/jobs").then((r) => r.json()).then((list) => {
    $("history").innerHTML = list.length ? list.map((j) => `
      <li>
        <a data-id="${j.id}">${esc(j.filename || j.id)}</a>
        <span class="meta">${j.model} · ${j.status} · ${new Date(j.created * 1000).toLocaleString()}
          ${j.status === "done" || j.status === "error" ? `<button class="del" data-id="${j.id}">✕</button>` : ""}
        </span>
      </li>`).join("") : `<li class="empty">No jobs yet.</li>`;
    $("history").querySelectorAll("a").forEach((a) => a.addEventListener("click", () => poll(a.dataset.id)));
    $("history").querySelectorAll(".del").forEach((b) => b.addEventListener("click", () =>
      fetch(`/api/jobs/${b.dataset.id}`, { method: "DELETE" }).then(() => {
        if (current && current.job.id === b.dataset.id) $("result-card").hidden = true;
        loadHistory();
      })));
  });
}

fetch("/api/config").then((r) => r.json()).then((cfg) => {
  const labels = cfg.model_labels || {};
  $("model").innerHTML = cfg.models
    .map((m) => `<option value="${esc(m)}" ${m === cfg.default_model ? "selected" : ""}>${esc(labels[m] || m)}</option>`)
    .join("");
});
loadHistory();

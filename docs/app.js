/* LoRA Factory Studio — Static GitHub Pages client (zero CDN dependencies) */
"use strict";

// Updated automatically after Cloud Run deployment (can also be edited in the UI)
const DEFAULT_API_URL = "https://lora-factory-api-zdlxre7soq-ez.a.run.app";

const STORAGE_KEYS = {
  apiUrl: "lf_studio_api_url",
  token: "lf_studio_access_token",
};

const STATE_META = {
  QUEUED: { label: "En file d'attente", cls: "badge-info", pct: 22 },
  SCHEDULED: { label: "Démarrage VM GPU L4 Spot...", cls: "badge-warn", pct: 42 },
  RUNNING: { label: "Stylisation GPU en cours...", cls: "badge-info", pct: 70 },
  SUCCEEDED: { label: "Terminé", cls: "badge-ok", pct: 100 },
  FAILED: { label: "Échec", cls: "badge-err", pct: 100 },
  DELETION_IN_PROGRESS: { label: "Nettoyage...", cls: "badge-muted", pct: 95 },
};

const state = {
  apiUrl: "",
  token: "",
  filters: [],
  maxImages: 12,
  maxUploadMb: 15,
  selectedFilterName: "",
  selectedMode: "controlnet_canny",
  files: [], // [{ id, file, url, width, height }]
  activeJob: null, // { specName, jobId, data }
  pollTimer: null,
  isLaunching: false,
};

const $ = (id) => document.getElementById(id);

/* -------------------------------------------------------------------------
 * Pure-JS CRC32 + STORE ZIP builder (PNGs are already compressed -> instant)
 * ------------------------------------------------------------------------- */
const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(bytes) {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    crc = CRC32_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function buildStoreZip(entries) {
  const encoder = new TextEncoder();
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = encoder.encode(entry.name);
    const data = entry.bytes;
    const sum = crc32(data);

    const local = new ArrayBuffer(30 + nameBytes.length);
    const lv = new DataView(local);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0x0800, true); // UTF-8 filename flag
    lv.setUint16(8, 0, true); // method 0 = STORE
    lv.setUint16(10, 0, true);
    lv.setUint16(12, 0, true);
    lv.setUint32(14, sum, true);
    lv.setUint32(18, data.length, true);
    lv.setUint32(22, data.length, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    new Uint8Array(local, 30).set(nameBytes);
    localParts.push(new Uint8Array(local), data);

    const central = new ArrayBuffer(46 + nameBytes.length);
    const cv = new DataView(central);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0, true);
    cv.setUint32(16, sum, true);
    cv.setUint32(20, data.length, true);
    cv.setUint32(24, data.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    new Uint8Array(central, 46).set(nameBytes);
    centralParts.push(new Uint8Array(central));

    offset += 30 + nameBytes.length + data.length;
  }

  let centralSize = 0;
  for (const part of centralParts) centralSize += part.length;

  const eocd = new ArrayBuffer(22);
  const ev = new DataView(eocd);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  return new Blob([...localParts, ...centralParts, new Uint8Array(eocd)], {
    type: "application/zip",
  });
}

/* -------------------------------------------------------------------------
 * UI Utilities
 * ------------------------------------------------------------------------- */
function showAlert(message, kind = "err") {
  const el = $("global-alert");
  el.textContent = message;
  el.className = `alert alert-${kind}`;
}

function clearAlert() {
  const el = $("global-alert");
  el.className = "alert hidden";
  el.textContent = "";
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} o`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} Ko`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} Mo`;
}

function formatIsoDate(iso) {
  if (!iso) return "";
  try {
    return new Date(iso).toLocaleString("fr-FR", {
      day: "2-digit",
      month: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

function stateMeta(st) {
  return STATE_META[st] || { label: st || "Inconnu", cls: "badge-muted", pct: 15 };
}

async function apiFetch(path, options = {}) {
  const base = state.apiUrl.replace(/\/+$/, "");
  const headers = new Headers(options.headers || {});
  if (state.token) {
    headers.set("Authorization", `Bearer ${state.token}`);
  }
  const resp = await fetch(`${base}${path}`, { ...options, headers });
  let data = null;
  const ctype = resp.headers.get("content-type") || "";
  if (ctype.includes("application/json")) {
    data = await resp.json();
  }
  if (!resp.ok) {
    const msg = (data && data.error) || `Erreur HTTP ${resp.status}`;
    throw new Error(msg);
  }
  return data;
}

/* -------------------------------------------------------------------------
 * Connection & Filter Discovery
 * ------------------------------------------------------------------------- */
function setConnectedUi(connected) {
  const badge = $("conn-badge");
  if (connected) {
    badge.textContent = "Connecté";
    badge.className = "badge badge-ok";
    $("conn-panel").classList.add("hidden");
    $("disconnect-btn").classList.remove("hidden");
    $("studio-main").classList.remove("hidden");
  } else {
    badge.textContent = "Non connecté";
    badge.className = "badge badge-muted";
    $("conn-panel").classList.remove("hidden");
    $("disconnect-btn").classList.add("hidden");
    $("studio-main").classList.add("hidden");
  }
}

async function connectAndLoad(apiUrl, token) {
  clearAlert();
  state.apiUrl = apiUrl.trim().replace(/\/+$/, "");
  state.token = token.trim();
  const btn = $("connect-btn");
  btn.disabled = true;
  btn.textContent = "Connexion...";

  try {
    const data = await apiFetch("/api/filters");
    localStorage.setItem(STORAGE_KEYS.apiUrl, state.apiUrl);
    localStorage.setItem(STORAGE_KEYS.token, state.token);

    state.filters = data.filters || [];
    state.maxImages = data.max_images_per_job || 12;
    state.maxUploadMb = data.max_upload_mb || 15;

    if (!state.filters.length) {
      showAlert("Aucun filtre LoRA entraîné (.safetensors) trouvé sur GCS.", "warn");
    }

    setConnectedUi(true);
    renderFilters();
    if (state.filters.length) {
      selectFilter(state.filters[0].name);
    }
    updateFileUi();
    await loadHistory();
  } catch (err) {
    setConnectedUi(false);
    showAlert(`Impossible de joindre l'API : ${err.message}`, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "Se connecter & charger les filtres";
  }
}

function getSelectedFilter() {
  return state.filters.find((f) => f.name === state.selectedFilterName) || null;
}

function renderFilters() {
  const container = $("filter-cards");
  container.innerHTML = "";
  for (const f of state.filters) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "filter-card";
    btn.dataset.filter = f.name;

    const top = document.createElement("div");
    top.className = "filter-card-top";
    const lvl = document.createElement("span");
    lvl.className = "filter-level";
    lvl.textContent = f.level_label || "Filtre";
    const trig = document.createElement("code");
    trig.textContent = f.trigger_word;
    top.append(lvl, trig);

    const title = document.createElement("div");
    title.className = "filter-title";
    title.textContent = f.title || f.name;

    const sub = document.createElement("div");
    sub.className = "filter-sub";
    sub.textContent = f.subtitle || f.description || "";

    btn.append(top, title, sub);
    btn.addEventListener("click", () => selectFilter(f.name));
    container.appendChild(btn);
  }
}

function selectFilter(filterName) {
  state.selectedFilterName = filterName;
  for (const card of $("filter-cards").querySelectorAll(".filter-card")) {
    card.classList.toggle("active", card.dataset.filter === filterName);
  }
  const f = getSelectedFilter();
  if (!f) return;

  // Populate checkpoints dropdown
  const select = $("checkpoint-select");
  select.innerHTML = "";
  for (const cp of f.checkpoints || []) {
    const opt = document.createElement("option");
    opt.value = cp.gcs_uri;
    opt.textContent = cp.label;
    select.appendChild(opt);
  }
  if (f.default_negative_prompt) {
    $("neg-prompt-input").value = f.default_negative_prompt;
  }
  applyModeDefaults();
  updateLaunchSummary();
}

function selectMode(mode) {
  state.selectedMode = mode;
  for (const btn of document.querySelectorAll(".mode-btn")) {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  }
  const isControlNet = mode === "controlnet_canny";
  for (const el of document.querySelectorAll(".controlnet-only")) {
    el.classList.toggle("hidden", !isControlNet);
  }
  $("strengths-label").textContent = isControlNet
    ? "Niveaux de fidélité aux contours ControlNet (1 à 4 valeurs)"
    : "Niveaux d'intensité Img2Img (1 à 4 valeurs)";
  $("strengths-help").textContent = isControlNet
    ? "ControlNet : 0.30 = très libre et pictural, 0.60 = contours très fidèles à la photo."
    : "Img2Img : 0.45 = proche de l'original, 0.75 = transformation plus forte.";

  applyModeDefaults();
  updateLaunchSummary();
}

function applyModeDefaults() {
  const f = getSelectedFilter();
  if (!f || !f.defaults) return;
  const defs = f.defaults[state.selectedMode];
  if (!defs) return;

  $("lora-scale-input").value = String(defs.lora_scale);
  $("lora-scale-val").textContent = Number(defs.lora_scale).toFixed(2);
  $("strengths-input").value = (defs.strengths || []).map((v) => Number(v).toFixed(2)).join(", ");
  $("guidance-input").value = String(defs.guidance_scale ?? 7.0);
  $("steps-input").value = String(defs.num_inference_steps ?? 30);
  if (defs.control_guidance_end !== undefined) {
    $("cn-end-input").value = String(defs.control_guidance_end);
  }
  if (defs.canny_low_threshold !== undefined) {
    $("canny-low-input").value = String(defs.canny_low_threshold);
  }
  if (defs.canny_high_threshold !== undefined) {
    $("canny-high-input").value = String(defs.canny_high_threshold);
  }
}

function parseStrengthsField() {
  const raw = $("strengths-input").value;
  const parts = raw
    .split(/[,;\s]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  const vals = parts.map((p) => Number(p.replace(",", ".")));
  if (!vals.length || vals.length > 4) {
    throw new Error("Indique entre 1 et 4 valeurs numériques (ex: 0.35, 0.45, 0.60).");
  }
  for (const v of vals) {
    if (!Number.isFinite(v) || v < 0.05 || v > 0.98) {
      throw new Error(`Valeur d'intensité invalide (${v}) : doit être comprise entre 0.05 et 0.98.`);
    }
  }
  return vals.map((v) => Math.round(v * 1000) / 1000);
}

/* -------------------------------------------------------------------------
 * File Selection & Local Thumbnails
 * ------------------------------------------------------------------------- */
function addFiles(fileList) {
  clearAlert();
  const maxBytes = state.maxUploadMb * 1024 * 1024;
  for (const file of Array.from(fileList)) {
    if (state.files.length >= state.maxImages) {
      showAlert(`Maximum ${state.maxImages} images par lot atteint.`, "warn");
      break;
    }
    if (!file.type.startsWith("image/")) {
      showAlert(`Fichier ignoré (pas une image) : ${file.name}`, "warn");
      continue;
    }
    if (file.size > maxBytes) {
      showAlert(`Image trop lourde (>${state.maxUploadMb} Mo) : ${file.name}`, "warn");
      continue;
    }
    const url = URL.createObjectURL(file);
    const entry = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      file,
      url,
      width: 0,
      height: 0,
    };
    const img = new Image();
    img.onload = () => {
      entry.width = img.naturalWidth;
      entry.height = img.naturalHeight;
      updateFileUi();
    };
    img.src = url;
    state.files.push(entry);
  }
  updateFileUi();
}

function removeFile(id) {
  const idx = state.files.findIndex((f) => f.id === id);
  if (idx >= 0) {
    URL.revokeObjectURL(state.files[idx].url);
    state.files.splice(idx, 1);
  }
  updateFileUi();
}

function clearAllFiles() {
  for (const entry of state.files) URL.revokeObjectURL(entry.url);
  state.files = [];
  updateFileUi();
}

function updateFileUi() {
  $("file-counter").textContent = `${state.files.length} / ${state.maxImages} image(s)`;
  $("clear-files-btn").classList.toggle("hidden", state.files.length === 0);

  const grid = $("preview-grid");
  grid.classList.toggle("hidden", state.files.length === 0);
  grid.innerHTML = "";
  for (const entry of state.files) {
    const card = document.createElement("div");
    card.className = "preview-card";

    const img = document.createElement("img");
    img.src = entry.url;
    img.alt = entry.file.name;

    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "preview-remove";
    rm.textContent = "×";
    rm.title = "Retirer";
    rm.addEventListener("click", () => removeFile(entry.id));

    const meta = document.createElement("div");
    meta.className = "preview-meta";
    const name = document.createElement("div");
    name.className = "preview-name";
    name.textContent = entry.file.name;
    name.title = entry.file.name;
    const dims = document.createElement("div");
    dims.className = "hint";
    dims.textContent =
      entry.width > 0
        ? `${entry.width}×${entry.height} • ${formatBytes(entry.file.size)}`
        : formatBytes(entry.file.size);
    meta.append(name, dims);

    card.append(img, rm, meta);
    grid.appendChild(card);
  }
  updateLaunchSummary();
}

function updateLaunchSummary() {
  const f = getSelectedFilter();
  const btn = $("run-btn");
  const summary = $("launch-summary");
  if (!f || state.files.length === 0 || state.isLaunching) {
    btn.disabled = true;
    if (!f) {
      summary.textContent = "Aucun filtre disponible.";
    } else if (state.files.length === 0) {
      summary.textContent = "Ajoute au moins une image à l'étape 1 pour démarrer.";
    }
    return;
  }

  let countLevels = 0;
  try {
    countLevels = parseStrengthsField().length;
  } catch {
    countLevels = 0;
  }
  const totalOut = state.files.length * Math.max(1, countLevels);
  const modeTxt = state.selectedMode === "controlnet_canny" ? "ControlNet Canny" : "Img2Img";
  summary.textContent = `${state.files.length} image(s) × ${countLevels || "?"} niveau(x) = ${totalOut} rendu(s) avec ${f.level_label} (${f.title}) en ${modeTxt}.`;
  btn.disabled = false;
}

/* -------------------------------------------------------------------------
 * Launch Job (Upload -> Auto-Prompt -> Cloud Batch L4 Spot -> Poll)
 * ------------------------------------------------------------------------- */
function setProgress(visible, label = "", pct = 0, detail = "") {
  const box = $("progress-box");
  box.classList.toggle("hidden", !visible);
  if (!visible) return;
  $("progress-label").textContent = label;
  $("progress-pct").textContent = pct ? `${Math.round(pct)}%` : "";
  $("progress-fill").style.width = `${Math.max(4, Math.min(100, pct))}%`;
  $("progress-detail").textContent = detail;
}

async function launchJob() {
  clearAlert();
  const f = getSelectedFilter();
  if (!f || !state.files.length) return;

  let strengths;
  try {
    strengths = parseStrengthsField();
  } catch (err) {
    showAlert(err.message, "err");
    return;
  }

  state.isLaunching = true;
  updateLaunchSummary();
  stopPolling();

  try {
    setProgress(true, "Création de la session de traitement...", 6, "");
    const created = await apiFetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filter: f.name }),
    });
    const jobId = created.job_id;
    const specName = created.spec_name;

    // Upload each image individually to GCS via Cloud Run
    for (let i = 0; i < state.files.length; i++) {
      const entry = state.files[i];
      const pct = 8 + ((i + 1) / state.files.length) * 14;
      setProgress(
        true,
        `Envoi des images vers GCS (${i + 1}/${state.files.length})...`,
        pct,
        entry.file.name,
      );
      const q = encodeURIComponent(entry.file.name);
      await apiFetch(`/api/jobs/${encodeURIComponent(specName)}/${encodeURIComponent(jobId)}/inputs?filename=${q}`, {
        method: "POST",
        headers: { "Content-Type": entry.file.type || "application/octet-stream" },
        body: entry.file,
      });
    }

    const payload = {
      mode: state.selectedMode,
      strengths,
      lora_scale: Number($("lora-scale-input").value),
      num_inference_steps: Number($("steps-input").value),
      guidance_scale: Number($("guidance-input").value),
      control_guidance_end: Number($("cn-end-input").value),
      canny_low_threshold: Number($("canny-low-input").value),
      canny_high_threshold: Number($("canny-high-input").value),
      auto_prompt: $("auto-prompt-input").checked,
      prompt_override: $("prompt-override-input").value.trim(),
      negative_prompt: $("neg-prompt-input").value.trim(),
      seed: Number($("seed-input").value),
      lora_gcs_uri: $("checkpoint-select").value,
    };

    setProgress(
      true,
      payload.auto_prompt && !payload.prompt_override
        ? "Analyse Gemini Vision & soumission du job GPU L4 Spot..."
        : "Soumission du job GPU Cloud Batch L4 Spot...",
      24,
      `Job ${jobId}`,
    );

    const submitted = await apiFetch(
      `/api/jobs/${encodeURIComponent(specName)}/${encodeURIComponent(jobId)}/submit`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    );

    if (submitted.prompt_warnings && submitted.prompt_warnings.length) {
      showAlert(`Avertissement auto-prompt : ${submitted.prompt_warnings.join(" | ")}`, "warn");
    }

    await openJob(specName, jobId, true);
    await loadHistory();
  } catch (err) {
    showAlert(`Échec du lancement : ${err.message}`, "err");
    setProgress(false);
  } finally {
    state.isLaunching = false;
    updateLaunchSummary();
  }
}

/* -------------------------------------------------------------------------
 * Job Polling, Results Rendering & History
 * ------------------------------------------------------------------------- */
function stopPolling() {
  if (state.pollTimer !== null) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

async function openJob(specName, jobId, autoPoll = true) {
  stopPolling();
  state.activeJob = { specName, jobId, data: null };
  await fetchAndRenderActiveJob();

  if (
    autoPoll &&
    state.activeJob &&
    state.activeJob.data &&
    !["SUCCEEDED", "FAILED"].includes(state.activeJob.data.state)
  ) {
    state.pollTimer = setInterval(async () => {
      await fetchAndRenderActiveJob();
      const st = state.activeJob && state.activeJob.data ? state.activeJob.data.state : "";
      if (["SUCCEEDED", "FAILED"].includes(st)) {
        stopPolling();
        await loadHistory();
      }
    }, 8000);
  }
}

async function fetchAndRenderActiveJob() {
  if (!state.activeJob) return;
  const { specName, jobId } = state.activeJob;
  try {
    const data = await apiFetch(
      `/api/jobs/${encodeURIComponent(specName)}/${encodeURIComponent(jobId)}`,
    );
    state.activeJob.data = data;
    renderJobResults(data);
  } catch (err) {
    showAlert(`Erreur suivi du job ${jobId} : ${err.message}`, "err");
  }
}

function renderJobResults(data) {
  const section = $("results-section");
  section.classList.remove("hidden");

  const meta = stateMeta(data.state);
  $("results-title").textContent = `3. Résultats — ${data.filter_title || data.spec_name}`;

  const cfg = data.config || {};
  const parts = [
    `Job ${data.job_id}`,
    `Statut : ${meta.label}`,
    cfg.mode ? `Mode : ${cfg.mode}` : "",
    cfg.lora_scale ? `LoRA : ${cfg.lora_scale}` : "",
    cfg.strengths && cfg.strengths.length ? `Niveaux : ${cfg.strengths.join(", ")}` : "",
    `${data.completed_count || 0}/${cfg.expected_count || data.completed_count || "?"} image(s)`,
  ].filter(Boolean);
  $("results-meta").textContent = parts.join(" • ");

  // Progress bar synced with Cloud Batch status
  if (["QUEUED", "SCHEDULED", "RUNNING"].includes(data.state)) {
    let pct = meta.pct;
    if (data.state === "RUNNING" && cfg.expected_count > 0 && data.completed_count > 0) {
      pct = 65 + (data.completed_count / cfg.expected_count) * 32;
    }
    const lastEv = (data.events || []).slice(-1)[0];
    setProgress(
      true,
      `${meta.label} (${data.job_id})`,
      pct,
      lastEv ? lastEv.description : "Actualisation automatique toutes les 8 secondes...",
    );
  } else if (data.state === "SUCCEEDED") {
    setProgress(false);
  } else if (data.state === "FAILED") {
    const lastEv = (data.events || []).slice(-1)[0];
    setProgress(
      true,
      `Le job GPU a échoué (${data.job_id})`,
      100,
      lastEv ? lastEv.description : "Vérifie Cloud Logging sur amazonia-sim.",
    );
  }

  // Status events strip
  const evBox = $("results-events");
  evBox.innerHTML = "";
  const stateBadge = document.createElement("span");
  stateBadge.className = `badge ${meta.cls}`;
  stateBadge.textContent = meta.label;
  evBox.appendChild(stateBadge);
  if (data.create_time) {
    const t = document.createElement("span");
    t.className = "badge badge-muted";
    t.textContent = `Créé : ${formatIsoDate(data.create_time)}`;
    evBox.appendChild(t);
  }
  evBox.classList.remove("hidden");

  // Gallery link & Download All button
  const galleryLink = $("open-gallery-link");
  if (data.gallery_url) {
    galleryLink.href = data.gallery_url;
    galleryLink.classList.remove("hidden");
  } else {
    galleryLink.classList.add("hidden");
  }

  const allVariants = [];
  for (const rec of data.records || []) {
    for (const v of rec.variants || []) {
      allVariants.push(v);
    }
  }
  $("download-all-btn").classList.toggle("hidden", allVariants.length === 0);

  // Render image comparison rows
  const container = $("results-container");
  container.innerHTML = "";
  if (!data.records || !data.records.length) {
    const empty = document.createElement("div");
    empty.className = "hint";
    empty.textContent =
      data.state === "FAILED"
        ? "Aucune image générée pour ce job."
        : "En attente des premières images stylisées par le GPU L4 Spot...";
    container.appendChild(empty);
    return;
  }

  for (const rec of data.records) {
    const block = document.createElement("article");
    block.className = "result-item";

    const head = document.createElement("div");
    head.className = "result-item-head";
    const strong = document.createElement("strong");
    strong.textContent = rec.source_filename || "Image";
    const promptSpan = document.createElement("span");
    promptSpan.className = "hint";
    promptSpan.textContent = rec.prompt || "";
    head.append(strong, promptSpan);

    const grid = document.createElement("div");
    grid.className = "result-grid";

    // Original cell
    grid.appendChild(
      buildResultCell({
        label: "Original",
        imgUrl: rec.original_url,
        subText: rec.width && rec.height ? `${rec.width}×${rec.height}` : "",
        downloadUrl: null,
        filename: rec.source_filename,
      }),
    );

    // Optional Canny cell
    if (rec.canny_url) {
      grid.appendChild(
        buildResultCell({
          label: "Contours Canny",
          imgUrl: rec.canny_url,
          subText: "Structure",
          downloadUrl: null,
          filename: `${rec.source_filename} (Canny)`,
        }),
      );
    }

    // Stylized variants
    for (const variant of rec.variants || []) {
      grid.appendChild(
        buildResultCell({
          label: variant.label || `Niveau ${variant.strength}`,
          imgUrl: variant.preview_url,
          subText: variant.filename,
          downloadUrl: variant.download_url,
          filename: variant.filename,
        }),
      );
    }

    block.append(head, grid);
    container.appendChild(block);
  }
}

function buildResultCell({ label, imgUrl, subText, downloadUrl, filename }) {
  const cell = document.createElement("div");
  cell.className = "result-cell";

  const lbl = document.createElement("div");
  lbl.className = "result-cell-label";
  lbl.textContent = label;

  const img = document.createElement("img");
  img.src = imgUrl;
  img.alt = filename || label;
  img.loading = "lazy";
  img.addEventListener("click", () => openLightbox(imgUrl, `${label} — ${filename || ""}`, downloadUrl));

  const foot = document.createElement("div");
  foot.className = "result-cell-foot";
  const sub = document.createElement("span");
  sub.className = "hint";
  sub.textContent = subText || "";
  foot.appendChild(sub);

  if (downloadUrl) {
    const a = document.createElement("a");
    a.href = downloadUrl;
    a.download = filename || "stylized.png";
    a.className = "btn btn-primary btn-xs";
    a.textContent = "Télécharger";
    foot.appendChild(a);
  }

  cell.append(lbl, img, foot);
  return cell;
}

async function downloadAllAsZip() {
  if (!state.activeJob || !state.activeJob.data) return;
  const btn = $("download-all-btn");
  const variants = [];
  for (const rec of state.activeJob.data.records || []) {
    for (const v of rec.variants || []) {
      variants.push(v);
    }
  }
  if (!variants.length) return;

  btn.disabled = true;
  const origLabel = btn.textContent;
  try {
    const entries = [];
    for (let i = 0; i < variants.length; i++) {
      btn.textContent = `Préparation ZIP (${i + 1}/${variants.length})...`;
      const resp = await fetch(variants[i].preview_url);
      if (!resp.ok) throw new Error(`Téléchargement échoué pour ${variants[i].filename}`);
      const buf = new Uint8Array(await resp.arrayBuffer());
      entries.push({ name: variants[i].filename || `image_${i + 1}.png`, bytes: buf });
    }
    const zipBlob = buildStoreZip(entries);
    const url = URL.createObjectURL(zipBlob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${state.activeJob.jobId}_stylized.zip`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  } catch (err) {
    showAlert(`Impossible de créer le ZIP : ${err.message}`, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = origLabel;
  }
}

async function loadHistory() {
  const list = $("history-list");
  try {
    const data = await apiFetch("/api/jobs");
    const jobs = data.jobs || [];
    list.innerHTML = "";
    if (!jobs.length) {
      const empty = document.createElement("div");
      empty.className = "hint";
      empty.textContent = "Aucun traitement enregistré pour l'instant.";
      list.appendChild(empty);
      return;
    }

    for (const job of jobs) {
      const row = document.createElement("div");
      row.className = "history-row";
      if (state.activeJob && state.activeJob.jobId === job.job_id) {
        row.classList.add("active-job");
      }

      const main = document.createElement("div");
      main.className = "history-main";
      const title = document.createElement("strong");
      title.textContent = job.filter_title || job.spec_name;
      const sub = document.createElement("span");
      sub.className = "hint";
      sub.textContent = `${job.job_id}${job.mode ? ` • ${job.mode}` : ""} • ${formatIsoDate(job.create_time)}`;
      main.append(title, sub);

      const right = document.createElement("div");
      right.className = "row-gap";
      const m = stateMeta(job.state);
      const badge = document.createElement("span");
      badge.className = `badge ${m.cls}`;
      badge.textContent = m.label;

      const viewBtn = document.createElement("button");
      viewBtn.type = "button";
      viewBtn.className = "btn btn-ghost btn-sm";
      viewBtn.textContent = "Ouvrir";
      viewBtn.addEventListener("click", () => {
        openJob(job.spec_name, job.job_id, !["SUCCEEDED", "FAILED"].includes(job.state));
        $("results-section").scrollIntoView({ behavior: "smooth" });
      });

      right.append(badge, viewBtn);
      row.append(main, right);
      list.appendChild(row);
    }
  } catch (err) {
    list.innerHTML = "";
    const msg = document.createElement("div");
    msg.className = "hint";
    msg.textContent = `Impossible de charger l'historique : ${err.message}`;
    list.appendChild(msg);
  }
}

/* -------------------------------------------------------------------------
 * Lightbox
 * ------------------------------------------------------------------------- */
function openLightbox(imgUrl, caption, downloadUrl) {
  $("lightbox-img").src = imgUrl;
  $("lightbox-caption").textContent = caption;
  const dl = $("lightbox-download");
  if (downloadUrl) {
    dl.href = downloadUrl;
    dl.classList.remove("hidden");
  } else {
    dl.classList.add("hidden");
  }
  $("lightbox").classList.remove("hidden");
}

function closeLightbox() {
  $("lightbox").classList.add("hidden");
  $("lightbox-img").src = "";
}

/* -------------------------------------------------------------------------
 * Bootstrap & Event Bindings
 * ------------------------------------------------------------------------- */
function init() {
  const savedUrl = localStorage.getItem(STORAGE_KEYS.apiUrl) || DEFAULT_API_URL;
  const savedToken = localStorage.getItem(STORAGE_KEYS.token) || "";
  $("api-url-input").value = savedUrl;
  $("api-token-input").value = savedToken;

  $("toggle-conn-btn").addEventListener("click", () => {
    $("conn-panel").classList.toggle("hidden");
  });

  $("conn-form").addEventListener("submit", (ev) => {
    ev.preventDefault();
    connectAndLoad($("api-url-input").value, $("api-token-input").value);
  });

  $("disconnect-btn").addEventListener("click", () => {
    stopPolling();
    localStorage.removeItem(STORAGE_KEYS.token);
    state.token = "";
    $("api-token-input").value = "";
    setConnectedUi(false);
  });

  // Dropzone
  const dz = $("dropzone");
  const fileInput = $("file-input");
  dz.addEventListener("click", () => fileInput.click());
  dz.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files.length) addFiles(fileInput.files);
    fileInput.value = "";
  });
  dz.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    dz.classList.add("drag-over");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
  dz.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dz.classList.remove("drag-over");
    if (ev.dataTransfer && ev.dataTransfer.files) addFiles(ev.dataTransfer.files);
  });
  $("clear-files-btn").addEventListener("click", clearAllFiles);

  // Mode buttons & settings
  for (const btn of document.querySelectorAll(".mode-btn")) {
    btn.addEventListener("click", () => selectMode(btn.dataset.mode));
  }
  $("lora-scale-input").addEventListener("input", () => {
    $("lora-scale-val").textContent = Number($("lora-scale-input").value).toFixed(2);
  });
  $("strengths-input").addEventListener("input", updateLaunchSummary);

  $("preset-single-btn").addEventListener("click", () => {
    const f = getSelectedFilter();
    const defs = f && f.defaults ? f.defaults[state.selectedMode] : null;
    const mid = defs && defs.strengths && defs.strengths.length
      ? defs.strengths[Math.floor(defs.strengths.length / 2)]
      : 0.45;
    $("strengths-input").value = Number(mid).toFixed(2);
    updateLaunchSummary();
  });
  $("preset-triple-btn").addEventListener("click", () => {
    const f = getSelectedFilter();
    const defs = f && f.defaults ? f.defaults[state.selectedMode] : null;
    const list = (defs && defs.strengths) || [0.35, 0.45, 0.6];
    $("strengths-input").value = list.map((v) => Number(v).toFixed(2)).join(", ");
    updateLaunchSummary();
  });

  $("random-seed-btn").addEventListener("click", () => {
    $("seed-input").value = String(Math.floor(Math.random() * 999999));
  });

  $("run-btn").addEventListener("click", launchJob);
  $("refresh-job-btn").addEventListener("click", fetchAndRenderActiveJob);
  $("refresh-history-btn").addEventListener("click", loadHistory);
  $("download-all-btn").addEventListener("click", downloadAllAsZip);

  $("lightbox-close").addEventListener("click", closeLightbox);
  $("lightbox").addEventListener("click", (ev) => {
    if (ev.target === $("lightbox")) closeLightbox();
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") closeLightbox();
  });

  // Auto-connect when URL + token are already saved
  if (savedUrl && savedToken) {
    connectAndLoad(savedUrl, savedToken);
  }
}

document.addEventListener("DOMContentLoaded", init);

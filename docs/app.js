/* LoRA Factory Studio — Persistent Gallery & Filter Runner (Static GitHub Pages) */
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
};

const state = {
  apiUrl: "",
  token: "",
  filters: [],
  maxImages: 12,
  maxUploadMb: 15,
  selectedFilterName: "",
  selectedMode: "controlnet_canny",
  // Queue for Bloc 1: { id, kind: 'local'|'reuse', name, previewUrl, file?, size?, width?, height?, sourceRef? }
  queue: [],
  // Persistent gallery from GET /api/gallery
  gallery: {
    originals: [],
    active_jobs: [],
    stats: {
      originals_count: 0,
      variants_count: 0,
      hidden_total_count: 0,
    },
  },
  galleryFilter: "all", // 'all' | 'level_1' | 'level_2' | 'originals' | 'filtered'
  galleryView: "grouped", // 'grouped' | 'grid'
  showCanny: false,
  showHidden: false,
  selectedIds: new Set(),
  visibleItemsIndex: [], // flat ordered list of currently visible items (for Lightbox & ZIP)
  lightboxIdx: -1,
  trackedJob: null, // { specName, jobId, completedCount }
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
    lv.setUint16(6, 0x0800, true);
    lv.setUint16(8, 0, true);
    lv.setUint32(14, sum, true);
    lv.setUint32(18, data.length, true);
    lv.setUint32(22, data.length, true);
    lv.setUint16(26, nameBytes.length, true);
    new Uint8Array(local, 30).set(nameBytes);
    localParts.push(new Uint8Array(local), data);

    const central = new ArrayBuffer(46 + nameBytes.length);
    const cv = new DataView(central);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint32(16, sum, true);
    cv.setUint32(20, data.length, true);
    cv.setUint32(24, data.length, true);
    cv.setUint16(28, nameBytes.length, true);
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
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);

  return new Blob([...localParts, ...centralParts, new Uint8Array(eocd)], {
    type: "application/zip",
  });
}

/* -------------------------------------------------------------------------
 * Helpers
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
  if (!bytes) return "";
  if (bytes < 1024) return `${bytes} o`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} Ko`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} Mo`;
}

function stateMeta(st) {
  return STATE_META[st] || { label: st || "Inconnu", cls: "badge-muted", pct: 15 };
}

function modeShortLabel(mode) {
  return mode === "controlnet_canny" ? "ControlNet" : "Img2Img";
}

function variantBadgeText(v) {
  const lvl = v.short_level || v.level_label || "Filtre";
  const prefix = v.mode === "controlnet_canny" ? "CN" : "Img";
  const st = v.strength !== null && v.strength !== undefined ? Number(v.strength).toFixed(2) : "?";
  return `${lvl} • ${prefix} ${st}`;
}

function variantMetaLine(v) {
  const parts = [];
  if (v.lora_scale) parts.push(`LoRA ${v.lora_scale}`);
  parts.push(modeShortLabel(v.mode));
  if (v.num_inference_steps) parts.push(`${v.num_inference_steps} steps`);
  if (v.seed !== null && v.seed !== undefined) parts.push(`seed ${v.seed}`);
  return parts.join(" • ");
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
 * Connection & Bootstrap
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
    const [filtersData, galleryData] = await Promise.all([
      apiFetch("/api/filters"),
      apiFetch("/api/gallery"),
    ]);
    localStorage.setItem(STORAGE_KEYS.apiUrl, state.apiUrl);
    localStorage.setItem(STORAGE_KEYS.token, state.token);

    state.filters = filtersData.filters || [];
    state.maxImages = filtersData.max_images_per_job || 12;
    state.maxUploadMb = filtersData.max_upload_mb || 15;

    setConnectedUi(true);
    renderFilters();
    if (state.filters.length) {
      selectFilter(state.filters[0].name);
    }
    updateQueueUi();
    applyGalleryPayload(galleryData);

    // Auto-track any running Cloud Batch job on page load
    if (galleryData.active_jobs && galleryData.active_jobs.length) {
      const running = galleryData.active_jobs[0];
      startTrackingJob(running.spec_name, running.job_id);
    }
  } catch (err) {
    setConnectedUi(false);
    showAlert(`Impossible de joindre l'API : ${err.message}`, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "Se connecter";
  }
}

/* -------------------------------------------------------------------------
 * Bloc 1 : Filter Selection, Settings & Input Queue (Local + Gallery Reuse)
 * ------------------------------------------------------------------------- */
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
    ? "ControlNet : 0.30 = libre et pictural, 0.60 = contours très fidèles à la photo."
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
      throw new Error(`Valeur invalide (${v}) : doit être comprise entre 0.05 et 0.98.`);
    }
  }
  return vals.map((v) => Math.round(v * 1000) / 1000);
}

function addLocalFiles(fileList) {
  clearAlert();
  const maxBytes = state.maxUploadMb * 1024 * 1024;
  for (const file of Array.from(fileList)) {
    if (state.queue.length >= state.maxImages) {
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
      id: `local-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      kind: "local",
      name: file.name,
      previewUrl: url,
      file,
      size: file.size,
      width: 0,
      height: 0,
    };
    const img = new Image();
    img.onload = () => {
      entry.width = img.naturalWidth;
      entry.height = img.naturalHeight;
      updateQueueUi();
    };
    img.src = url;
    state.queue.push(entry);
  }
  updateQueueUi();
}

function addReusedOriginal(orig) {
  clearAlert();
  if (state.queue.length >= state.maxImages) {
    showAlert(`Maximum ${state.maxImages} images par lot atteint.`, "warn");
    return;
  }
  // Avoid adding the exact same gallery original twice
  const already = state.queue.some(
    (q) => q.kind === "reuse" && q.sourceRef && q.sourceRef.filename === orig.filename,
  );
  if (!already) {
    state.queue.push({
      id: `reuse-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      kind: "reuse",
      name: orig.filename,
      previewUrl: orig.thumb_url,
      width: orig.width || 0,
      height: orig.height || 0,
      sourceRef: orig.source_ref,
    });
    updateQueueUi();
  }
  $("apply-panel").open = true;
  $("apply-panel").scrollIntoView({ behavior: "smooth", block: "start" });
}

function removeQueueItem(id) {
  const idx = state.queue.findIndex((q) => q.id === id);
  if (idx >= 0) {
    if (state.queue[idx].kind === "local") {
      URL.revokeObjectURL(state.queue[idx].previewUrl);
    }
    state.queue.splice(idx, 1);
  }
  updateQueueUi();
}

function clearQueue() {
  for (const item of state.queue) {
    if (item.kind === "local") URL.revokeObjectURL(item.previewUrl);
  }
  state.queue = [];
  updateQueueUi();
}

function updateQueueUi() {
  $("file-counter").textContent = `${state.queue.length} / ${state.maxImages} image(s)`;
  $("clear-files-btn").classList.toggle("hidden", state.queue.length === 0);

  const grid = $("preview-grid");
  grid.classList.toggle("hidden", state.queue.length === 0);
  grid.innerHTML = "";
  for (const item of state.queue) {
    const card = document.createElement("div");
    card.className = "preview-card";

    const img = document.createElement("img");
    img.src = item.previewUrl;
    img.alt = item.name;
    card.appendChild(img);

    if (item.kind === "reuse") {
      const originTag = document.createElement("span");
      originTag.className = "preview-origin-tag";
      originTag.textContent = "Galerie";
      card.appendChild(originTag);
    }

    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "preview-remove";
    rm.textContent = "×";
    rm.title = "Retirer";
    rm.addEventListener("click", () => removeQueueItem(item.id));
    card.appendChild(rm);

    const meta = document.createElement("div");
    meta.className = "preview-meta";
    const name = document.createElement("div");
    name.className = "preview-name";
    name.textContent = item.name;
    name.title = item.name;
    const sub = document.createElement("div");
    sub.className = "hint";
    const parts = [];
    if (item.width > 0 && item.height > 0) parts.push(`${item.width}×${item.height}`);
    if (item.size) parts.push(formatBytes(item.size));
    if (item.kind === "reuse" && !parts.length) parts.push("Déjà sur GCS");
    sub.textContent = parts.join(" • ");
    meta.append(name, sub);
    card.appendChild(meta);
    grid.appendChild(card);
  }
  updateLaunchSummary();
}

function updateLaunchSummary() {
  const f = getSelectedFilter();
  const btn = $("run-btn");
  const summary = $("launch-summary");
  if (!f || state.queue.length === 0 || state.isLaunching) {
    btn.disabled = true;
    if (!f) {
      summary.textContent = "Aucun filtre disponible.";
    } else if (state.queue.length === 0) {
      summary.textContent = "Ajoute une image ou clique sur « ↻ Réutiliser » dans la galerie.";
    }
    return;
  }

  let countLevels = 0;
  try {
    countLevels = parseStrengthsField().length;
  } catch {
    countLevels = 0;
  }
  const totalOut = state.queue.length * Math.max(1, countLevels);
  summary.textContent = `${state.queue.length} image(s) × ${countLevels || "?"} niveau(x) = ${totalOut} rendu(s) avec ${f.level_label} (${f.title}) en ${modeShortLabel(state.selectedMode)}.`;
  btn.disabled = false;
}

/* -------------------------------------------------------------------------
 * Active GPU Job Banner & Launch Pipeline
 * ------------------------------------------------------------------------- */
function setBanner(visible, { badgeText = "", badgeCls = "badge-info", label = "", pct = 0, detail = "", closable = false } = {}) {
  const banner = $("active-job-banner");
  banner.classList.toggle("hidden", !visible);
  if (!visible) return;
  const b = $("active-job-badge");
  b.textContent = badgeText;
  b.className = `badge ${badgeCls}`;
  $("active-job-label").textContent = label;
  $("active-job-pct").textContent = pct ? `${Math.round(pct)}%` : "";
  $("active-job-fill").style.width = `${Math.max(4, Math.min(100, pct))}%`;
  $("active-job-detail").textContent = detail;
  $("dismiss-banner-btn").classList.toggle("hidden", !closable);
}

function stopPolling() {
  if (state.pollTimer !== null) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

async function launchJob() {
  clearAlert();
  const f = getSelectedFilter();
  if (!f || !state.queue.length) return;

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
    setBanner(true, {
      badgeText: "Préparation",
      badgeCls: "badge-info",
      label: "Préparation du lot sur GCS...",
      pct: 6,
    });
    const created = await apiFetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filter: f.name }),
    });
    const jobId = created.job_id;
    const specName = created.spec_name;

    for (let i = 0; i < state.queue.length; i++) {
      const item = state.queue[i];
      const pct = 8 + ((i + 1) / state.queue.length) * 14;
      setBanner(true, {
        badgeText: "Envoi",
        badgeCls: "badge-info",
        label:
          item.kind === "reuse"
            ? `Copie GCS de l'originale (${i + 1}/${state.queue.length})...`
            : `Envoi des images (${i + 1}/${state.queue.length})...`,
        pct,
        detail: item.name,
      });

      if (item.kind === "reuse") {
        await apiFetch(
          `/api/jobs/${encodeURIComponent(specName)}/${encodeURIComponent(jobId)}/reuse`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              source_spec: item.sourceRef.spec_name,
              source_job_id: item.sourceRef.job_id,
              source_rel_file: item.sourceRef.rel_file,
              filename: item.sourceRef.filename,
            }),
          },
        );
      } else {
        const q = encodeURIComponent(item.name);
        await apiFetch(
          `/api/jobs/${encodeURIComponent(specName)}/${encodeURIComponent(jobId)}/inputs?filename=${q}`,
          {
            method: "POST",
            headers: { "Content-Type": item.file.type || "application/octet-stream" },
            body: item.file,
          },
        );
      }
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

    setBanner(true, {
      badgeText: "Lancement",
      badgeCls: "badge-info",
      label:
        payload.auto_prompt && !payload.prompt_override
          ? "Analyse Gemini Vision & démarrage GPU L4 Spot..."
          : "Démarrage du job Cloud Batch L4 Spot...",
      pct: 24,
      detail: `${f.level_label} (${f.title})`,
    });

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

    clearQueue();
    startTrackingJob(specName, jobId);
  } catch (err) {
    showAlert(`Échec du lancement : ${err.message}`, "err");
    setBanner(false);
  } finally {
    state.isLaunching = false;
    updateLaunchSummary();
  }
}

function startTrackingJob(specName, jobId) {
  stopPolling();
  state.trackedJob = { specName, jobId, completedCount: 0 };
  pollTrackedJob();
  state.pollTimer = setInterval(pollTrackedJob, 8000);
}

async function pollTrackedJob() {
  if (!state.trackedJob) return;
  const { specName, jobId } = state.trackedJob;
  try {
    const data = await apiFetch(
      `/api/jobs/${encodeURIComponent(specName)}/${encodeURIComponent(jobId)}`,
    );
    const meta = stateMeta(data.state);
    const expected = (data.config && data.config.expected_count) || 0;
    const done = data.completed_count || 0;

    // Refresh gallery progressively whenever new stylized images arrive
    if (done > state.trackedJob.completedCount) {
      state.trackedJob.completedCount = done;
      await refreshGallery(false);
    }

    if (["QUEUED", "SCHEDULED", "RUNNING"].includes(data.state)) {
      let pct = meta.pct;
      if (data.state === "RUNNING" && expected > 0 && done > 0) {
        pct = 65 + (done / expected) * 32;
      }
      const lastEv = (data.events || []).slice(-1)[0];
      setBanner(true, {
        badgeText: meta.label,
        badgeCls: meta.cls,
        label: `${data.filter_title || specName} — ${done}/${expected || "?"} image(s) prête(s)`,
        pct,
        detail: lastEv
          ? lastEv.description
          : "Les images apparaîtront automatiquement dans la galerie ci-dessous.",
      });
    } else if (data.state === "SUCCEEDED") {
      stopPolling();
      await refreshGallery(false);
      setBanner(true, {
        badgeText: "Terminé",
        badgeCls: "badge-ok",
        label: `Traitement terminé — ${done} image(s) ajoutée(s) à ta galerie !`,
        pct: 100,
        detail: `${data.filter_title || specName}`,
        closable: true,
      });
    } else if (data.state === "FAILED") {
      stopPolling();
      const lastEv = (data.events || []).slice(-1)[0];
      setBanner(true, {
        badgeText: "Échec",
        badgeCls: "badge-err",
        label: `Le traitement GPU a échoué (${jobId})`,
        pct: 100,
        detail: lastEv ? lastEv.description : "Consulte Cloud Logging sur amazonia-sim.",
        closable: true,
      });
    }
  } catch (err) {
    // Non-fatal during polling
    setBanner(true, {
      badgeText: "Suivi",
      badgeCls: "badge-warn",
      label: `Reconnexion au suivi du job ${jobId}...`,
      pct: 50,
      detail: err.message,
      closable: true,
    });
  }
}

/* -------------------------------------------------------------------------
 * Bloc 2 : Persistent Gallery (Originals + All Filtered Variants)
 * ------------------------------------------------------------------------- */
async function refreshGallery(showSpinner = true) {
  const btn = $("refresh-gallery-btn");
  if (showSpinner) {
    btn.disabled = true;
    btn.textContent = "Chargement...";
  }
  try {
    const payload = await apiFetch("/api/gallery");
    applyGalleryPayload(payload);
  } catch (err) {
    showAlert(`Impossible de charger la galerie : ${err.message}`, "err");
  } finally {
    if (showSpinner) {
      btn.disabled = false;
      btn.textContent = "Rafraîchir";
    }
  }
}

function applyGalleryPayload(payload) {
  state.gallery = payload || {
    originals: [],
    active_jobs: [],
    stats: { originals_count: 0, variants_count: 0, hidden_total_count: 0 },
  };
  const stats = state.gallery.stats || {};
  const visOrig = (state.gallery.originals || []).filter((o) => !o.hidden).length;
  const visVars = (state.gallery.originals || []).reduce(
    (acc, o) => acc + (o.hidden ? 0 : (o.variants || []).filter((v) => !v.hidden).length),
    0,
  );
  $("gallery-stats").textContent = `${visOrig} originale(s) • ${visVars} image(s) filtrée(s)`;
  $("show-hidden-label").textContent = `Masquées (${stats.hidden_total_count || 0})`;
  renderGallery();
}

function variantMatchesFilter(v) {
  if (!state.showHidden && v.hidden) return false;
  if (state.galleryFilter === "originals") return false;
  if (state.galleryFilter === "level_1") return Number(v.level) === 1;
  if (state.galleryFilter === "level_2") return Number(v.level) === 2;
  return true;
}

function buildItemDescriptorFromOriginal(orig) {
  return {
    id: orig.id,
    kind: "original",
    title: `Originale — ${orig.filename}`,
    badge: "Originale",
    badgeCls: "badge-orig",
    sub: orig.width && orig.height ? `${orig.width}×${orig.height}` : orig.filename,
    prompt: "",
    thumbUrl: orig.thumb_url,
    fullUrl: orig.full_url,
    downloadUrl: orig.download_url,
    downloadFilename: orig.filename,
    hidden: Boolean(orig.hidden),
    canHide: true,
    originalObj: orig,
  };
}

function buildItemDescriptorFromCanny(orig) {
  if (!orig.canny) return null;
  return {
    id: orig.canny.id,
    kind: "canny",
    title: `Contours Canny — ${orig.filename}`,
    badge: "Canny",
    badgeCls: "badge-muted",
    sub: "Structure extraite",
    prompt: "",
    thumbUrl: orig.canny.thumb_url,
    fullUrl: orig.canny.full_url,
    downloadUrl: orig.canny.download_url,
    downloadFilename: orig.canny.download_filename,
    hidden: false,
    canHide: false,
    originalObj: orig,
  };
}

function buildItemDescriptorFromVariant(orig, v) {
  return {
    id: v.id,
    kind: "variant",
    title: `${v.level_label} — ${orig.filename}`,
    badge: variantBadgeText(v),
    badgeCls: Number(v.level) === 2 ? "badge-ok" : "badge-info",
    sub: variantMetaLine(v),
    prompt: v.prompt || "",
    thumbUrl: v.thumb_url,
    fullUrl: v.full_url,
    downloadUrl: v.download_url,
    downloadFilename: v.download_filename || v.filename,
    hidden: Boolean(v.hidden),
    canHide: true,
    originalObj: orig,
  };
}

function renderGallery() {
  const container = $("gallery-container");
  container.innerHTML = "";
  state.visibleItemsIndex = [];

  const allOriginals = state.gallery.originals || [];
  const visibleOriginals = allOriginals.filter((o) => state.showHidden || !o.hidden);

  if (!visibleOriginals.length) {
    const empty = document.createElement("div");
    empty.className = "hint";
    empty.textContent = allOriginals.length
      ? "Toutes les images sont actuellement masquées. Coche « Masquées » pour les afficher."
      : "Aucune image pour le moment. Charge une image ci-dessus pour appliquer ton premier filtre !";
    container.appendChild(empty);
    updateSelectionToolbar();
    return;
  }

  if (state.galleryView === "grouped") {
    renderGroupedGallery(container, visibleOriginals);
  } else {
    renderFlatGridGallery(container, visibleOriginals);
  }

  if (!state.visibleItemsIndex.length) {
    const empty = document.createElement("div");
    empty.className = "hint";
    empty.textContent = "Aucune image ne correspond à ce filtre.";
    container.appendChild(empty);
  }

  updateSelectionToolbar();
}

function renderGroupedGallery(container, originals) {
  for (const orig of originals) {
    const variants = (orig.variants || []).filter(variantMatchesFilter);
    const includeOriginalTile = state.galleryFilter !== "filtered";

    // Skip rows that have nothing to show under current filter (e.g. "Niveau 2" filter on a N1-only image)
    if (
      (state.galleryFilter === "level_1" ||
        state.galleryFilter === "level_2" ||
        state.galleryFilter === "filtered") &&
      variants.length === 0
    ) {
      continue;
    }

    const groupEl = document.createElement("article");
    groupEl.className = `orig-group${orig.hidden ? " is-hidden" : ""}`;

    // Header
    const head = document.createElement("div");
    head.className = "orig-group-head";

    const titleWrap = document.createElement("div");
    titleWrap.className = "orig-group-title";
    const strong = document.createElement("strong");
    strong.textContent = orig.filename;
    const counts = [];
    const n1 = (orig.variants || []).filter((v) => !v.hidden && Number(v.level) === 1).length;
    const n2 = (orig.variants || []).filter((v) => !v.hidden && Number(v.level) === 2).length;
    if (n1) counts.push(`${n1} N1`);
    if (n2) counts.push(`${n2} N2`);
    const other = (orig.variants || []).filter(
      (v) => !v.hidden && Number(v.level) !== 1 && Number(v.level) !== 2,
    ).length;
    if (other) counts.push(`${other} autre(s)`);
    const metaSpan = document.createElement("span");
    metaSpan.className = "hint";
    metaSpan.textContent = counts.length ? counts.join(" • ") : "Aucune variante active";
    titleWrap.append(strong, metaSpan);

    const actions = document.createElement("div");
    actions.className = "row-gap";

    const reuseBtn = document.createElement("button");
    reuseBtn.type = "button";
    reuseBtn.className = "btn btn-ghost btn-xs";
    reuseBtn.textContent = "↻ Réutiliser";
    reuseBtn.title = "Ajouter cette originale dans le bloc « Appliquer un filtre »";
    reuseBtn.addEventListener("click", () => addReusedOriginal(orig));
    actions.appendChild(reuseBtn);

    if (variants.length > 0) {
      const zipBtn = document.createElement("button");
      zipBtn.type = "button";
      zipBtn.className = "btn btn-ghost btn-xs";
      zipBtn.textContent = `ZIP (${variants.length})`;
      zipBtn.title = "Télécharger toutes les versions filtrées visibles de cette photo";
      const groupItems = variants.map((v) => buildItemDescriptorFromVariant(orig, v));
      zipBtn.addEventListener("click", () =>
        downloadItemsAsZip(groupItems, `${orig.filename.replace(/\.[^.]+$/, "")}_filtrees.zip`, zipBtn),
      );
      actions.appendChild(zipBtn);
    }

    const hideOrigBtn = document.createElement("button");
    hideOrigBtn.type = "button";
    hideOrigBtn.className = "btn btn-subtle btn-xs";
    hideOrigBtn.textContent = orig.hidden ? "Réafficher" : "Masquer";
    hideOrigBtn.addEventListener("click", () => toggleVisibility(orig.id, !orig.hidden));
    actions.appendChild(hideOrigBtn);

    head.append(titleWrap, actions);

    // Tiles
    const grid = document.createElement("div");
    grid.className = "tiles-grid";

    if (includeOriginalTile) {
      const desc = buildItemDescriptorFromOriginal(orig);
      const idx = state.visibleItemsIndex.push(desc) - 1;
      grid.appendChild(buildGalleryTile(desc, idx, false));
    }

    if (state.showCanny && orig.canny && state.galleryFilter !== "originals") {
      const cannyDesc = buildItemDescriptorFromCanny(orig);
      if (cannyDesc) {
        const idx = state.visibleItemsIndex.push(cannyDesc) - 1;
        grid.appendChild(buildGalleryTile(cannyDesc, idx, false));
      }
    }

    for (const v of variants) {
      const desc = buildItemDescriptorFromVariant(orig, v);
      const idx = state.visibleItemsIndex.push(desc) - 1;
      grid.appendChild(buildGalleryTile(desc, idx, false));
    }

    groupEl.append(head, grid);
    container.appendChild(groupEl);
  }
}

function renderFlatGridGallery(container, originals) {
  const grid = document.createElement("div");
  grid.className = "tiles-grid";

  for (const orig of originals) {
    if (state.galleryFilter === "all" || state.galleryFilter === "originals") {
      const desc = buildItemDescriptorFromOriginal(orig);
      const idx = state.visibleItemsIndex.push(desc) - 1;
      grid.appendChild(buildGalleryTile(desc, idx, true));
    }
    if (state.showCanny && orig.canny && state.galleryFilter !== "originals") {
      const cannyDesc = buildItemDescriptorFromCanny(orig);
      if (cannyDesc) {
        const idx = state.visibleItemsIndex.push(cannyDesc) - 1;
        grid.appendChild(buildGalleryTile(cannyDesc, idx, true));
      }
    }
    for (const v of (orig.variants || []).filter(variantMatchesFilter)) {
      const desc = buildItemDescriptorFromVariant(orig, v);
      const idx = state.visibleItemsIndex.push(desc) - 1;
      grid.appendChild(buildGalleryTile(desc, idx, true));
    }
  }

  container.appendChild(grid);
}

function buildGalleryTile(item, visibleIdx, showFilenameInMeta) {
  const tile = document.createElement("div");
  const isSelected = state.selectedIds.has(item.id);
  tile.className = [
    "tile",
    item.kind === "original" ? "tile-original" : "",
    isSelected ? "tile-selected" : "",
    item.hidden ? "tile-hidden" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const top = document.createElement("div");
  top.className = "tile-top";

  const badge = document.createElement("span");
  badge.className = `badge ${item.badgeCls}`;
  badge.textContent = item.badge;

  const chk = document.createElement("input");
  chk.type = "checkbox";
  chk.className = "tile-check";
  chk.checked = isSelected;
  chk.title = "Sélectionner pour téléchargement ZIP";
  chk.addEventListener("change", () => {
    if (chk.checked) {
      state.selectedIds.add(item.id);
    } else {
      state.selectedIds.delete(item.id);
    }
    tile.classList.toggle("tile-selected", chk.checked);
    updateSelectionToolbar();
  });
  top.append(badge, chk);

  const imgWrap = document.createElement("div");
  imgWrap.className = "tile-img-wrap";
  const img = document.createElement("img");
  img.src = item.thumbUrl;
  img.alt = item.title;
  img.loading = "lazy";
  imgWrap.addEventListener("click", () => openLightbox(visibleIdx));
  imgWrap.appendChild(img);

  const meta = document.createElement("div");
  meta.className = "tile-meta";
  meta.textContent = showFilenameInMeta
    ? `${item.originalObj.filename} • ${item.sub}`
    : item.sub;
  meta.title = meta.textContent;

  const actions = document.createElement("div");
  actions.className = "tile-actions";

  const leftBtns = document.createElement("div");
  leftBtns.className = "row-gap";

  const dl = document.createElement("a");
  dl.href = item.downloadUrl;
  dl.download = item.downloadFilename;
  dl.className = "btn btn-primary btn-xs";
  dl.textContent = "Télécharger";
  leftBtns.appendChild(dl);

  if (showFilenameInMeta && item.kind === "original") {
    const reuse = document.createElement("button");
    reuse.type = "button";
    reuse.className = "btn btn-ghost btn-xs";
    reuse.textContent = "↻";
    reuse.title = "Réutiliser cette originale";
    reuse.addEventListener("click", () => addReusedOriginal(item.originalObj));
    leftBtns.appendChild(reuse);
  }
  actions.appendChild(leftBtns);

  if (item.canHide) {
    const hideBtn = document.createElement("button");
    hideBtn.type = "button";
    hideBtn.className = "btn btn-subtle btn-xs";
    hideBtn.textContent = item.hidden ? "Réafficher" : "Masquer";
    hideBtn.addEventListener("click", () => toggleVisibility(item.id, !item.hidden));
    actions.appendChild(hideBtn);
  }

  tile.append(top, imgWrap, meta, actions);
  return tile;
}

function updateSelectionToolbar() {
  // Keep only selected IDs that are currently visible
  const visibleMap = new Map(state.visibleItemsIndex.map((it) => [it.id, it]));
  const selectedVisible = [...state.selectedIds].filter((id) => visibleMap.has(id));
  const dlBtn = $("download-zip-btn");
  const clearSelBtn = $("clear-selection-btn");

  if (selectedVisible.length > 0) {
    clearSelBtn.classList.remove("hidden");
    dlBtn.disabled = false;
    dlBtn.textContent = `Télécharger sélection (${selectedVisible.length}) .zip`;
    return;
  }

  clearSelBtn.classList.add("hidden");
  const defaultZipItems = getDefaultZipItems();
  dlBtn.disabled = defaultZipItems.length === 0;
  dlBtn.textContent =
    defaultZipItems.length > 0
      ? `Tout télécharger (${defaultZipItems.length}) .zip`
      : "Télécharger (.zip)";
}

function getDefaultZipItems() {
  if (state.galleryFilter === "originals") {
    return state.visibleItemsIndex.filter((it) => it.kind === "original");
  }
  const filtered = state.visibleItemsIndex.filter((it) => it.kind === "variant");
  return filtered.length ? filtered : state.visibleItemsIndex;
}

async function toggleVisibility(itemId, hidden) {
  clearAlert();
  try {
    await apiFetch("/api/gallery/visibility", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: itemId, hidden }),
    });
    if (hidden) {
      state.selectedIds.delete(itemId);
    }
    const wasLightboxOpen = !$("lightbox").classList.contains("hidden");
    const openId =
      wasLightboxOpen && state.visibleItemsIndex[state.lightboxIdx]
        ? state.visibleItemsIndex[state.lightboxIdx].id
        : null;

    await refreshGallery(false);

    if (wasLightboxOpen) {
      const nextIdx = state.visibleItemsIndex.findIndex((it) => it.id === openId);
      if (nextIdx >= 0) {
        openLightbox(nextIdx);
      } else {
        closeLightbox();
      }
    }
  } catch (err) {
    showAlert(`Impossible de modifier la visibilité : ${err.message}`, "err");
  }
}

async function downloadItemsAsZip(items, zipName, buttonEl) {
  if (!items.length) return;
  const origLabel = buttonEl.textContent;
  buttonEl.disabled = true;
  try {
    const entries = [];
    const usedNames = new Set();
    for (let i = 0; i < items.length; i++) {
      buttonEl.textContent = `ZIP ${i + 1}/${items.length}...`;
      const resp = await fetch(items[i].fullUrl);
      if (!resp.ok) throw new Error(`Échec téléchargement de ${items[i].downloadFilename}`);
      const buf = new Uint8Array(await resp.arrayBuffer());
      let name = items[i].downloadFilename || `image_${i + 1}.png`;
      if (usedNames.has(name)) {
        const dot = name.lastIndexOf(".");
        const stem = dot > 0 ? name.slice(0, dot) : name;
        const ext = dot > 0 ? name.slice(dot) : ".png";
        let n = 2;
        while (usedNames.has(`${stem}_${n}${ext}`)) n++;
        name = `${stem}_${n}${ext}`;
      }
      usedNames.add(name);
      entries.push({ name, bytes: buf });
    }
    const zipBlob = buildStoreZip(entries);
    const url = URL.createObjectURL(zipBlob);
    const a = document.createElement("a");
    a.href = url;
    a.download = zipName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  } catch (err) {
    showAlert(`Impossible de créer l'archive ZIP : ${err.message}`, "err");
  } finally {
    buttonEl.disabled = false;
    buttonEl.textContent = origLabel;
    updateSelectionToolbar();
  }
}

/* -------------------------------------------------------------------------
 * Fullscreen Lightbox with ← / → Navigation
 * ------------------------------------------------------------------------- */
function openLightbox(idx) {
  if (idx < 0 || idx >= state.visibleItemsIndex.length) return;
  state.lightboxIdx = idx;
  const item = state.visibleItemsIndex[idx];
  $("lightbox-img").src = item.fullUrl;
  $("lightbox-img").alt = item.title;
  $("lightbox-caption").textContent = item.title;
  $("lightbox-sub").textContent = `${item.badge} • ${item.sub}`;
  $("lightbox-counter").textContent = `${idx + 1} / ${state.visibleItemsIndex.length}`;

  const dl = $("lightbox-download");
  dl.href = item.downloadUrl;
  dl.download = item.downloadFilename;

  const hideBtn = $("lightbox-hide-btn");
  hideBtn.classList.toggle("hidden", !item.canHide);
  hideBtn.textContent = item.hidden ? "Réafficher" : "Masquer";

  const promptEl = $("lightbox-prompt");
  if (item.prompt) {
    promptEl.textContent = `Prompt : ${item.prompt}`;
    promptEl.classList.remove("hidden");
  } else {
    promptEl.classList.add("hidden");
  }

  $("lightbox-prev").disabled = state.visibleItemsIndex.length <= 1;
  $("lightbox-next").disabled = state.visibleItemsIndex.length <= 1;
  $("lightbox").classList.remove("hidden");
}

function stepLightbox(delta) {
  const n = state.visibleItemsIndex.length;
  if (!n) return;
  openLightbox((state.lightboxIdx + delta + n) % n);
}

function closeLightbox() {
  $("lightbox").classList.add("hidden");
  $("lightbox-img").src = "";
  state.lightboxIdx = -1;
}

/* -------------------------------------------------------------------------
 * Event Bindings & Init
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

  $("dismiss-banner-btn").addEventListener("click", () => setBanner(false));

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
    if (fileInput.files && fileInput.files.length) addLocalFiles(fileInput.files);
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
    if (ev.dataTransfer && ev.dataTransfer.files) addLocalFiles(ev.dataTransfer.files);
  });
  $("clear-files-btn").addEventListener("click", clearQueue);

  // Mode & Settings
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
    const mid =
      defs && defs.strengths && defs.strengths.length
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

  // Gallery Toolbar
  for (const pill of document.querySelectorAll("#filter-pills .pill")) {
    pill.addEventListener("click", () => {
      state.galleryFilter = pill.dataset.gfilter;
      for (const p of document.querySelectorAll("#filter-pills .pill")) {
        p.classList.toggle("active", p === pill);
      }
      renderGallery();
    });
  }
  for (const seg of document.querySelectorAll(".seg-btn")) {
    seg.addEventListener("click", () => {
      state.galleryView = seg.dataset.view;
      for (const s of document.querySelectorAll(".seg-btn")) {
        s.classList.toggle("active", s === seg);
      }
      renderGallery();
    });
  }
  $("show-canny-toggle").addEventListener("change", (ev) => {
    state.showCanny = ev.target.checked;
    renderGallery();
  });
  $("show-hidden-toggle").addEventListener("change", (ev) => {
    state.showHidden = ev.target.checked;
    renderGallery();
  });
  $("refresh-gallery-btn").addEventListener("click", () => refreshGallery(true));
  $("clear-selection-btn").addEventListener("click", () => {
    state.selectedIds.clear();
    renderGallery();
  });
  $("download-zip-btn").addEventListener("click", () => {
    const visibleMap = new Map(state.visibleItemsIndex.map((it) => [it.id, it]));
    const selectedItems = [...state.selectedIds]
      .map((id) => visibleMap.get(id))
      .filter(Boolean);
    const items = selectedItems.length ? selectedItems : getDefaultZipItems();
    const zipName = selectedItems.length
      ? `lora_factory_selection_${items.length}.zip`
      : `lora_factory_galerie_${items.length}.zip`;
    downloadItemsAsZip(items, zipName, $("download-zip-btn"));
  });

  // Lightbox
  $("lightbox-prev").addEventListener("click", () => stepLightbox(-1));
  $("lightbox-next").addEventListener("click", () => stepLightbox(1));
  $("lightbox-close").addEventListener("click", closeLightbox);
  $("lightbox-hide-btn").addEventListener("click", () => {
    const item = state.visibleItemsIndex[state.lightboxIdx];
    if (item && item.canHide) toggleVisibility(item.id, !item.hidden);
  });
  $("lightbox").addEventListener("click", (ev) => {
    if (ev.target === $("lightbox")) closeLightbox();
  });
  document.addEventListener("keydown", (ev) => {
    if ($("lightbox").classList.contains("hidden")) return;
    if (ev.key === "Escape") closeLightbox();
    else if (ev.key === "ArrowLeft") stepLightbox(-1);
    else if (ev.key === "ArrowRight") stepLightbox(1);
  });

  if (savedUrl && savedToken) {
    connectAndLoad(savedUrl, savedToken);
  }
}

document.addEventListener("DOMContentLoaded", init);

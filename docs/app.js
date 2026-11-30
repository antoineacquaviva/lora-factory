/* LoRA Factory Studio — Multi-Universe Watertight Galleries & Elimination Workflow */
"use strict";

// Updated automatically after Cloud Run deployment (can also be edited in the UI)
const DEFAULT_API_URL = "https://lora-factory-api-zdlxre7soq-ez.a.run.app";

const STORAGE_KEYS = {
  apiUrl: "lf_studio_api_url",
  token: "lf_studio_access_token",
  universe: "lf_studio_active_universe",
};

const STATE_META = {
  QUEUED: { label: "En file d'attente", cls: "badge-info", pct: 22 },
  SCHEDULED: { label: "Démarrage VM GPU L4 Spot...", cls: "badge-warn", pct: 42 },
  RUNNING: { label: "Stylisation GPU en cours...", cls: "badge-info", pct: 70 },
  DELETION_IN_PROGRESS: { label: "Annulation en cours...", cls: "badge-warn", pct: 100 },
  CANCELLED: { label: "Annulé", cls: "badge-muted", pct: 100 },
  SUCCEEDED: { label: "Terminé", cls: "badge-ok", pct: 100 },
  FAILED: { label: "Échec", cls: "badge-err", pct: 100 },
};

const ACTIVE_STATES = new Set(["QUEUED", "SCHEDULED", "RUNNING"]);
const POLLING_STATES = new Set(["QUEUED", "SCHEDULED", "RUNNING", "DELETION_IN_PROGRESS"]);

const state = {
  apiUrl: "",
  token: "",
  universes: [], // [{ id, title, subtitle, accent, ready, filters: [...] }]
  filters: [], // flat list of ready filters across universes
  activeUniverseId: "",
  availableRegions: [],
  maxConcurrentGpus: 1,
  maxImages: 12,
  maxUploadMb: 15,
  selectedFilterByUniverse: {}, // { [universeId]: filterName }
  selectedMode: "controlnet_canny",
  queuesByUniverse: {}, // { [universeId]: [{ id, kind, name, previewUrl, file?, size?, width?, height?, sourceRef? }] }
  gallery: {
    universes: {}, // { [universeId]: { id, title, originals: [...], stats: {...} } }
    originals: [],
    active_jobs: [],
    stats: {},
  },
  galleryFilterByUniverse: {}, // { [universeId]: 'all' | 'retained' | 'level:<n>' }
  showHiddenByUniverse: {}, // { [universeId]: boolean }
  visibleItemsIndex: [], // ordered list of currently visible items in active universe (Lightbox)
  lightboxIdx: -1,
  preparingBanner: null,
  trackedJobs: new Map(), // jobId -> { specName, jobId, universeId, universeTitle, region, filterTitle, state, ... }
  openTechDetails: new Set(),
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
 * Helpers & Universe Accessors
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

function strengthWord(mode, strength) {
  const val = Number(strength);
  if (!Number.isFinite(val)) return "";
  if (mode === "controlnet_canny") {
    if (val <= 0.32) return "Très libre";
    if (val <= 0.44) return "Libre";
    if (val <= 0.56) return "Équilibré";
    return "Fidèle";
  }
  if (val <= 0.46) return "Doux";
  if (val <= 0.62) return "Moyen";
  return "Fort";
}

function variantBadgeText(v) {
  const lvl = v.short_level || v.level_label || "Filtre";
  const word = strengthWord(v.mode, v.strength);
  const st = v.strength !== null && v.strength !== undefined ? Number(v.strength).toFixed(2) : "?";
  return word ? `${lvl} • ${word} (${st})` : `${lvl} • ${st}`;
}

function variantMetaLine(v) {
  const parts = [];
  if (v.lora_scale) parts.push(`LoRA ${v.lora_scale}`);
  parts.push(modeShortLabel(v.mode));
  if (v.seed !== null && v.seed !== undefined) parts.push(`graine ${v.seed}`);
  return parts.join(" • ");
}

function getActiveUniverse() {
  return state.universes.find((u) => u.id === state.activeUniverseId) || state.universes[0] || null;
}

function getUniverseQueue(uid = state.activeUniverseId) {
  if (!uid) return [];
  if (!state.queuesByUniverse[uid]) state.queuesByUniverse[uid] = [];
  return state.queuesByUniverse[uid];
}

function getActiveGalleryFilter() {
  return state.galleryFilterByUniverse[state.activeUniverseId] || "all";
}

function setActiveGalleryFilter(val) {
  if (state.activeUniverseId) {
    state.galleryFilterByUniverse[state.activeUniverseId] = val;
  }
}

function getActiveShowHidden() {
  return Boolean(state.showHiddenByUniverse[state.activeUniverseId]);
}

function setActiveShowHidden(val) {
  if (state.activeUniverseId) {
    state.showHiddenByUniverse[state.activeUniverseId] = Boolean(val);
  }
}

function getUniverseGallery(uid = state.activeUniverseId) {
  const map = (state.gallery && state.gallery.universes) || {};
  if (uid && map[uid]) return map[uid];
  // Fallback compatibility if connected to an older API revision without universes map
  const fallbackOriginals = (state.gallery.originals || []).filter(
    (o) => !o.universe || o.universe === uid,
  );
  return {
    id: uid,
    originals: fallbackOriginals,
    stats: {
      originals_count: fallbackOriginals.length,
      visible_originals_count: fallbackOriginals.filter((o) => !o.hidden).length,
      variants_count: fallbackOriginals.reduce((a, o) => a + (o.variants || []).length, 0),
      visible_variants_count: fallbackOriginals.reduce(
        (a, o) => a + (o.hidden ? 0 : (o.variants || []).filter((v) => !v.hidden).length),
        0,
      ),
      retained_count: fallbackOriginals.filter(
        (o) => !o.hidden && (o.variants || []).filter((v) => !v.hidden).length === 1,
      ).length,
      hidden_total_count: fallbackOriginals.reduce(
        (a, o) => a + (o.hidden ? 1 : 0) + (o.variants || []).filter((v) => v.hidden).length,
        0,
      ),
    },
  };
}

function getSelectedFilter() {
  const uni = getActiveUniverse();
  if (!uni || !uni.filters || !uni.filters.length) return null;
  const chosenName = state.selectedFilterByUniverse[uni.id];
  return uni.filters.find((f) => f.name === chosenName) || uni.filters[0];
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
    const err = new Error(msg);
    err.status = resp.status;
    throw err;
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

function normalizeUniversesFromFiltersPayload(filtersData) {
  if (Array.isArray(filtersData.universes) && filtersData.universes.length) {
    return filtersData.universes;
  }
  const flat = filtersData.filters || [];
  return [
    {
      id: "amazonia",
      title: "Amazonia Tribal",
      subtitle: "Art tribal amazonien & art naïf brésilien",
      accent: "sky",
      ready: flat.length > 0,
      filters: flat,
    },
    {
      id: "dessins_animes",
      title: "Dessins animés",
      subtitle: "Style dessin animé & illustration — univers dédié au second filtre LoRA",
      accent: "amber",
      ready: false,
      filters: [],
    },
  ];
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
    state.universes = normalizeUniversesFromFiltersPayload(filtersData);
    state.availableRegions = filtersData.available_regions || [];
    state.maxConcurrentGpus = filtersData.max_concurrent_gpus || 1;
    state.maxImages = filtersData.max_images_per_job || 12;
    state.maxUploadMb = filtersData.max_upload_mb || 15;

    state.gallery = galleryData || { universes: {}, originals: [], active_jobs: [], stats: {} };

    const savedUni = localStorage.getItem(STORAGE_KEYS.universe) || "";
    const initialUni =
      state.universes.find((u) => u.id === savedUni)?.id ||
      (state.universes[0] ? state.universes[0].id : "amazonia");

    setConnectedUi(true);
    renderRegionOptions();
    syncActiveJobsFromGallery(state.gallery.active_jobs || []);
    selectUniverse(initialUni);
  } catch (err) {
    setConnectedUi(false);
    showAlert(`Impossible de joindre l'API : ${err.message}`, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "Se connecter";
  }
}

/* -------------------------------------------------------------------------
 * Universe Tabs Switcher (100% Watertight)
 * ------------------------------------------------------------------------- */
function renderUniverseTabs() {
  const nav = $("universe-tabs");
  if (!nav) return;
  nav.innerHTML = "";

  for (const uni of state.universes) {
    const isActive = uni.id === state.activeUniverseId;
    const gal = getUniverseGallery(uni.id);
    const visOrig = (gal.originals || []).filter((o) => !o.hidden).length;

    const btn = document.createElement("button");
    btn.type = "button";
    btn.role = "tab";
    btn.setAttribute("aria-selected", isActive ? "true" : "false");
    btn.className = `universe-tab${isActive ? " active" : ""}`;
    btn.dataset.universe = uni.id;

    const top = document.createElement("div");
    top.className = "universe-tab-top";

    const titleWrap = document.createElement("span");
    titleWrap.className = "universe-tab-title";
    const dot = document.createElement("span");
    dot.className = `universe-dot universe-dot-${uni.accent === "amber" ? "amber" : "sky"}`;
    titleWrap.append(dot, document.createTextNode(uni.title));

    const badge = document.createElement("span");
    if (!uni.ready && visOrig === 0) {
      badge.className = "badge badge-warn";
      badge.textContent = "En préparation";
    } else if (visOrig > 0) {
      badge.className = isActive ? "badge badge-accent" : "badge badge-muted";
      badge.textContent = `${visOrig} photo${visOrig > 1 ? "s" : ""}`;
    } else {
      badge.className = "badge badge-ok";
      badge.textContent = "Prêt";
    }

    top.append(titleWrap, badge);

    const sub = document.createElement("div");
    sub.className = "universe-tab-sub";
    sub.textContent = uni.subtitle || "";

    btn.append(top, sub);
    btn.addEventListener("click", () => selectUniverse(uni.id));
    nav.appendChild(btn);
  }
}

function selectUniverse(universeId) {
  if (!state.universes.some((u) => u.id === universeId)) return;
  state.activeUniverseId = universeId;
  localStorage.setItem(STORAGE_KEYS.universe, universeId);
  document.body.dataset.universe = universeId;

  closeLightbox();
  renderUniverseTabs();

  const uni = getActiveUniverse();
  if (!uni) return;

  $("apply-panel-title").textContent = `1. Filtrer des images — ${uni.title}`;
  $("gallery-title").textContent = `2. Galerie — ${uni.title}`;

  if (!uni.ready || !uni.filters || !uni.filters.length) {
    $("universe-coming-soon").classList.remove("hidden");
    $("apply-form-wrap").classList.add("hidden");
    $("apply-panel-sub").textContent =
      "Espace prêt — en attente des images sources et de l'entraînement du filtre LoRA";
    $("coming-soon-title").textContent = `Filtre « ${uni.title} » en préparation`;
    $("coming-soon-text").textContent =
      `Cet univers et sa galerie dédiée sont totalement séparés des autres styles. ` +
      `Dès que la banque d'images sera rassemblée et le filtre LoRA entraîné, ses niveaux apparaîtront automatiquement ici avec 4 propositions par photo.`;
  } else {
    $("universe-coming-soon").classList.add("hidden");
    $("apply-form-wrap").classList.remove("hidden");
    $("apply-panel-sub").textContent =
      "Dépose tes photos et choisis un niveau — 4 propositions sont générées automatiquement";
    renderFilters();
    const chosen = getSelectedFilter();
    if (chosen) {
      selectFilter(chosen.name);
    }
    updateQueueUi();
  }

  $("show-hidden-toggle").checked = getActiveShowHidden();
  renderActiveUniverseGallery();
}

/* -------------------------------------------------------------------------
 * Bloc 1 : Filter Selection, Expert Drawer & Per-Universe Queue
 * ------------------------------------------------------------------------- */
function renderRegionOptions() {
  const select = $("region-select");
  if (!select || !state.availableRegions.length) return;
  const previous = select.value;
  select.innerHTML = "";
  for (const reg of state.availableRegions) {
    const opt = document.createElement("option");
    opt.value = reg.id;
    opt.textContent = reg.label || reg.id;
    if (reg.is_default && !previous) {
      opt.selected = true;
    }
    select.appendChild(opt);
  }
  if (previous && state.availableRegions.some((r) => r.id === previous)) {
    select.value = previous;
  }
}

function renderFilters() {
  const container = $("filter-cards");
  container.innerHTML = "";
  const uni = getActiveUniverse();
  const uniFilters = (uni && uni.filters) || [];

  for (const f of uniFilters) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "filter-card";
    btn.dataset.filter = f.name;

    const top = document.createElement("div");
    top.className = "filter-card-top";
    const lvl = document.createElement("span");
    lvl.className = "filter-level";
    lvl.textContent = f.level_label || "Filtre";

    const propCount = f.proposals_count || 4;
    const propPill = document.createElement("span");
    propPill.className = "filter-proposals-pill";
    propPill.textContent = `${propCount} propositions`;
    top.append(lvl, propPill);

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
  const uni = getActiveUniverse();
  if (!uni) return;
  state.selectedFilterByUniverse[uni.id] = filterName;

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

  selectMode(f.default_mode || "controlnet_canny");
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
    ? "Niveaux de fidélité ControlNet (1 à 4 propositions)"
    : "Niveaux d'intensité Img2Img (1 à 4 propositions)";
  $("strengths-help").textContent = isControlNet
    ? "ControlNet : 0.25–0.35 = très libre et pictural, 0.55–0.65 = contours fidèles à la photo."
    : "Img2Img : 0.40 = proche de l'original, 0.78 = transformation plus forte.";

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
    throw new Error("Indique entre 1 et 4 valeurs numériques (ex: 0.30, 0.40, 0.50, 0.62).");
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
  const queue = getUniverseQueue();
  const maxBytes = state.maxUploadMb * 1024 * 1024;
  for (const file of Array.from(fileList)) {
    if (queue.length >= state.maxImages) {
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
    queue.push(entry);
  }
  updateQueueUi();
}

function addReusedOriginal(orig) {
  clearAlert();
  const queue = getUniverseQueue();
  if (queue.length >= state.maxImages) {
    showAlert(`Maximum ${state.maxImages} images par lot atteint.`, "warn");
    return;
  }
  const already = queue.some(
    (q) => q.kind === "reuse" && q.sourceRef && q.sourceRef.filename === orig.filename,
  );
  if (!already) {
    queue.push({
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
  const queue = getUniverseQueue();
  const idx = queue.findIndex((q) => q.id === id);
  if (idx >= 0) {
    if (queue[idx].kind === "local") {
      URL.revokeObjectURL(queue[idx].previewUrl);
    }
    queue.splice(idx, 1);
  }
  updateQueueUi();
}

function clearQueue(uid = state.activeUniverseId) {
  const queue = getUniverseQueue(uid);
  for (const item of queue) {
    if (item.kind === "local") URL.revokeObjectURL(item.previewUrl);
  }
  state.queuesByUniverse[uid] = [];
  if (uid === state.activeUniverseId) {
    updateQueueUi();
  }
}

function updateQueueUi() {
  const queue = getUniverseQueue();
  $("file-counter").textContent = `${queue.length} / ${state.maxImages} image(s)`;
  $("clear-files-btn").classList.toggle("hidden", queue.length === 0);

  const grid = $("preview-grid");
  grid.classList.toggle("hidden", queue.length === 0);
  grid.innerHTML = "";
  for (const item of queue) {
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
  const queue = getUniverseQueue();
  const btn = $("run-btn");
  const summary = $("launch-summary");
  if (!f || queue.length === 0 || state.isLaunching) {
    btn.disabled = true;
    if (!f) {
      summary.textContent = "Aucun filtre prêt dans cet univers.";
    } else if (queue.length === 0) {
      summary.textContent = "Ajoute une image ou clique sur « ↻ + de variantes » dans la galerie.";
    }
    return;
  }

  let countProposals = 0;
  try {
    countProposals = parseStrengthsField().length;
  } catch {
    countProposals = 0;
  }
  const totalOut = queue.length * Math.max(1, countProposals);
  summary.textContent =
    `${queue.length} photo(s) × ${countProposals || "?"} proposition(s) = ` +
    `${totalOut} image(s) — ${f.level_label} (${f.title}).`;
  btn.disabled = false;
}

/* -------------------------------------------------------------------------
 * Active GPU Jobs Stack (multi-jobs, quota awareness, cancel & region retry)
 * ------------------------------------------------------------------------- */
function severityToClasses(severity) {
  switch (severity) {
    case "ok":
      return { badge: "badge-ok", banner: "progress-banner-ok", fill: "progress-fill-ok" };
    case "warn":
      return { badge: "badge-warn", banner: "progress-banner-warn", fill: "progress-fill-warn" };
    case "err":
      return { badge: "badge-err", banner: "progress-banner-err", fill: "progress-fill-err" };
    case "muted":
      return { badge: "badge-muted", banner: "", fill: "" };
    default:
      return { badge: "badge-info", banner: "", fill: "" };
  }
}

function countActiveGpuJobs() {
  let count = 0;
  for (const job of state.trackedJobs.values()) {
    if (ACTIVE_STATES.has(job.state)) count += 1;
  }
  return count;
}

function updateGpuBusyNotice() {
  const el = $("gpu-busy-notice");
  if (!el) return;
  const activeCount = countActiveGpuJobs();
  if (activeCount >= state.maxConcurrentGpus) {
    const plural = activeCount > 1 ? "traitements GPU déjà actifs" : "traitement GPU déjà en cours";
    el.textContent =
      `Info quota (${state.maxConcurrentGpus} GPU L4 simultané) : ${activeCount} ${plural}. ` +
      "Tu peux quand même lancer un autre lot maintenant — il restera en file d'attente et démarrera automatiquement juste après.";
    el.classList.remove("hidden");
  } else {
    el.classList.add("hidden");
    el.textContent = "";
  }
}

function setPreparingBanner(banner) {
  state.preparingBanner = banner;
  renderActiveJobsStack();
}

function stopPolling() {
  if (state.pollTimer !== null) {
    clearInterval(state.pollTimer);
    state.pollTimer = null;
  }
}

function ensurePolling() {
  let hasPollable = false;
  for (const job of state.trackedJobs.values()) {
    if (POLLING_STATES.has(job.state)) {
      hasPollable = true;
      break;
    }
  }
  if (hasPollable && state.pollTimer === null) {
    state.pollTimer = setInterval(pollTrackedJobs, 8000);
  } else if (!hasPollable && state.pollTimer !== null) {
    stopPolling();
  }
}

function fallbackStatusInfo(job) {
  const meta = stateMeta(job.state);
  const sev =
    meta.cls === "badge-ok"
      ? "ok"
      : meta.cls === "badge-err"
        ? "err"
        : meta.cls === "badge-warn"
          ? "warn"
          : meta.cls === "badge-muted"
            ? "muted"
            : "info";
  return {
    code: String(job.state || "unknown").toLowerCase(),
    severity: sev,
    badge_label: meta.label,
    summary:
      job.state === "CANCELLED"
        ? "Ce lot a été annulé sur Cloud Batch."
        : "Suivi du traitement GPU L4 Spot...",
    hint: "",
    raw_detail: null,
    can_cancel: ACTIVE_STATES.has(job.state),
    can_retry: job.state === "FAILED",
    suggest_fallback_region: null,
  };
}

function buildProgressCard({
  badgeText,
  severity = "info",
  label,
  universeTitle = "",
  region = "",
  pct = 0,
  summary = "",
  hint = "",
  rawDetail = "",
  jobId = "",
  actions = [],
}) {
  const cls = severityToClasses(severity);
  const card = document.createElement("div");
  card.className = `card progress-banner ${cls.banner}`.trim();

  const head = document.createElement("div");
  head.className = "progress-head";

  const left = document.createElement("div");
  left.className = "row-gap";
  const badge = document.createElement("span");
  badge.className = `badge ${cls.badge}`;
  badge.textContent = badgeText;
  left.appendChild(badge);
  if (universeTitle) {
    const uniPill = document.createElement("span");
    uniPill.className = "region-pill";
    uniPill.textContent = universeTitle;
    left.appendChild(uniPill);
  }
  const strong = document.createElement("strong");
  strong.textContent = label;
  left.appendChild(strong);
  if (region) {
    const regPill = document.createElement("span");
    regPill.className = "region-pill";
    regPill.textContent = region;
    left.appendChild(regPill);
  }

  const right = document.createElement("div");
  right.className = "row-gap";
  if (pct) {
    const pctEl = document.createElement("span");
    pctEl.className = "hint";
    pctEl.textContent = `${Math.round(pct)}%`;
    right.appendChild(pctEl);
  }
  for (const act of actions) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `btn ${act.cls || "btn-ghost"} btn-xs`;
    btn.textContent = act.label;
    if (act.title) btn.title = act.title;
    btn.disabled = Boolean(act.disabled);
    btn.addEventListener("click", act.onClick);
    right.appendChild(btn);
  }

  head.append(left, right);
  card.appendChild(head);

  const track = document.createElement("div");
  track.className = "progress-track";
  const fill = document.createElement("div");
  fill.className = `progress-fill ${cls.fill}`.trim();
  fill.style.width = `${Math.max(4, Math.min(100, pct || 10))}%`;
  track.appendChild(fill);
  card.appendChild(track);

  if (summary) {
    const sumEl = document.createElement("div");
    sumEl.className = "progress-summary";
    sumEl.textContent = summary;
    card.appendChild(sumEl);
  }
  if (hint) {
    const hintEl = document.createElement("div");
    hintEl.className = "progress-hint";
    hintEl.textContent = hint;
    card.appendChild(hintEl);
  }
  if (rawDetail) {
    const det = document.createElement("details");
    det.className = "tech-detail";
    if (jobId && state.openTechDetails.has(jobId)) {
      det.open = true;
    }
    det.addEventListener("toggle", () => {
      if (!jobId) return;
      if (det.open) state.openTechDetails.add(jobId);
      else state.openTechDetails.delete(jobId);
    });
    const sum = document.createElement("summary");
    sum.textContent = "Détail technique Cloud Batch";
    const code = document.createElement("code");
    code.textContent = rawDetail;
    det.append(sum, code);
    card.appendChild(det);
  }

  return card;
}

function renderActiveJobsStack() {
  const stack = $("active-jobs-stack");
  if (!stack) return;
  stack.innerHTML = "";

  const jobs = [...state.trackedJobs.values()];
  const rank = (st) => {
    if (st === "RUNNING") return 0;
    if (st === "SCHEDULED") return 1;
    if (st === "QUEUED") return 2;
    if (st === "DELETION_IN_PROGRESS") return 3;
    if (st === "FAILED") return 4;
    return 5;
  };
  jobs.sort((a, b) => rank(a.state) - rank(b.state) || String(b.jobId).localeCompare(String(a.jobId)));

  if (state.preparingBanner) {
    const pb = state.preparingBanner;
    stack.appendChild(
      buildProgressCard({
        badgeText: pb.badgeText,
        severity: pb.severity || "info",
        universeTitle: pb.universeTitle || "",
        label: pb.label,
        pct: pb.pct,
        summary: pb.summary || "",
      }),
    );
  }

  for (const job of jobs) {
    const info = job.statusInfo || fallbackStatusInfo(job);
    const meta = stateMeta(job.state);
    const done = job.completedCount || 0;
    const expected = job.expectedCount || 0;

    let pct = meta.pct;
    if (job.state === "RUNNING" && expected > 0 && done > 0) {
      pct = 65 + (done / expected) * 32;
    } else if (info.code === "waiting_quota") {
      pct = 26;
    }

    let label = `${job.filterTitle || job.specName} — ${done}/${expected || "?"} photo(s) traitée(s)`;
    if (job.state === "SUCCEEDED") {
      label = `${job.filterTitle || job.specName} — ${done} photo(s) ajoutée(s) à la galerie !`;
    } else if (job.state === "CANCELLED") {
      label = `${job.filterTitle || job.specName} — lot annulé`;
    } else if (job.state === "FAILED") {
      label = `${job.filterTitle || job.specName} — traitement interrompu`;
    }

    const actions = [];
    const busy = Boolean(job.busyAction);

    if (info.suggest_fallback_region) {
      const targetReg = info.suggest_fallback_region;
      actions.push({
        label: job.busyAction === "retry" ? "Basculement..." : `Basculer sur ${targetReg}`,
        cls: "btn-warn",
        disabled: busy,
        title: `Annule l'attente actuelle et relance sans ré-upload sur ${targetReg}`,
        onClick: () => retryTrackedJob(job.jobId, targetReg),
      });
    } else if (info.can_retry) {
      actions.push({
        label: job.busyAction === "retry" ? "Relance..." : "Relancer",
        cls: "btn-ghost",
        disabled: busy,
        title: "Relancer ce lot sans ré-uploader les images",
        onClick: () => retryTrackedJob(job.jobId, job.region),
      });
    }

    if (info.can_cancel) {
      actions.push({
        label: job.busyAction === "cancel" ? "Annulation..." : "Annuler",
        cls: "btn-subtle",
        disabled: busy,
        title: "Annuler ce traitement Cloud Batch",
        onClick: () => cancelTrackedJob(job.jobId),
      });
    }

    if (!POLLING_STATES.has(job.state)) {
      actions.push({
        label: "Fermer",
        cls: "btn-ghost",
        onClick: () => {
          state.trackedJobs.delete(job.jobId);
          state.openTechDetails.delete(job.jobId);
          renderActiveJobsStack();
        },
      });
    }

    stack.appendChild(
      buildProgressCard({
        badgeText: info.badge_label || meta.label,
        severity: info.severity || "info",
        universeTitle: job.universeTitle || "",
        label,
        region: job.region || "",
        pct,
        summary: job.pollError ? `Reconnexion au suivi (${job.pollError})...` : info.summary || "",
        hint: job.pollError ? "" : info.hint || "",
        rawDetail: info.raw_detail || "",
        jobId: job.jobId,
        actions,
      }),
    );
  }

  const hasAny = Boolean(state.preparingBanner) || jobs.length > 0;
  stack.classList.toggle("hidden", !hasAny);
  updateGpuBusyNotice();
}

function trackJob({
  specName,
  jobId,
  universeId = "",
  universeTitle = "",
  region = "",
  filterTitle = "",
  state: jobState = "QUEUED",
  expectedCount = 0,
  statusInfo = null,
}) {
  const existing = state.trackedJobs.get(jobId);
  if (existing) {
    if (universeId) existing.universeId = universeId;
    if (universeTitle) existing.universeTitle = universeTitle;
    if (region) existing.region = region;
    if (filterTitle) existing.filterTitle = filterTitle;
    if (expectedCount) existing.expectedCount = expectedCount;
    if (statusInfo && !existing.statusInfo) existing.statusInfo = statusInfo;
  } else {
    state.trackedJobs.set(jobId, {
      specName,
      jobId,
      universeId,
      universeTitle,
      region,
      filterTitle: filterTitle || specName,
      state: jobState,
      completedCount: 0,
      expectedCount,
      statusInfo,
      pollError: null,
      busyAction: null,
    });
  }
  renderActiveJobsStack();
  ensurePolling();
}

function syncActiveJobsFromGallery(activeJobsList) {
  let addedNew = false;
  for (const active of activeJobsList || []) {
    if (!active || !active.job_id || !active.spec_name) continue;
    const isNew = !state.trackedJobs.has(active.job_id);
    trackJob({
      specName: active.spec_name,
      jobId: active.job_id,
      universeId: active.universe || "",
      universeTitle: active.universe_title || "",
      region: active.region || "",
      filterTitle: active.filter_title || active.spec_name,
      state: active.state || "QUEUED",
      statusInfo: active.status_info || null,
    });
    if (isNew) addedNew = true;
  }
  if (addedNew) {
    pollTrackedJobs();
  }
}

async function cancelTrackedJob(jobId) {
  const job = state.trackedJobs.get(jobId);
  if (!job) return;
  const ok = window.confirm(
    `Annuler le traitement « ${job.filterTitle || job.specName} » (${job.jobId}) ?`,
  );
  if (!ok) return;

  clearAlert();
  job.busyAction = "cancel";
  renderActiveJobsStack();
  try {
    const res = await apiFetch(
      `/api/jobs/${encodeURIComponent(job.specName)}/${encodeURIComponent(job.jobId)}/cancel`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ region: job.region || undefined }),
      },
    );
    job.state = res.state || "DELETION_IN_PROGRESS";
    job.statusInfo = fallbackStatusInfo(job);
    job.busyAction = null;
    renderActiveJobsStack();
    ensurePolling();
  } catch (err) {
    job.busyAction = null;
    showAlert(`Impossible d'annuler le job : ${err.message}`, "err");
    renderActiveJobsStack();
  }
}

async function retryTrackedJob(jobId, targetRegion) {
  const job = state.trackedJobs.get(jobId);
  if (!job) return;

  clearAlert();
  job.busyAction = "retry";
  renderActiveJobsStack();
  try {
    const res = await apiFetch(
      `/api/jobs/${encodeURIComponent(job.specName)}/${encodeURIComponent(job.jobId)}/retry`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          region: targetRegion || job.region || undefined,
          cancel_original: true,
        }),
      },
    );
    state.trackedJobs.delete(jobId);
    state.openTechDetails.delete(jobId);
    trackJob({
      specName: res.spec_name,
      jobId: res.job_id,
      universeId: res.universe || job.universeId,
      universeTitle: res.universe_title || job.universeTitle,
      region: res.region,
      filterTitle: res.filter_title || job.filterTitle,
      state: res.state || "QUEUED",
      expectedCount: res.input_count || job.expectedCount,
    });
    showAlert(
      `Lot relancé sur ${res.region} (${res.input_count} image(s) réutilisées sans ré-upload).`,
      "ok",
    );
    pollTrackedJobs();
  } catch (err) {
    job.busyAction = null;
    showAlert(`Impossible de relancer le lot : ${err.message}`, "err");
    renderActiveJobsStack();
  }
}

async function launchJob() {
  clearAlert();
  const uni = getActiveUniverse();
  const f = getSelectedFilter();
  const queue = getUniverseQueue();
  if (!uni || !f || !queue.length) return;

  let strengths;
  try {
    strengths = parseStrengthsField();
  } catch (err) {
    showAlert(err.message, "err");
    return;
  }

  const useRandomSeed = $("random-seed-toggle").checked;
  const effectiveSeed = useRandomSeed
    ? Math.floor(Math.random() * 2_000_000_000)
    : Number($("seed-input").value);

  state.isLaunching = true;
  updateLaunchSummary();

  const launchUniverseId = uni.id;
  const launchItems = [...queue];

  try {
    setPreparingBanner({
      badgeText: "Préparation",
      severity: "info",
      universeTitle: uni.title,
      label: `${f.level_label} (${f.title}) — préparation du lot sur GCS...`,
      pct: 6,
    });
    const created = await apiFetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filter: f.name }),
    });
    const jobId = created.job_id;
    const specName = created.spec_name;

    for (let i = 0; i < launchItems.length; i++) {
      const item = launchItems[i];
      const pct = 8 + ((i + 1) / launchItems.length) * 14;
      setPreparingBanner({
        badgeText: "Envoi",
        severity: "info",
        universeTitle: uni.title,
        label:
          item.kind === "reuse"
            ? `Copie GCS de l'originale (${i + 1}/${launchItems.length})...`
            : `Envoi des images (${i + 1}/${launchItems.length})...`,
        pct,
        summary: item.name,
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

    const regionSelect = $("region-select");
    const chosenRegion = regionSelect ? regionSelect.value : "";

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
      seed: effectiveSeed,
      lora_gcs_uri: $("checkpoint-select").value,
      gcp_region: chosenRegion || undefined,
    };

    setPreparingBanner({
      badgeText: "Lancement",
      severity: "info",
      universeTitle: uni.title,
      label:
        payload.auto_prompt && !payload.prompt_override
          ? "Analyse Gemini Vision & soumission Cloud Batch L4 Spot..."
          : "Soumission du job Cloud Batch L4 Spot...",
      pct: 24,
      summary: `${f.level_label} (${f.title}) • ${strengths.length} propositions${chosenRegion ? ` • ${chosenRegion}` : ""}`,
    });

    const submitted = await apiFetch(
      `/api/jobs/${encodeURIComponent(specName)}/${encodeURIComponent(jobId)}/submit`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    );

    const warnings = [];
    if (submitted.quota_warning) warnings.push(submitted.quota_warning);
    if (submitted.prompt_warnings && submitted.prompt_warnings.length) {
      warnings.push(`Avertissement auto-prompt : ${submitted.prompt_warnings.join(" | ")}`);
    }
    if (warnings.length) {
      showAlert(warnings.join(" — "), "warn");
    }

    clearQueue(launchUniverseId);
    setPreparingBanner(null);
    trackJob({
      specName,
      jobId,
      universeId: submitted.universe || launchUniverseId,
      universeTitle: submitted.universe_title || uni.title,
      region: submitted.region || chosenRegion,
      filterTitle: submitted.filter_title || `${f.level_label} — ${f.title}`,
      state: submitted.state || "QUEUED",
      expectedCount: submitted.input_count || 0,
    });
    pollTrackedJobs();
  } catch (err) {
    showAlert(`Échec du lancement : ${err.message}`, "err");
    setPreparingBanner(null);
  } finally {
    state.isLaunching = false;
    updateLaunchSummary();
  }
}

async function pollTrackedJobs() {
  const toPoll = [...state.trackedJobs.values()].filter((j) => POLLING_STATES.has(j.state));
  if (!toPoll.length) {
    stopPolling();
    return;
  }

  let shouldRefreshGallery = false;
  await Promise.all(
    toPoll.map(async (job) => {
      try {
        const regQ = job.region ? `?region=${encodeURIComponent(job.region)}` : "";
        const data = await apiFetch(
          `/api/jobs/${encodeURIComponent(job.specName)}/${encodeURIComponent(job.jobId)}${regQ}`,
        );
        const prevState = job.state;
        const done = data.completed_count || 0;
        const expected = (data.config && data.config.expected_count) || job.expectedCount || 0;

        if (done > job.completedCount || (data.state === "SUCCEEDED" && prevState !== "SUCCEEDED")) {
          shouldRefreshGallery = true;
        }
        job.completedCount = done;
        job.expectedCount = expected;
        job.state = data.state || job.state;
        job.region = data.region || job.region;
        job.universeId = data.universe || job.universeId;
        job.universeTitle = data.universe_title || job.universeTitle;
        job.filterTitle = data.filter_title || job.filterTitle;
        job.statusInfo = data.status_info || fallbackStatusInfo(job);
        job.pollError = null;
      } catch (err) {
        if (err && err.status === 404 && job.state === "DELETION_IN_PROGRESS") {
          job.state = "CANCELLED";
          job.statusInfo = fallbackStatusInfo(job);
          job.pollError = null;
        } else {
          job.pollError = err.message || "Erreur réseau";
        }
      }
    }),
  );

  renderActiveJobsStack();
  ensurePolling();
  if (shouldRefreshGallery) {
    await refreshGallery(false);
  }
}

/* -------------------------------------------------------------------------
 * Bloc 2 : Watertight Per-Universe Elimination Gallery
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
    universes: {},
    originals: [],
    active_jobs: [],
    stats: {},
  };
  renderUniverseTabs();
  syncActiveJobsFromGallery(state.gallery.active_jobs || []);
  renderActiveUniverseGallery();
}

function getDistinctLevelsForActiveUniverse(originals) {
  const levelMap = new Map();
  const uni = getActiveUniverse();
  for (const f of (uni && uni.filters) || []) {
    levelMap.set(Number(f.level), f.level_label || `Niveau ${f.level}`);
  }
  for (const orig of originals) {
    for (const v of orig.variants || []) {
      const lv = Number(v.level);
      if (!levelMap.has(lv)) {
        levelMap.set(lv, v.level_label || `Niveau ${lv}`);
      }
    }
  }
  return [...levelMap.entries()].sort((a, b) => a[0] - b[0]);
}

function renderGalleryPills(originals, retainedCount) {
  const wrap = $("filter-pills");
  wrap.innerHTML = "";
  const activeFilter = getActiveGalleryFilter();
  const levels = getDistinctLevelsForActiveUniverse(originals);

  const pills = [{ id: "all", label: "Toutes" }];
  if (levels.length > 1) {
    for (const [lv, label] of levels) {
      pills.push({ id: `level:${lv}`, label });
    }
  }
  pills.push({
    id: "retained",
    label: retainedCount > 0 ? `✓ Retenues (${retainedCount})` : "✓ Retenues",
  });

  // Ensure current filter is valid for this universe
  if (!pills.some((p) => p.id === activeFilter)) {
    setActiveGalleryFilter("all");
  }
  const current = getActiveGalleryFilter();

  for (const p of pills) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `pill${current === p.id ? " active" : ""}`;
    btn.dataset.gfilter = p.id;
    btn.textContent = p.label;
    btn.addEventListener("click", () => {
      setActiveGalleryFilter(p.id);
      renderActiveUniverseGallery();
    });
    wrap.appendChild(btn);
  }
}

function variantMatchesActiveFilter(v, showHidden, gFilter) {
  if (!showHidden && v.hidden) return false;
  if (gFilter.startsWith("level:")) {
    const targetLevel = Number(gFilter.slice("level:".length));
    return Number(v.level) === targetLevel;
  }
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
    canKeepOnly: false,
    originalObj: orig,
    variantObj: null,
  };
}

function buildItemDescriptorFromVariant(orig, v, visibleSiblingCount) {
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
    canKeepOnly: !orig.hidden && !v.hidden && visibleSiblingCount > 1,
    isSoleSurvivor: !orig.hidden && !v.hidden && visibleSiblingCount === 1,
    originalObj: orig,
    variantObj: v,
  };
}

function renderActiveUniverseGallery() {
  const uni = getActiveUniverse();
  const gal = getUniverseGallery();
  const allOriginals = gal.originals || [];
  const stats = gal.stats || {};
  const showHidden = getActiveShowHidden();

  const visOrig = allOriginals.filter((o) => !o.hidden).length;
  const visVars = allOriginals.reduce(
    (acc, o) => acc + (o.hidden ? 0 : (o.variants || []).filter((v) => !v.hidden).length),
    0,
  );
  const retainedCount = allOriginals.filter(
    (o) => !o.hidden && (o.variants || []).filter((v) => !v.hidden).length === 1,
  ).length;
  const hiddenTotal = stats.hidden_total_count || 0;

  const statParts = [`${visOrig} photo(s)`, `${visVars} proposition(s) visible(s)`];
  if (retainedCount > 0) statParts.push(`${retainedCount} retenue(s)`);
  $("gallery-stats").textContent = statParts.join(" • ");
  $("show-hidden-label").textContent = `Masquées (${hiddenTotal})`;

  const toolbar = $("gallery-toolbar");
  toolbar.classList.toggle("hidden", allOriginals.length === 0);
  renderGalleryPills(allOriginals, retainedCount);

  const gFilter = getActiveGalleryFilter();
  const container = $("gallery-container");
  container.innerHTML = "";
  state.visibleItemsIndex = [];

  const visibleOriginals = allOriginals.filter((o) => showHidden || !o.hidden);
  if (!visibleOriginals.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    if (allOriginals.length > 0) {
      empty.textContent =
        "Toutes les photos de cette galerie sont masquées. Coche « Masquées » pour les réafficher.";
    } else if (uni && !uni.ready) {
      empty.textContent =
        `La galerie « ${uni.title} » est prête et totalement séparée d'Amazonia Tribal. ` +
        "Tes futures images filtrées dans cet univers apparaîtront ici.";
    } else {
      empty.textContent =
        "Aucune image dans cette galerie pour le moment. Dépose une photo ci-dessus pour générer 4 propositions !";
    }
    container.appendChild(empty);
    updateDownloadZipButton();
    return;
  }

  let renderedGroups = 0;
  for (const orig of visibleOriginals) {
    const nonHiddenVariants = (orig.variants || []).filter((v) => !v.hidden);
    const isRetained = !orig.hidden && nonHiddenVariants.length === 1;
    if (gFilter === "retained" && !isRetained) {
      continue;
    }

    const variants = (orig.variants || []).filter((v) =>
      variantMatchesActiveFilter(v, showHidden, gFilter),
    );
    if (gFilter.startsWith("level:") && variants.length === 0) {
      continue;
    }

    renderedGroups += 1;
    const groupEl = document.createElement("article");
    groupEl.className = [
      "orig-group",
      isRetained ? "is-retained" : "",
      orig.hidden ? "is-hidden" : "",
    ]
      .filter(Boolean)
      .join(" ");

    // Group Header
    const head = document.createElement("div");
    head.className = "orig-group-head";

    const titleWrap = document.createElement("div");
    titleWrap.className = "orig-group-title";
    const strong = document.createElement("strong");
    strong.textContent = orig.filename;

    const statusBadge = document.createElement("span");
    if (isRetained) {
      statusBadge.className = "badge badge-ok";
      statusBadge.textContent = "✓ 1 retenue";
    } else if (nonHiddenVariants.length > 1) {
      statusBadge.className = "badge badge-muted";
      statusBadge.textContent = `${nonHiddenVariants.length} en lice`;
    } else {
      statusBadge.className = "badge badge-muted";
      statusBadge.textContent = "0 visible";
    }
    titleWrap.append(strong, statusBadge);

    const actions = document.createElement("div");
    actions.className = "row-gap";

    if (uni && uni.ready) {
      const reuseBtn = document.createElement("button");
      reuseBtn.type = "button";
      reuseBtn.className = "btn btn-ghost btn-xs";
      reuseBtn.textContent = "↻ + de variantes";
      reuseBtn.title = "Générer 4 nouvelles propositions pour cette photo";
      reuseBtn.addEventListener("click", () => addReusedOriginal(orig));
      actions.appendChild(reuseBtn);
    }

    const activeVariantsForZip = variants.filter((v) => !v.hidden);
    if (activeVariantsForZip.length > 0) {
      const zipBtn = document.createElement("button");
      zipBtn.type = "button";
      zipBtn.className = "btn btn-ghost btn-xs";
      zipBtn.textContent =
        activeVariantsForZip.length === 1 ? "ZIP (1)" : `ZIP (${activeVariantsForZip.length})`;
      zipBtn.title = "Télécharger les variantes visibles de cette photo";
      const zipItems = activeVariantsForZip.map((v) =>
        buildItemDescriptorFromVariant(orig, v, nonHiddenVariants.length),
      );
      const uniSlug = (uni && uni.id) || "filtre";
      zipBtn.addEventListener("click", () =>
        downloadItemsAsZip(
          zipItems,
          `${orig.filename.replace(/\.[^.]+$/, "")}_${uniSlug}.zip`,
          zipBtn,
        ),
      );
      actions.appendChild(zipBtn);
    }

    const hideOrigBtn = document.createElement("button");
    hideOrigBtn.type = "button";
    hideOrigBtn.className = "btn btn-subtle btn-xs";
    hideOrigBtn.textContent = orig.hidden ? "Réafficher photo" : "Masquer photo";
    hideOrigBtn.addEventListener("click", () => toggleVisibility([orig.id], !orig.hidden));
    actions.appendChild(hideOrigBtn);

    head.append(titleWrap, actions);

    // Tiles Grid (Originale + Variants)
    const grid = document.createElement("div");
    grid.className = "tiles-grid";

    const origDesc = buildItemDescriptorFromOriginal(orig);
    const origIdx = state.visibleItemsIndex.push(origDesc) - 1;
    grid.appendChild(buildGalleryTile(origDesc, origIdx));

    for (const v of variants) {
      const desc = buildItemDescriptorFromVariant(orig, v, nonHiddenVariants.length);
      const idx = state.visibleItemsIndex.push(desc) - 1;
      grid.appendChild(buildGalleryTile(desc, idx));
    }

    groupEl.append(head, grid);
    container.appendChild(groupEl);
  }

  if (renderedGroups === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent =
      gFilter === "retained"
        ? "Aucune photo n'a encore été réduite à 1 seule version retenue. Masque les propositions qui ne te plaisent pas ou clique sur « ✓ Garder »."
        : "Aucune image ne correspond à ce filtre.";
    container.appendChild(empty);
  }

  updateDownloadZipButton();
}

function buildGalleryTile(item, visibleIdx) {
  const tile = document.createElement("div");
  tile.className = [
    "tile",
    item.kind === "original" ? "tile-original" : "",
    item.isSoleSurvivor ? "tile-retained" : "",
    item.hidden ? "tile-hidden" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const top = document.createElement("div");
  top.className = "tile-top";

  const badge = document.createElement("span");
  badge.className = `badge ${item.badgeCls}`;
  badge.textContent = item.badge;
  top.appendChild(badge);

  if (item.isSoleSurvivor) {
    const picked = document.createElement("span");
    picked.className = "badge badge-ok";
    picked.textContent = "✓ Retenue";
    top.appendChild(picked);
  }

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
  meta.textContent = item.sub;
  meta.title = item.sub;

  const actions = document.createElement("div");
  actions.className = "tile-actions";

  const leftBtns = document.createElement("div");
  leftBtns.className = "row-gap";

  const dl = document.createElement("a");
  dl.href = item.downloadUrl;
  dl.download = item.downloadFilename;
  dl.className = item.kind === "original" ? "btn btn-ghost btn-xs" : "btn btn-primary btn-xs";
  dl.textContent = "Télécharger";
  leftBtns.appendChild(dl);

  if (item.canKeepOnly && item.variantObj) {
    const keepBtn = document.createElement("button");
    keepBtn.type = "button";
    keepBtn.className = "btn btn-ok btn-xs";
    keepBtn.textContent = "✓ Garder";
    keepBtn.title = "Masquer toutes les autres propositions de cette photo (réversible)";
    keepBtn.addEventListener("click", () => keepOnlyVariant(item.originalObj, item.variantObj));
    leftBtns.appendChild(keepBtn);
  }
  actions.appendChild(leftBtns);

  if (item.canHide && item.kind === "variant") {
    const hideBtn = document.createElement("button");
    hideBtn.type = "button";
    hideBtn.className = "btn btn-subtle btn-xs";
    hideBtn.textContent = item.hidden ? "Réafficher" : "Masquer";
    hideBtn.addEventListener("click", () => toggleVisibility([item.id], !item.hidden));
    actions.appendChild(hideBtn);
  }

  tile.append(top, imgWrap, meta, actions);
  return tile;
}

function getDownloadableVisibleVariants() {
  return state.visibleItemsIndex.filter((it) => it.kind === "variant" && !it.hidden);
}

function updateDownloadZipButton() {
  const btn = $("download-zip-btn");
  const items = getDownloadableVisibleVariants();
  btn.disabled = items.length === 0;
  if (!items.length) {
    btn.textContent = "Tout télécharger (.zip)";
    return;
  }
  const gFilter = getActiveGalleryFilter();
  if (gFilter === "retained") {
    btn.textContent = `Télécharger retenues (${items.length}) .zip`;
  } else {
    btn.textContent = `Tout télécharger (${items.length}) .zip`;
  }
}

async function toggleVisibility(itemIds, hidden, { stayOnId = null } = {}) {
  clearAlert();
  const wasLightboxOpen = !$("lightbox").classList.contains("hidden");
  const prevIdx = state.lightboxIdx;
  const openId =
    stayOnId ||
    (wasLightboxOpen && state.visibleItemsIndex[prevIdx]
      ? state.visibleItemsIndex[prevIdx].id
      : null);

  try {
    await apiFetch("/api/gallery/visibility", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids: itemIds, hidden }),
    });
    await refreshGallery(false);

    if (wasLightboxOpen) {
      const sameIdx = openId ? state.visibleItemsIndex.findIndex((it) => it.id === openId) : -1;
      if (sameIdx >= 0) {
        openLightbox(sameIdx);
      } else if (state.visibleItemsIndex.length > 0) {
        // Smart auto-advance when eliminating an image in fullscreen Lightbox
        const nextIdx = Math.min(Math.max(0, prevIdx), state.visibleItemsIndex.length - 1);
        openLightbox(nextIdx);
      } else {
        closeLightbox();
      }
    }
  } catch (err) {
    showAlert(`Impossible de modifier la visibilité : ${err.message}`, "err");
  }
}

async function keepOnlyVariant(orig, chosenVariant) {
  const others = (orig.variants || [])
    .filter((v) => !v.hidden && v.id !== chosenVariant.id)
    .map((v) => v.id);
  if (!others.length) return;
  await toggleVisibility(others, true, { stayOnId: chosenVariant.id });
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
    updateDownloadZipButton();
  }
}

/* -------------------------------------------------------------------------
 * Fullscreen Lightbox with Fast Culling (← / → / Masquer / Garder)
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

  const keepBtn = $("lightbox-keep-btn");
  keepBtn.classList.toggle("hidden", !item.canKeepOnly);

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
    state.trackedJobs.clear();
    state.openTechDetails.clear();
    state.preparingBanner = null;
    renderActiveJobsStack();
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
  $("clear-files-btn").addEventListener("click", () => clearQueue());

  // Expert Drawer Controls
  for (const btn of document.querySelectorAll(".mode-btn")) {
    btn.addEventListener("click", () => selectMode(btn.dataset.mode));
  }
  $("lora-scale-input").addEventListener("input", () => {
    $("lora-scale-val").textContent = Number($("lora-scale-input").value).toFixed(2);
  });
  $("strengths-input").addEventListener("input", updateLaunchSummary);

  $("preset-default-btn").addEventListener("click", () => {
    const f = getSelectedFilter();
    const defs = f && f.defaults ? f.defaults[state.selectedMode] : null;
    const list = (defs && defs.strengths) || [0.3, 0.4, 0.5, 0.62];
    $("strengths-input").value = list.map((v) => Number(v).toFixed(2)).join(", ");
    updateLaunchSummary();
  });
  $("preset-pair-btn").addEventListener("click", () => {
    const f = getSelectedFilter();
    const defs = f && f.defaults ? f.defaults[state.selectedMode] : null;
    const list = (defs && defs.strengths) || [0.3, 0.4, 0.5, 0.62];
    const pair = list.length >= 3 ? [list[1], list[list.length - 2]] : list.slice(0, 2);
    $("strengths-input").value = pair.map((v) => Number(v).toFixed(2)).join(", ");
    updateLaunchSummary();
  });
  $("preset-single-btn").addEventListener("click", () => {
    const f = getSelectedFilter();
    const defs = f && f.defaults ? f.defaults[state.selectedMode] : null;
    const list = (defs && defs.strengths) || [0.3, 0.4, 0.5, 0.62];
    const mid = list[Math.floor(list.length / 2)] ?? 0.45;
    $("strengths-input").value = Number(mid).toFixed(2);
    updateLaunchSummary();
  });
  $("random-seed-toggle").addEventListener("change", (ev) => {
    $("seed-input").disabled = ev.target.checked;
  });
  $("run-btn").addEventListener("click", launchJob);

  // Gallery Toolbar
  $("show-hidden-toggle").addEventListener("change", (ev) => {
    setActiveShowHidden(ev.target.checked);
    renderActiveUniverseGallery();
  });
  $("refresh-gallery-btn").addEventListener("click", () => refreshGallery(true));
  $("download-zip-btn").addEventListener("click", () => {
    const items = getDownloadableVisibleVariants();
    if (!items.length) return;
    const uni = getActiveUniverse();
    const slug = (uni && uni.id) || "studio";
    const suffix = getActiveGalleryFilter() === "retained" ? "retenues" : "galerie";
    downloadItemsAsZip(items, `lora_factory_${slug}_${suffix}_${items.length}.zip`, $("download-zip-btn"));
  });

  // Lightbox
  $("lightbox-prev").addEventListener("click", () => stepLightbox(-1));
  $("lightbox-next").addEventListener("click", () => stepLightbox(1));
  $("lightbox-close").addEventListener("click", closeLightbox);
  $("lightbox-keep-btn").addEventListener("click", () => {
    const item = state.visibleItemsIndex[state.lightboxIdx];
    if (item && item.canKeepOnly && item.variantObj) {
      keepOnlyVariant(item.originalObj, item.variantObj);
    }
  });
  $("lightbox-hide-btn").addEventListener("click", () => {
    const item = state.visibleItemsIndex[state.lightboxIdx];
    if (item && item.canHide) toggleVisibility([item.id], !item.hidden);
  });
  $("lightbox").addEventListener("click", (ev) => {
    if (ev.target === $("lightbox")) closeLightbox();
  });
  document.addEventListener("keydown", (ev) => {
    if ($("lightbox").classList.contains("hidden")) return;
    if (ev.key === "Escape") closeLightbox();
    else if (ev.key === "ArrowLeft") stepLightbox(-1);
    else if (ev.key === "ArrowRight") stepLightbox(1);
    else if (ev.key === "Delete" || ev.key === "Backspace" || ev.key.toLowerCase() === "m") {
      const activeTag = (document.activeElement && document.activeElement.tagName) || "";
      if (activeTag === "INPUT" || activeTag === "TEXTAREA") return;
      ev.preventDefault();
      const item = state.visibleItemsIndex[state.lightboxIdx];
      if (item && item.canHide) toggleVisibility([item.id], !item.hidden);
    }
  });

  if (savedUrl && savedToken) {
    connectAndLoad(savedUrl, savedToken);
  }
}

document.addEventListener("DOMContentLoaded", init);

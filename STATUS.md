# STATUS — lora-factory v2

Feuille de route vivante et journal des décisions techniques du dépôt `lora-factory` (v2, reparti de zéro).

## Avancement des jalons

| Jalon | Intitulé | Statut | Porte `verify_gate.py` |
| :--- | :--- | :--- | :--- |
| **Jalon 0** | Socle `uv`, Git `main`, Gouvernance `.agents/`, Contrats Pydantic v2 & Audit GCP/Quotas | **TERMINE** | VERT |
| **Jalon 1** | Extraction multi-échelle Vertex AI (`box_2d`) + Bucketing Pillow + Planche `audit_report.html` + `blacklist` | **TERMINE** | VERT |
| **Jalon 2** | Smart Tagging différentiel (`style_filter` / `concept_pack`) + Anti-fuite statistique + Export dataset | **TERMINE** | VERT |
| **Jalon 3** | Cloud Build `ostris/ai-toolkit` (Artifact Registry) + Cloud Batch L4 Spot + GCS Fuse + Smoke test 50 steps | A FAIRE | - |

---

## Diagnostic Environnement & GCP (Jalon 0 — 2026-11-28)

### Machine locale (`amazonia-vm`)
- **Hôte** : `amazonia-vm.europe-west9-b.c.amazonia-sim.internal` (2 vCPU, 3,8 Go RAM, disque `/` 29 Go dont 22 Go libres).
- **Outillage** : Python `3.12.3`, `uv 0.13.9` (`~/.local/bin/uv`), Git `2.43.0`, authentification SSH GitHub opérationnelle (`git@github.com:antoineacquaviva/lora-factory.git`).
- **Contrainte matérielle confirmée** : zéro `docker build` PyTorch/CUDA local — tout build passera par Google Cloud Build.

### Projet GCP (`amazonia-sim`) & Services
- **Auth ADC** : OK via compte de service GCE `769540335158-compute@developer.gserviceaccount.com` (scope `cloud-platform`), zéro clé API en dur.
- **APIs activées** : `aiplatform.googleapis.com` (activée lors du Jalon 0), `storage.googleapis.com`, `artifactregistry.googleapis.com`, `batch.googleapis.com`, `cloudbuild.googleapis.com`, `compute.googleapis.com`.
- **Cloud Storage** : OK (`gs://amazonia-sim-runs` en `EUROPE-WEST9`, plus buckets Cloud Build).
- **Artifact Registry** : OK (dépôt existant `sim-workers` en `europe-west9` ; dépôt dédié `lora-factory` à créer en `europe-west4` au Jalon 3 pour co-localiser avec les jobs GPU).
- **Cloud Build & Cloud Batch** : OK.

### Vertex AI Vision/Text (`google-genai`, `vertexai=True`, ADC)
- **Constat critique** : `gemini-2.5-flash` a atteint sa date officielle de retrait Vertex AI (2026-10-20) et retourne `404 NOT_FOUND` sur toutes les régions (`europe-west9`, `europe-west4`, `europe-west1`, `global`, `us-central1`).
- **Modèles Flash GA vérifiés en direct sur `amazonia-sim`** (endpoint `location="global"`) :
  - `gemini-3.5-flash` (GA) -> **OK** (retenu par défaut dans `schemas.py` et `specs/example_style.yaml`, surchageable dans chaque YAML).
  - `gemini-3.5-flash-lite` (GA) -> **OK**.
  - `gemini-3.8-flash` (GA) -> **OK**.

### Quotas GPU & Disponibilité `g2-standard-8` (1x NVIDIA L4)

| Région | `PREEMPTIBLE_NVIDIA_L4_GPUS` | `NVIDIA_L4_GPUS` | `CPUS` | Zones `g2-standard-8` disponibles | Verdict |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`europe-west4`** (Pays-Bas) | `0 / 1` (1 libre) | `0 / 1` | `0 / 200` | **3 zones** (`a`, `b`, `c`) | **RETENUE (primaire)** |
| `europe-west1` (Belgique) | `0 / 1` (1 libre) | `0 / 1` | `0 / 200` | 2 zones (`b`, `c`) | Secours |
| `europe-west9` (Paris) | `0 / 1` (1 libre) | `0 / 1` | `1 / 100` | **0 zone** (`g2-standard-8` absent) | Disqualifiée pour L4 |

> **Alerte quota globale identifiée pour le Jalon 3** : le quota projet global **`GPUS_ALL_REGIONS`** est actuellement à **`0 / 0`**. Même si `PREEMPTIBLE_NVIDIA_L4_GPUS = 1` dans `europe-west4`, GCP bloque tout démarrage de VM GPU tant que `GPUS_ALL_REGIONS == 0`. Action à effectuer dans GCP Console (**IAM & Admin > Quotas**) avant le smoke test GPU du Jalon 3 : demander l'augmentation de `GPUS_ALL_REGIONS` de `0` à `1` (ou `4`).

---

## Journal des décisions techniques

- **2026-11-28 (Jalon 0 — Décision #1 : Région GPU `europe-west4`)** : `europe-west9` ne propose aucune zone équipée de machines `g2-standard-8` (NVIDIA L4). `europe-west4` est sélectionnée automatiquement comme région GPU principale (3 zones L4 `a/b/c`, quota Spot L4 `1`, 200 vCPUs, meilleure liquidité Spot en Europe), avec `europe-west1` (2 zones `b/c`) en secours.
- **2026-11-28 (Jalon 0 — Décision #2 : Modèle Vertex AI par défaut `gemini-3.5-flash` @ `global`)** : suite à la vérification empirique en direct, `gemini-2.5-flash` est retiré sur Vertex AI (404). `gemini-3.5-flash` (GA, `location="global"`) est adopté par défaut pour `extract` et `caption`, tout en restant 100 % configurable dans chaque spec YAML. `scripts/check_gcp.py` sonde d'abord `gemini-2.5-flash` puis valide automatiquement les successeurs GA.
- **2026-11-28 (Jalon 0 — Décision #3 : Garde-fous FinOps dans Pydantic v2 + `verify_gate.py`)** : `TrainingConfig` verrouille par typage strict `provisioning_model="SPOT"`, `machine_type="g2-standard-8"`, `accelerator_type="nvidia-l4"`, `accelerator_count=1`, `max_run_duration_seconds <= 14400`, `sdxl_dtype="bf16"` et `flux_dtype="fp8"`. `scripts/verify_gate.py` vérifie de manière déterministe hors ligne (< 5 s) : gouvernance, frontmatter YAML strictement quoté dans `.agents/`, validation des specs, absence de serveur web/clé API/`docker build` local, `ruff` et `pytest`.
- **2026-11-28 (Jalon 0 — Décision #4 : Auth Git SSH)** : la VM dispose déjà d'une clé SSH `~/.ssh/id_ed25519` authentifiée sur GitHub (`antoineacquaviva`). Le remote `origin` est configuré en SSH (`git@github.com:antoineacquaviva/lora-factory.git`).
- **2026-11-28 (Jalon 1 — Décision #5 : Pipeline `extract` + `geometry` + `audit` 100 % sans serveur)** :
  - `src/lora_factory/vertex.py` centralise le client `google.genai.Client(vertexai=True, ...)` via ADC uniquement et normalise les images EXIF/RGB (max 1536 px) avant envoi à Vertex AI.
  - `src/lora_factory/geometry.py` implémente localement en Pillow pur : sélection du ratio de bucketing en espace log-symétrique, ajustement de boîte sans déformation (expansion centrée prioritaire puis contraction bordure), dédoublonnage NMS par IoU (incluant exclusion des détections quasi plein-cadre quand `keep_full_image=True`), équilibrage strict `full_image_ratio` (avec tolérance IEEE-754 `+1e-9`) et option `neutral_background` sans dépendance lourde (composite alpha natif ou flood-fill connecté aux bords + feathering gaussien).
  - `src/lora_factory/audit.py` génère un unique fichier statique autonome `audit_report.html` (zéro serveur web, zéro CDN) avec overlays SVG vectoriels `viewBox="0 0 1000 1000"`, miniatures JPEG base64 mises en cache disque (`.audit_thumbs/`) pour une régénération après modification de `audit.blacklist` en **~2 ms** (vérifié en direct : 156,9 ms au premier rendu, 1,9 ms en re-audit avec blacklist), et générateur YAML client-side prêt à copier.
  - Smoke test live Vertex AI (`gemini-3.5-flash` @ `global`) validé sur illustration multi-sujets : détection précise `house` (`1:1`), `pine tree` (`2:3`) et filtrage `min_resolution` sur `sun` (`243x243 < 256`).
- **2026-11-28 (Jalon 2 — Décision #6 : Smart Tagging différentiel, anti-fuite statistique & export `ai-toolkit`)** :
  - `src/lora_factory/caption.py` implémente le tagging différentiel via Vertex AI (`google-genai` `vertexai=True`, sortie JSON structurée) : en `style_filter`, interdiction explicite du style/médium/trait/palette + filtrage déterministe des `forbidden_terms` par frontières de mots (`\b`) ; en `concept_pack`, description explicite du style/décor/lumière pour isoler le concept dans `trigger_word`. Préfixage systématique par `trigger_word` et injection programmée des marqueurs d'échelle (`full shot` vs `detail crop, close-up`).
  - L'audit anti-fuite statistique calcule la fréquence documentaire de chaque tag sur le corpus actif (hors `trigger_word` et tags d'échelle protégés) et signale/purge (si `auto_purge_leaks: true`) tout token récurrent (`document_count >= 2` et fréquence `> leak_frequency_threshold`, défaut 35 %), évitant les faux positifs sur petits datasets. Rapport persisté dans `caption_audit.json` et affiché dans `audit_report.html` (KPI + tableau fréquentiel).
  - `src/lora_factory/dataset.py` + commande `lora-factory export` reconstruisent proprement `runs/<filtre>/dataset/` (paires strictes 1-pour-1 `<crop_id>.png` + `<crop_id>.txt` + `dataset_summary.json` hors dossier images) en supprimant physiquement les crops blacklistés avant synchronisation GCS.
  - Smoke test live E2E (`extract` -> `caption` -> `export` -> `audit`) sur 2 planches (6 crops actifs) via `gemini-3.5-flash` @ `global` : 6 paires `.png`/`.txt` exportées, fuite organique `'geometric shapes'` détectée à `4/6 = 66,7 % > 35 %` et purgée automatiquement, planche `audit_report.html` générée (113 Ko).

# STATUS — lora-factory v2

Feuille de route vivante et journal des décisions techniques du dépôt `lora-factory` (v2, reparti de zéro).

## Avancement des jalons

| Jalon | Intitulé | Statut | Porte `verify_gate.py` |
| :--- | :--- | :--- | :--- |
| **Jalon 0** | Socle `uv`, Git `main`, Gouvernance `.agents/`, Contrats Pydantic v2 & Audit GCP/Quotas | **TERMINE** | VERT |
| **Jalon 1** | Extraction multi-échelle Vertex AI (`box_2d`) + Bucketing Pillow + Planche `audit_report.html` + `blacklist` | **TERMINE** | VERT |
| **Jalon 2** | Smart Tagging différentiel (`style_filter` / `concept_pack`) + Anti-fuite statistique + Export dataset | **TERMINE** | VERT |
| **Jalon 3** | Cloud Build `ostris/ai-toolkit` (Artifact Registry) + Cloud Batch L4 Spot + GCS Fuse + Smoke test 50 steps | **TERMINE** | VERT |
| **Jalon 4** | Studio Web statique GitHub Pages (`docs/`) + Mini-API Cloud Run CPU scale-to-zero (`web_api/`) -> Cloud Batch L4 Spot | **TERMINE** | VERT |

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

> **Mise à jour quota global (2026-11-28 08:17 UTC)** : `GPUS_ALL_REGIONS` est désormais à **`1`** (`0 / 1` libre) sur `amazonia-sim`, validé par `scripts/check_gcp.py` et par le smoke test GPU Cloud Batch L4 Spot ci-dessous.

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
- **2026-11-28 (Jalon 3 — Décision #7 : Worker `ostris/ai-toolkit` via Cloud Build, GCS Fuse & Cloud Batch L4 Spot)** :
  - `docker/Dockerfile` + `docker/entrypoint.py` + `docker/cloudbuild.yaml` construisent exclusivement à distance sur Google Cloud Build (`E2_HIGHCPU_8`, zéro build local — disque `amazonia-vm` inchangé à 23 % / 22 Go libres) une image CUDA `12.6.3` + PyTorch `2.9.1+cu126` + `ostris/ai-toolkit` pinné au commit `89680b0e84a6aa0540d44b93025056b128369e54` (mode headless sans `gradio`/`fastapi`/`uvicorn`/`torchcodec`, vérification d'imports PyTorch/Diffusers/Transformers/PEFT/Quanto/BitsAndBytes intégrée au build).
  - Image construite et poussée avec succès en 751,5 s (build `5a17c20e-8c3a-41fe-8e7a-c554851a0742`) vers Artifact Registry co-localisé en `europe-west4` : `europe-west4-docker.pkg.dev/amazonia-sim/lora-factory/ai-toolkit-worker:latest` (`sha256:6aa60e1cb1d39f59a2b24db3e9648c79bcc61a05f0d84a6d48f1e4047a5d0a92`).
  - `src/lora_factory/train.py` + commandes `lora-factory build-worker` et `lora-factory train` génèrent des configs `ai-toolkit` déterministes pour **SDXL 1.0 (`bf16`, `is_xl: true`, `ddpm`)** et **Flux.1 [dev] (`fp8` via `quantize: true` + `qtype: qfloat8`, `flowmatch`, `train_text_encoder: false`)**, synchronisent dataset + configs via `gcloud storage rsync` (zéro `.zip`, zéro SSH), montent le bucket via **GCS Fuse** (`/mnt/gcs`), et imposent par assertions dures `g2-standard-8` + `1x nvidia-l4` + `SPOT` + `installGpuDrivers: true` + `maxRunDuration <= 14400s` + mode `--smoke-test` (50 steps, `maxRunDuration <= 1800s`).
  - Smoke test live GCS `rsync` + contrôle pré-vol quota vérifié (objets dataset + YAML + `batch_job.json` uploadés et vérifiés dans `gs://amazonia-sim-runs`, puis nettoyés). Seul le lancement effectif du job Cloud Batch GPU 50 steps reste en attente de l'augmentation du quota projet `GPUS_ALL_REGIONS` de `0` à `>= 1`.
- **2026-11-28 (Jalon 3 — Décision #8 : Validation live Cloud Batch L4 Spot 50 steps & durcissements COS)** :
  - 3 invariants production découverts et corrigés en conditions réelles sur `batch-cos-stable` (COS 121, driver NVIDIA `580.196.07` / CUDA `13.0`) :
    1. Montage **GCS Fuse** déplacé de `/mnt/gcs` vers **`/mnt/disks/gcs`** (seul préfixe inscriptible sous COS, `/mnt` étant en lecture seule).
    2. Déclaration explicite de `container.entrypoint: "python"` et `commands: ["/app/entrypoint.py", ...]` (Cloud Batch contourne l'`ENTRYPOINT` Dockerfile si `entrypoint` est omis).
    3. Conservation de `av`/`librosa`/`mutagen` requis à l'import par `toolkit/config_modules.py` + auto-test build-time sur `ExtensionJob` et `SDTrainer` + cache `--cache-from` dans `docker/cloudbuild.yaml` -> nouvelle image validée `europe-west4-docker.pkg.dev/amazonia-sim/lora-factory/ai-toolkit-worker:latest` (`sha256:ff03d82c3ff7e5dfe20972d4f7c475ca93366d60e92ba51cb2fb633346fea46f`, 554,8 s, disque `amazonia-vm` inchangé à 23 %).
  - **Smoke test live E2E 50 steps `SUCCEEDED`** (`lf-smoke-smoke-l4-v2-20261128-085350`, `europe-west4`, `g2-standard-8`, 1× NVIDIA L4 22 Go VRAM, `SPOT` strict, `maxRunDuration=1800s`, exécution conteneur **246,05 s**, 1,45 s/it sur SDXL `bf16` rank=16) :
    - Poids LoRA `.safetensors` écrits directement via GCS Fuse : `gs://amazonia-sim-runs/lora-factory/smoke_l4_v2/lf-smoke-smoke-l4-v2-20261128-085350/output/smoke_l4_v2_sdxl/smoke_l4_v2_sdxl.safetensors` (**85,44 Mo**).
    - 4 images témoins générées (2 baseline `step 0` + 2 entraînées `step 50`) dans `.../output/smoke_l4_v2_sdxl/samples/`.
    - VM Spot détruite automatiquement à la fin du job (zéro GPU persistant).
- **2026-11-28 (Jalon 4 — Décision #9 : Studio Web GitHub Pages + Mini-API Cloud Run CPU scale-to-zero)** :
  - `docs/` (`index.html`, `style.css`, `app.js`, `.nojekyll`) + `.github/workflows/pages.yml` fournissent une interface web statique ultra-basique (zéro dépendance CDN, zéro framework) hébergeable sur **GitHub Pages** (`https://antoineacquaviva.github.io/lora-factory/`).
  - Permet de charger des images (glisser-déposer, jusqu'à 12 images / 15 Mo chacune), de sélectionner les filtres entraînés (**Niveau 1 : `amazonia_tribal`** et **Niveau 2 : `amazonia_tribal_graphic`**, auto-découverts depuis GCS avec leurs checkpoints `.safetensors`), de choisir le mode (`ControlNet Canny` ou `img2img`), d'ajuster les réglages (`lora_scale`, niveaux `strengths`, description auto Vertex AI Gemini Vision ou prompt manuel, `steps`, `guidance_scale`, `control_guidance_end`, seuils Canny, `negative_prompt`, `seed`), de suivre l'avancement en direct et de télécharger chaque PNG ou tout le lot en `.zip` (assemblage STORE ZIP côté navigateur).
  - `web_api/` (`app.py`, `gcp_client.py`, `Dockerfile`, `cloudbuild.yaml`, `.gcloudignore`) + `scripts/deploy_web_api.py` déploient via **Cloud Build** (zéro build local) un orchestrateur **pure-WSGI (`gunicorn`)** sur **Google Cloud Run CPU** (`europe-west4`, 1 vCPU / 512 MiB, `min-instances=0` -> 0 €/mois au repos, URL `https://lora-factory-api-zdlxre7soq-ez.a.run.app`), sans aucun import Flask/FastAPI/Uvicorn/Starlette/`http.server`.
  - Sécurité & FinOps : CORS verrouillé sur `https://antoineacquaviva.github.io`, authentification applicative par jeton Bearer (`APP_ACCESS_TOKEN`, jamais committé), liens médias signés HMAC-SHA256 expirables (bucket GCS 100 % privé), et inférence GPU exécutée exclusivement via **Cloud Batch L4 `SPOT` strict** (`g2-standard-8`, `1x nvidia-l4`, GCS Fuse `/mnt/disks/gcs`, `maxRunDuration <= 3600s`).
  - `src/lora_factory/worker_apply.py` prend désormais en charge `canny_low_threshold` / `canny_high_threshold` configurables et persiste `apply_summary.json` de façon incrémentale après chaque image.
  - Validation live E2E sur Cloud Run vérifiée (7/7 checks via `X-Serverless-Authorization`) : `/api/health`, CORS preflight, rejet 401 non authentifié, découverte live des 2 filtres (`amazonia_tribal` et `amazonia_tribal_graphic`, 5 checkpoints chacun), historique des 4 jobs `lf-apply-*` existants et téléchargement PNG (2,2 Mo) via URL signée HMAC. Seule l'activation 1-shot `allUsers` -> `roles/run.invoker` reste à exécuter par le propriétaire du projet (`run.services.setIamPolicy` absent du SA Compute par défaut).
- **2026-11-29 (Jalon 4b — Décision #10 : Galerie persistante unifiée, miniatures à la volée, réutilisation & masquage non destructif)** :
  - Ajout sur Cloud Run (`web_api/app.py`, `web_api/gcp_client.py`) de `GET /api/gallery` (agrégation parallèle de tous les `apply_summary.json` GCS regroupés par image originale + détection des jobs Batch actifs), `POST /api/gallery/visibility` (masquage/réaffichage non destructif persisté dans `gs://amazonia-sim-runs/lora-factory/_studio/hidden.json`), `POST /api/jobs/<spec>/<job_id>/reuse` (copie serveur-à-serveur GCS sans ré-upload), et génération de miniatures JPEG (`?thumb=480`, cache privé 24 h) + noms de fichiers sans collision (`?dl_name=...`) sur `GET /api/media`.
  - Refonte de `docs/` en 2 blocs simples : (1) bloc pliable *Appliquer un filtre* acceptant glisser-déposer + réutilisation directe d'originales de la galerie, et (2) *Ma Galerie* persistante (vues *Par originale* / *Grille*, filtres `Tout`/`Niveau 1`/`Niveau 2`/`Originales`/`Filtrées`, masquage/réaffichage, téléchargement direct 1 clic sur chaque originale/filtrée, ZIP par photo / sélection / global, et Lightbox plein écran avec navigation `←`/`→`).
- **2026-11-29 (Jalon 4c — Décision #11 : Suivi multi-jobs, diagnostic quota/Spot lisible, annulation & basculement `europe-west1`)** :
  - `web_api/gcp_client.py` + `web_api/app.py` (v2.2.0) : ajout de `batch_delete_job`, découverte/suivi multi-régions (`europe-west4` primaire + `europe-west1` secours avec image Artifact Registry co-localisée), traduction structurée (`status_info`) des événements Cloud Batch `OPERATIONAL_INFO` (`CODE_GCE_ZONE_RESOURCE_POOL_EXHAUSTED`, `QUOTA_EXCEEDED`, préemption Spot) tenant compte du quota global projet (`1` GPU L4 simultané), et nouveaux endpoints `POST /api/jobs/<spec>/<job_id>/cancel` et `POST /api/jobs/<spec>/<job_id>/retry` (copie serveur-à-serveur GCS des inputs + prompts Gemini préservés, zéro ré-upload).
  - `docs/` (`index.html`, `style.css`, `app.js`) : pile multi-jobs affichant simultanément tous les traitements actifs/récents sans écraser un job en cours, alerte informative quota 1 GPU dans le formulaire, sélecteur de région GPU en réglages avancés, détail technique Cloud Batch repliable, et actions 1 clic **Annuler**, **Relancer** et **Basculer sur europe-west1**.
  - `scripts/deploy_web_api.py` : préservation automatique du `APP_ACCESS_TOKEN` Cloud Run existant lors des redéploiements (rotation uniquement sur `--rotate-token`).
- **2026-11-30 (Jalon 4d — Décision #12 : Studio multi-univers étanches, 4 propositions par défaut & tri par élimination)** :
  - `web_api/app.py` (v2.3.0) + `src/lora_factory/apply.py` + `src/lora_factory/worker_apply.py` : introduction du registre déclaratif `STUDIO_UNIVERSES` (**Amazonia Tribal** + **Dessins animés**), passage à **4 propositions par défaut** par niveau (`[0.25, 0.35, 0.45, 0.55]` en N1 et `[0.30, 0.40, 0.50, 0.62]` en N2/futurs filtres), suffixe de prompt ControlNet spécifique par univers (évite d'injecter `painted folk artwork` sur les futurs styles comme `Dessins animés`), et cloisonnement strict des galeries par univers (`GET /api/gallery?universe=...`, clés `original:<universe>:<filename>` rétro-compatibles avec les anciens masquages Amazonia).
  - `docs/` (`index.html`, `style.css`, `app.js`) : onglets d'univers visuellement distincts (**Amazonia Tribal** bleu / **Dessins animés** ambre, prêt à s'activer dès l'entraînement du 2ᵉ LoRA), formulaire épuré (dépôt + choix du niveau + tiroir *Réglages experts* replié avec graine aléatoire par défaut), et galerie centrée sur le tri par élimination (boutons 1 clic `✓ Garder` / `Masquer` / `Télécharger`, compteur `✓ 1 retenue`, filtre `✓ Retenues`, avance automatique en Lightbox plein écran lors du masquage avec raccourcis `Suppr`/`M`, et ZIP des variantes visibles de l'univers actif).
  - Validation live Cloud Run v2.3.0 vérifiée : 2 univers exposés (`amazonia` prêt avec 4 propositions × 2 niveaux et les **13 originales / 72 images filtrées** existantes intégrées ; `dessins_animes` étanche à 0/0 en préparation) + miniature JPEG live `200 OK`.

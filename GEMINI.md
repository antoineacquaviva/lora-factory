# lora-factory v2 — Boussole d'architecture & contrat d'autonomie

Ce dépôt implémente **lora-factory v2**, un pipeline CLI déclaratif en Python sur Google Cloud qui transforme un dossier d'images brutes et une spécification YAML (`specs/<nom_filtre>.yaml`) en un filtre LoRA intelligent (`.safetensors` pour **SDXL 1.0** et/ou **Flux.1 [dev]**). Ce dépôt repart intégralement de zéro, sans aucun héritage de la v1.

## 1. Architecture du pipeline déclaratif

```text
specs/<filtre>.yaml + images brutes
   │
   ├── 1. extract   Vertex AI (Gemini Flash GA via google-genai, ADC) -> box_2d [0..1000]
   │                -> filtrage local Pillow (min_res, dédoublonnage IoU, bucketing,
   │                   option fond neutre, équilibre vues complètes + sous-crops)
   │
   ├── 2. caption   Smart Tagging différentiel (style_filter vs concept_pack)
   │                -> audit fréquentiel des tokens + purge/alerte anti-fuite (> seuil)
   │
   ├── 3. audit     Planche HTML statique autonome (audit_report.html)
   │                -> boîtes sur originaux, crops, tags, stats, support blacklist YAML (1s)
   │
   └── 4. train     Sync GCS -> montage natif GCS Fuse -> Google Cloud Batch
                    -> g2-standard-8 (1x L4 24 Go VRAM, 32 Go RAM) en SPOT strict
                    -> coupe-circuit maxRunDuration -> ostris/ai-toolkit (SDXL bf16 / Flux fp8)
```

### Arborescence cible

- `src/lora_factory/schemas.py` : contrats Pydantic v2 (specs YAML, boîtes `box_2d`, manifestes, garde-fous FinOps).
- `src/lora_factory/cli.py` : interface CLI Typer (`validate`, `extract`, `caption`, `audit`, `train`).
- `specs/` : fichiers de spécification déclaratifs (`specs/<nom_filtre>.yaml`).
- `scripts/verify_gate.py` : portail de validation déterministe (< 5 s CPU, zéro réseau).
- `scripts/check_gcp.py` : diagnostic GCP (ADC Vertex AI, APIs, stockage, quotas L4 Spot multi-régions).
- `.agents/rules/` : règles ciblées (`gcp-finops.md`, `vision-tagging.md`, `trainer-batch.md`).
- `.agents/workflows/` : workflows réutilisables (`/jalon-suivant`, `/nouveau-filtre`).
- `STATUS.md` : feuille de route vivante (Jalons 0 à 3) et journal des décisions techniques.

## 2. Invariants & Interdits absolus

1. **Zéro serveur web / zéro Flask** : l'audit est un fichier HTML 100 % statique autonome (`audit_report.html`). Aucun import `flask`, `fastapi`, `uvicorn` ou `http.server`.
2. **Zéro clé API payante en dur** : tout appel Gemini passe exclusivement par `google-genai` en mode `vertexai=True` avec authentification **ADC** (compte de service GCE / `gcloud auth application-default`).
3. **Zéro GPU hors Google Cloud Batch Spot** : entraînement exclusivement sur **Cloud Batch**, machine `g2-standard-8` (1x NVIDIA L4), provisionnement **`SPOT` strict** et coupe-circuit `maxRunDuration` obligatoire (plafond dur 4 h).
4. **Zéro `docker build` lourd en local** : cette VM (`amazonia-vm`, disque 29 Go / 3,8 Go RAM) ne doit jamais construire d'image CUDA/PyTorch localement. Construction distante obligatoire via **Google Cloud Build** (`gcloud builds submit`) vers **Artifact Registry**.
5. **Zéro archive `.zip` ou transfert SSH pour les datasets GPU** : synchronisation directe vers **Google Cloud Storage** et montage natif **GCS Fuse** dans le job Cloud Batch.
6. **Zéro héritage v1** : aucune dépendance ni compatibilité descendante avec l'ancien dépôt.
7. **Zéro média lourd dans Git** : `runs/`, `data/`, `*.safetensors`, checkpoints et images brutes restent hors contrôle de version.

## 3. Contrat d'autonomie & Qualité

- L'agent est l'unique copilote technique sur ce dépôt : il décide librement du découpage interne et des bibliothèques utilitaires, tant que les invariants ci-dessus sont respectés.
- **Porte de validation obligatoire** : aucun jalon n'est déclaré terminé tant que `uv run python scripts/verify_gate.py` n'est pas 100 % vert.
- **Mise à jour systématique de `STATUS.md`** : à la fin de chaque jalon, mettre à jour l'avancement, les résultats vérifiés et le journal des décisions techniques.
- **Environnement Python** : utiliser exclusivement `uv` (Python 3.12), `ruff` pour le lint/formatage et `pytest` pour les tests unitaires déterministes.

---
trigger: "model_decision"
description: "Regles entrainement GPU Cloud Batch L4 Spot, GCS Fuse, Cloud Build et ai-toolkit"
---

# Regles Entrainement GPU Cloud Batch et ai-toolkit

1. **Image Docker du worker**
   - Basee sur `ostris/ai-toolkit` (pin de commit ou tag reproductible).
   - Construite exclusivement via `gcloud builds submit` vers Artifact Registry (jamais de `docker build` local).
   - Inclure le support **SDXL 1.0** (`bf16`) et **Flux.1 [dev]** (`fp8`), ainsi que la generation d'images temoins (`sample_every`, `sample_prompts`).

2. **Specification du job Google Cloud Batch**
   - Machine fixe: `g2-standard-8` (1x NVIDIA L4 24 Go VRAM, 32 Go RAM).
   - Provisionnement obligatoire: `SPOT` (aucun fallback silencieux vers `STANDARD`).
   - Coupe-circuit obligatoire: `maxRunDuration` issu de `training.max_run_duration_seconds` (plafonne a 14400 s).
   - Stockage: montage natif **GCS Fuse** sous `/mnt/disks/gcs` (chemin inscriptible requis sur Container-Optimized OS de Cloud Batch, `/mnt` etant en lecture seule) contenant le dataset exporte et le dossier de sortie des checkpoints/samples (`.safetensors` + images temoins).
   - Runnable container: toujours declarer explicitement `entrypoint: "python"` et `commands: ["/app/entrypoint.py", ...]` (Cloud Batch contourne l'`ENTRYPOINT` Dockerfile si `entrypoint` est omis).

3. **Configuration `ai-toolkit` generee**
   - Generer un fichier YAML `ai-toolkit` deterministe par cible (`sdxl` en `bf16`, `flux` en `fp8`) a partir de `FilterSpec`.
   - Injecter le `trigger_word`, le chemin GCS Fuse du dataset, la graine (`seed`), les hyperparametres LoRA (`lora_rank`, `lora_alpha`, `steps`, `learning_rate`) et les prompts temoins.
   - Conserver un mode smoke test (ex. 50 steps) pour valider le pipeline complet a cout minimal avant tout run long.

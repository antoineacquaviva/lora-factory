---
description: "Guide la creation et execution complete d'un filtre LoRA declaratif"
---

# Workflow /nouveau-filtre

Guide de bout en bout pour creer, auditer et entrainer un nouveau filtre LoRA:

1. **Creer la specification YAML**
   - Partir de `specs/example_style.yaml` pour creer `specs/<nom_filtre>.yaml`.
   - Choisir le mode (`style_filter` pour capturer un style graphique, `concept_pack` pour isoler un objet/personnage/concept).
   - Definir un `trigger_word` unique, le dossier d'images brutes (`raw_images_dir`), les cibles (`sdxl` et/ou `flux`) et les `sample_prompts`.
   - Valider la spec: `uv run lora-factory validate specs/<nom_filtre>.yaml`.

2. **Extraction multi-echelle (`extract`)**
   - Lancer `uv run lora-factory extract specs/<nom_filtre>.yaml`.
   - Verifier le nombre de vues completes et de sous-crops retenus apres filtrage resolution/IoU/bucketing.

3. **Smart Tagging differentiel et anti-fuite (`caption`)**
   - Lancer `uv run lora-factory caption specs/<nom_filtre>.yaml`.
   - Controler le rapport de frequence des tokens et les termes purges au-dessus de `leak_frequency_threshold`.

4. **Audit statique et affinage rapide (`audit`)**
   - Lancer `uv run lora-factory audit specs/<nom_filtre>.yaml`.
   - Ouvrir le fichier autonome `runs/<nom_filtre>/audit_report.html`.
   - Si certains crops doivent etre exclus, ajouter leurs identifiants dans `audit.blacklist` du YAML puis relancer `uv run lora-factory audit specs/<nom_filtre>.yaml` (regeneration en ~1 s).

5. **Entrainement GPU ephemere (`train`)**
   - Verifier la sante GCP et les quotas L4 Spot: `uv run python scripts/check_gcp.py`.
   - Lancer `uv run lora-factory train specs/<nom_filtre>.yaml` (sync GCS + job Cloud Batch `g2-standard-8` L4 `SPOT` + montage GCS Fuse + `ai-toolkit`).
   - Recuperer les poids `.safetensors` et images temoins depuis le bucket GCS configure.

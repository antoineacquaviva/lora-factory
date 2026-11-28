---
trigger: "always_on"
description: "Garde-fous FinOps GCP, ADC Vertex AI, Cloud Build distant et GPU Spot"
---

# Regles FinOps GCP et Securite Environnement

1. **Authentification Vertex AI via ADC uniquement**
   - Toujours instancier `google.genai.Client(vertexai=True, project=..., location=...)`.
   - Ne jamais ecrire de cle API en dur ni recourir a `vertexai=False`.
   - Ne jamais committer de fichier de credentials JSON ou `.env`.

2. **Discipline GPU et Cloud Batch Spot**
   - Aucun GPU persistant (VM Compute Engine GPU allumee ou Vertex Workbench GPU) n'est autorise.
   - Tout job d'entrainement doit utiliser Google Cloud Batch avec `provisioning_model == "SPOT"`, `machine_type == "g2-standard-8"`, `1x nvidia-l4`, et un coupe-circuit `maxRunDuration` borne (<= 14400 s).
   - Toujours privilegier la region L4 Spot selectionnee par `scripts/check_gcp.py` (documentee dans `STATUS.md`).

3. **Protection du disque local (`amazonia-vm`)**
   - Le disque local de la VM fait 29 Go et la RAM 3,8 Go.
   - Interdiction absolue de lancer un `docker build` PyTorch/CUDA en local.
   - Toute image Docker d'entrainement doit etre construite a distance via `gcloud builds submit` et stockee dans Artifact Registry.

4. **Transfert de donnees GPU**
   - Synchroniser les datasets vers Google Cloud Storage (`gcloud storage rsync`) et monter le bucket en lecture/ecriture via **GCS Fuse** dans le job Cloud Batch.
   - Aucune archive `.zip` ni copie `scp`/SSH vers une VM GPU.

5. **Validation CPU rapide**
   - `uv run python scripts/verify_gate.py` doit rester 100 % hors ligne, deterministe et s'executer en moins de 5 secondes sur CPU.

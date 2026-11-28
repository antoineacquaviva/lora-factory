---
trigger: "model_decision"
description: "Regles extraction multi-echelle Gemini Vision, smart tagging differentiel et anti-fuite"
---

# Regles Vision, Extraction Multi-Echelle et Smart Tagging

1. **Extraction multi-echelle (`extract`)**
   - Utiliser Gemini Flash GA sur Vertex AI (`gemini-3.5-flash` @ `global`, successeur actif apres le retrait Vertex AI de `gemini-2.5-flash` le 2026-10-20; configurable via YAML) avec `google-genai` (`vertexai=True`, ADC) et sortie structuree JSON.
   - Respecter la convention Gemini des coordonnees `box_2d`: `[ymin, xmin, ymax, xmax]` normalisees dans `[0, 1000]`.
   - Appliquer localement avec `Pillow`:
     - filtrage par resolution minimale (`min_resolution`);
     - dedoublonnage geometrique par IoU (`iou_dedup_threshold`);
     - recadrage propre vers le ratio de bucketing le plus proche (`bucket_ratios`);
     - option de detourage sur fond neutre uniquement si `neutral_background: true` dans la spec;
     - conservation maitrisee des vues completes et des sous-crops (`keep_full_image`, `full_image_ratio`).

2. **Smart Tagging differentiel (`caption`)**
   - Mode `style_filter`: interdiction stricte de decrire le style graphique, le medium, le trait, le grain ou la palette dominante (absorbes par `trigger_word`). Ne taguer que le sujet concret, la composition, l'eclairage factuel si neutre et l'echelle (`full shot` vs `detail crop, close-up`).
   - Mode `concept_pack`: logique inverse — decrire explicitement le style, le medium, le cadrage et le decor afin d'isoler le concept cible dans `trigger_word`.
   - Prefixer systematiquement chaque caption finale par `trigger_word`.

3. **Anti-fuite statistique**
   - Calculer la frequence documentaire de chaque token/tag sur tout le corpus retenu (hors `trigger_word` et tags d'echelle autorises).
   - Signaler et purger (si `auto_purge_leaks: true`) tout token descriptif parasite depassant `leak_frequency_threshold` (defaut 35 %), susceptible de siphonner le `trigger_word`.
   - Exporter un rapport statistique exploitable par `audit_report.html`.

4. **Planche d'audit statique (`audit`)**
   - Generer un unique fichier `audit_report.html` autonome (zero serveur web, zero Flask, zero dependance CDN critique).
   - Afficher les boites `box_2d` tracees sur les originaux, les crops retenus, les captions, les alertes anti-fuite et l'identifiant de chaque crop pour ajout direct dans `audit.blacklist` du YAML (re-generation en <= 1 s).

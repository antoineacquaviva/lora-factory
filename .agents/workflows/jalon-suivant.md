---
description: "Reprend STATUS.md, execute le prochain jalon et valide via verify_gate.py"
---

# Workflow /jalon-suivant

Executer les etapes suivantes dans l'ordre, de maniere autonome:

1. **Lire le contexte du projet**
   - Lire `GEMINI.md` et `STATUS.md`.
   - Identifier le prochain jalon dont le statut n'est pas encore `TERMINE`.
   - Lire les regles concernees dans `.agents/rules/` (`gcp-finops.md`, `vision-tagging.md`, `trainer-batch.md`).

2. **Executer le jalon identifie**
   - Concevoir et implementer le code dans `src/lora_factory/` en respectant strictement les contrats `schemas.py` et les invariants de `GEMINI.md`.
   - Ecrire des tests unitaires deterministes (avec mocks pour Vertex AI / GCP afin que `pytest` reste 100 % hors ligne et < 5 s).
   - Si le jalon implique une verification cloud reelle (ex. smoke test Vertex AI, Cloud Build ou Cloud Batch L4 Spot 50 steps), l'executer avec les garde-fous FinOps (`SPOT`, `maxRunDuration`, region optimale).

3. **Valider la porte qualite**
   - Lancer `uv run python scripts/verify_gate.py`.
   - Corriger toute erreur de lint, typage, schema, test ou garde-fou jusqu'a obtenir un resultat 100 % vert en moins de 5 secondes.

4. **Cloturer le jalon**
   - Mettre a jour `STATUS.md` (statut du jalon, livrables verifies, metriques et journal des decisions techniques).
   - Verifier `git status` et `git diff --stat`, puis preparer ou effectuer un commit propre decrivant le jalon accompli.

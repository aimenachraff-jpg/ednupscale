---
tags:
  - journal
projet: ednupscale
---

# Journal — ednupscale

## 2026-12-14

- Phase 0 : squelette du dépôt, `configs/config.yaml` (profil `gpu_16_24gb` provisoire), `kaggle/phase0_hardware.py`, notebook mince, vault Obsidian dans le dépôt.
- Vérifications locales sans installation : `pytest` 19/19, `scripts/sanity_phase0.py` PASS, notebook JSON valide.
- Dépôt privé créé et poussé : `aimenachraff-jpg/ednupscale`, commit `ff31688`.
- Amendement D016 : paquets CPU légers autorisés en local ; datasets, images et poids restent sur Kaggle. Rien à installer aujourd'hui (numpy, PIL, cv2, skimage, pytest, torch CPU déjà présents).
- Phases 1–7 codées : collecte Pexels, split, dégradations second ordre, dataset, modèles A/B, entraînement, évaluation, inférence tuilée, CLI `enhance.py`.
- Vérifications réelles : `pytest` 65 passed ; smoke A (12.21 dB) et B (11.08 dB) sur images synthétiques 96 px, 12 pas, CPU ; évaluation et `enhance.py` exécutés sur les checkpoints smoke.
- Bugs trouvés et corrigés : config du checkpoint à la place de la config courante, `cv2.INTER_BILINEAR`, section `degradation` passée au pipeline.
- Kernel matériel poussé via l'API Kaggle (`aymencharafedn/ednupscale-phase0-hw`), en file GPU.
- En attente : rapport matériel, collecte du dataset, entraînement réel.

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
- En attente : sortie matérielle Kaggle + approbation avant Phase 1.

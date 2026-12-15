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
- 2026-12-14 : dataset réel = miroir Kaggle Pexels 110k. `pool: all` : entraînement direct sur le montage, aucune copie ; split avec 300 images de validation fixes. Mode `per_category` conservé (sous-ensemble filtré de 375/classe).
- Ajout `--attach` (métadonnées seules) pour la provenance du benchmark ; surcharge des chemins par `EDN_*` ; décodage JPEG 1/2–1/4 pour les grosses photos.
- Flux complet simulé en local sur un faux montage (24 photos) : split, métadonnées, 2 pas d'entraînement, évaluation, benchmark. 76 tests passent.
- Dataset de code privé `ednupscale-code` créé. Kernel A v1 poussé puis v2 (correctifs mémoire) bloqué par la limite de 2 sessions GPU.
- Publication préparée : `scripts/publish_kaggle.py` (dataset benchmark public + modèle Kaggle public, garde-fous anti-smoke), vérifiée en dry-run.
- 2026-12-15 : rapport matériel reçu (2 × Tesla T4 14,56 Gio, 4 CPU logiques, torch 2.11/cu130, `/kaggle/temp` = 0 Gio). Profil `gpu_15gb_t4`, un seul GPU. Chemins d'écriture déplacés vers `/kaggle/working` ; `GradScaler` compatible torch 2.11 ; sonde d'écriture au démarrage du kernel.
- 2026-12-15 : les kernels v3/v4 échouaient en 2 s car `/kaggle/input` est monté sous `input/datasets/<owner>/<slug>` et après le démarrage du script → recherche BFS + attente.
- 2026-12-15 : run v5 : préparation parfaite (109 971 images, train 109 671 / val 300, grille 2048×512, 300 lignes de métadonnées) puis **figeage** après `device: cuda`, tué à 12 h. Cause : lectures aléatoires sur le montage. Correctifs : pool local de ~12k originaux dans `/tmp` (copie d'octets), préflight 5 échantillons, heartbeat, chien de garde 20 min. 78 tests passent.
- En attente : relance A et B sur le pool local, puis publication.

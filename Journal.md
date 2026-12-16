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
- 2026-12-15/16 : v6 a copié 12 000 images en 1499 s (pool local OK, préflight 0,2 s) puis le premier lot n'est jamais arrivé : **deadlock des workers fork** → chien de garde à 20,5 min. Correctif : `spawn` + repli `num_workers=0` si pas de lot en 240 s (D028). 80 tests.
- 2026-12-16 : **A v7 COMPLETE** : 60 000 pas, 152 min (0,152 s/pas), best val PSNR 21,565 dB ; éval 100 images : easy 23,13 / medium 21,56 / hard 20,43 dB (SSIM .7495/.6649/.6300) ; LPIPS `null` (module absent). Préparation 1523 s, éval 105 s, benchmark 70 s.
- 2026-12-16 : **B v5 COMPLETE** au plafond 6 h : 32 050 pas (0,674 s/pas), best val PSNR 21,456 dB ; éval 22,99 / 21,45 / 19,91 dB, SSIM .7570/.6669/.6297. Devant A à pas égal (32k : 21,456 vs 21,306).
- 2026-12-16 : publication **publique** : dataset https://www.kaggle.com/datasets/aymencharafedn/ednupscale-benchmark (`ready`, 100 images × 4, 405 fichiers, 67,9 Mio) et modèle https://www.kaggle.com/models/aymencharafedn/ednupscale (instances A et B). Carte modèle corrigée avant envoi (3000 → 12 000 images, dérivé du checkpoint).
- 2026-12-16 : runners : `stage_lpips` (pip install lpips==0.1.4, 300 s) ; résumé `pool` par défaut `local` ; docstrings à jour.
- 2026-12-16 : métadonnées Kaggle peaufinées. Dataset : sous-titre, description complète et 6 tags (IA, computer vision, deep learning, image, image super resolution, denoising) ; `publish_kaggle.py dataset` les écrit désormais aussi. Modèle : description niveau famille (A + B, baseline, lien benchmark, usage, limites) + overview par instance = carte du modèle ; tags modèle non modifiables via l'API (P012). Badge « Dataset Creator » (et API Dataset Creator) déjà sur le profil ; modèle public listé dans Models (1). `test_layout` ignore `test_images`/`test_out*`, 80 tests passent.
- En attente : LPIPS, B à 60k (optionnel), photos réelles.
- 2026-12-16 : dépôt GitHub rendu **public** et code transformé en package Python installable ednupscale : src/ renommé ednupscale/, pyproject.toml, LICENSE Apache-2.0, CLI ednupscale enhance, API publique paresseuse, config embarquée dans le wheel (share/ednupscale/config.yaml, override --config/EDN_CONFIG), enhance.py conservé en wrapper. Vérifié : 83 tests, sanity PASS, sdist + wheel (twine PASS), installation hors dépôt dans un venv + CLI CPU OK. publish_kaggle.py, runner Kaggle et code dataset ednupscale-code mis à jour (D034).
- 2026-12-16 : méthode nommée **Reverse Degradation Training (RDT)** (choix utilisateur) et documentée : bannière docs/assets/banner.png (triptyque dégradé / restauré (sortie réelle A) / propre, 1280x640) et diagramme docs/assets/method.png (chaîne du second ordre -> modèle -> L1). README : section méthode + note honnête (le nom étiquette le montage, la chaîne suit l'approche second-order popularisée par Real-ESRGAN, D035). 	ests/test_layout.py autorise docs/assets.
- 2026-12-16 : cartes Kaggle mises à jour en direct : description dataset reconstruite à 1901 caractères (Kaggle tronque les descriptions longues par le début : 4170 -> ~2085 en gardant la fin, titre perdu), mention **RDT** ajoutée à la carte modèle et à la description dataset ; vérifié en direct (github + pip presentes).
- 2026-12-16 : dataset Kaggle **version 2** : 407 fichiers, description compacte 1901 caractères intacte, 5 tags ; score d'utilisabilité **0,235 -> 0,765** (13/17). Limite découverte : Kaggle garde max 5 tags et la création de version fusionne les nouveaux mots-clés avec les existants (5+5 > 5 -> "max category limit") ; il faut vider les tags live d'abord. Restent : cover image / provenance / update frequency (UI seulement) et un notebook public.
- 2026-12-16 : notebook public ednupscale-benchmark-baselines-psnr-ssim (CPU, ~18 min) : baseline entrée dégradée mesurée sur les fichiers publiés pleine résolution = PSNR **24,38 / 21,98 / 20,08** dB, SSIM **,744 / ,615 / ,589**. Correction de protocole : les chiffres modèles (input 21,61/20,35/18,79) viennent de crops 256 px avec chaîne regénérée, pas des fichiers pleine résolution. Dataset **version 3** publiée avec la carte/README corrigés + lien notebook. v1 du notebook échouait sur le chemin de montage (/kaggle/input/datasets/<owner>/<slug>).

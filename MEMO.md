---
tags:
  - memo
projet: ednupscale
etat: actif
---

# MEMO — ednupscale

Dernière mise à jour : 14 décembre 2026.

> Sous-mémo du cerveau, mirroiré vers `C:\aymen\obsidian\Projects\ednupscale`.
> Le détail vit dans `vault/` : [[PROJECT]], [[PHASES]], [[DECISIONS]], [[HARDWARE]], [[DATASET]], [[EXPERIMENTS]], [[PROBLEMS]].

**OBJECTIF** : restauration d'image aveugle en PyTorch, supervision uniquement synthétique du second ordre, aucune paire réelle. Sortie à la même taille ; le détail perdu n'est pas récupérable, des textures plausibles peuvent être hallucinées.

**ÉTAT** : Phase 0 terminée, en attente d'approbation. Dépôt privé `aimenachraff-jpg/ednupscale`, branche `main`. Tests locaux 19/19, sanity PASS.

**DÉCISIONS** : calcul uniquement sur Kaggle ; aucun dataset ni poids téléchargé en local (paquets CPU légers autorisés, D016) ; profil `gpu_16_24gb` provisoire ; dégradations du second ordre ; perte L1 ; sélection du checkpoint par PSNR de validation.

**OUVERT** : sortie matérielle Kaggle (GPU, VRAM, RAM, disque) non fournie ; profil à confirmer ; approbation pour la Phase 1.

**PROCHAIN** : lancer `kaggle/run.ipynb` cellules 1–3 sur Kaggle, coller la sortie, figer `hardware.profile`, puis Phase 1 (dataset propre).

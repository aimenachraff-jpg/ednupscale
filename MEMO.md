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

**ÉTAT** : phases 1–7 codées, vérifiées en local (65 tests, smoke CPU A/B, évaluation, inférence tuilée). Rien n'a encore tourné sur le vrai dataset ; la collecte (phase 1) n'a jamais été exécutée. Dataset et entraînement réel en attente de la file GPU Kaggle.

**DÉCISIONS** : calcul uniquement sur Kaggle ; aucun dataset ni poids téléchargé en local (paquets CPU légers autorisés, D016) ; B = attention par fenêtres from scratch, pas de SwinIR préentraîné (D017) ; kernels poussés via l'API Kaggle (D018) ; profil `gpu_16_24gb` provisoire.

**OUVERT** : sortie matérielle Kaggle (kernel en file) ; collecte du dataset (clé Pexels) ; entraînement réel A et B ; évaluation réelle + photos réelles ; DDP non implémenté.

**PROCHAIN** : récupérer le rapport matériel, figer le profil, lancer la collecte puis le split, entraîner A et B, évaluer par palier.

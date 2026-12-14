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

**ÉTAT** : phases 1–7 codées. 76 tests locaux passent ; flux complet simulé en local sur un faux montage (split + métadonnées + 2 pas d'entraînement + éval + benchmark). Corpus réel = miroir Kaggle Pexels 110k (`innominate817/pexels-110k-768p-min-jpg`), entraînement direct sur le montage (`pool: all`, aucune copie), validation fixe de 300 images. Dataset de code privé créé ; kernel A v1 en file, v2 (correctifs) en attente d'un créneau GPU (limite 2 sessions).

**DÉCISIONS** : calcul uniquement sur Kaggle ; paquets CPU légers autorisés, datasets/poids non (D016) ; miroir Pexels plutôt que l'API (D020) ; publication d'un benchmark public + modèle Kaggle public (D021) ; code livré en dataset Kaggle privé (D022) ; chemins surchargés par env, décodage JPEG réduit (D023) ; B = attention par fenêtres from scratch, sans poids SwinIR (D017).

**OUVERT** : file GPU Kaggle ; rapport matériel ; entraînement réel A et B ; publication du benchmark et du modèle ; DDP non implémenté.

**PROCHAIN** : pousser le kernel v2, récupérer les sorties, publier le dataset et le modèle, remplir [[EXPERIMENTS]] avec les vrais chiffres.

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

**ÉTAT** : phases 1–7 codées, 76 tests locaux passent, flux complet simulé en local. Matériel Kaggle **mesuré** : 2 × Tesla T4 (14,56 Gio chacune), 4 CPU logiques, 31 Gio RAM, torch 2.11/cu130, `/kaggle/temp` inutilisable (0 Gio) → toutes les écritures vont dans `/kaggle/working`, le corpus reste sur le montage. Profil retenu `gpu_15gb_t4` (batch 8, patch 256, AMP), entraînement sur **un** GPU (DDP non implémenté). Corpus = miroir Pexels 110k, `pool: all`, 300 images de validation fixes.

**DÉCISIONS** : calcul Kaggle uniquement (D001) ; paquets CPU légers autorisés, données/poids non (D016) ; miroir Pexels plutôt que l'API (D020) ; publication d'un benchmark public + modèle public (D021) ; code livré en dataset Kaggle privé (D022) ; chemins par env + décodage JPEG réduit (D023) ; profil `gpu_15gb_t4` mono-GPU (D024) ; pas de `/kaggle/temp` (D025) ; B sans poids SwinIR préentraînés (D017).

**OUVERT** : exécution réelle A puis B ; publication du benchmark et du modèle ; DDP.

**PROCHAIN** : pousser le kernel A corrigé, récupérer `summary.json`/checkpoints, remplir [[EXPERIMENTS]] avec les vrais chiffres, puis B et la publication.

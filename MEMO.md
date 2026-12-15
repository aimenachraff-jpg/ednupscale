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

**ÉTAT** : phases 1–7 codées, 78 tests locaux passent. Matériel mesuré (2 × T4 14,56 Gio, 4 CPU, torch 2.11, `/kaggle/temp` inutilisable). Le run v5 a tout préparé (109 971 images listées, split 109 671/300, grille) puis **s'est figé** après `device: cuda` : lectures aléatoires sur le montage de dataset → tué à 12 h. Correctif : `pool: local` copie ~12k originaux dans `/tmp` (octets, sans décodage), préflight de 5 échantillons, heartbeat par pas et chien de garde `stall_minutes: 20`. Profil `gpu_15gb_t4` mono-GPU.

**DÉCISIONS** : Kaggle uniquement (D001) ; miroir Pexels (D020, amendé D026) ; publication benchmark + modèle publics (D021) ; code en dataset Kaggle privé (D022) ; chemins par env + décodage JPEG réduit (D023) ; `gpu_15gb_t4` mono-GPU (D024) ; pas de `/kaggle/temp`, données dans `/tmp` (D025) ; pool local (D026) ; chien de garde (D027).

**OUVERT** : relance A et B sur le pool local ; publication ; DDP.

**PROCHAIN** : pousser les kernels corrigés, surveiller via l'automatisation planifiée, puis remplir [[EXPERIMENTS]] avec les vrais chiffres.

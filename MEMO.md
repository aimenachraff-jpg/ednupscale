---
tags:
  - memo
projet: ednupscale
etat: actif
---

# MEMO — ednupscale

Dernière mise à jour : 16 décembre 2026.

> Sous-mémo du cerveau, mirroiré vers `C:\aymen\obsidian\Projects\ednupscale`.
> Le détail vit dans `vault/` : [[PROJECT]], [[PHASES]], [[DECISIONS]], [[HARDWARE]], [[DATASET]], [[EXPERIMENTS]], [[PROBLEMS]].

**OBJECTIF** : restauration d'image aveugle en PyTorch, supervision uniquement synthétique du second ordre, aucune paire réelle. Sortie à la même taille ; le détail perdu n'est pas récupérable, des textures plausibles peuvent être hallucinées.

**ÉTAT** : **entraîné, évalué et publié**. A v7 : 60 000 pas, 152 min (une T4), best val PSNR 21,565 dB. B v5 : 32 050 pas (plafond 6 h), best 21,456 dB. Éval sur 100 images de validation × 3 paliers (mêmes dégradations pour tous) :

| Modèle | PSNR easy / med / hard | SSIM easy / med / hard |
| --- | --- | --- |
| A (2,37 M) | **23,13 / 21,56 / 20,43** | ,7495 / ,6649 / ,6300 |
| B (2,16 M) | 22,99 / 21,45 / 19,91 | **,7570 / ,6669 / ,6297** |
| input dégradé | 21,61 / 20,35 / 18,79 | ,6993 / ,5939 / ,5557 |
| NLM + unsharp | 20,95 / 20,10 / 18,65 | ,6869 / ,6049 / ,5702 |

A gagne **+1,52 / +1,21 / +1,65 dB** vs input et bat la baseline classique partout. B est 4,4× plus lente par pas (0,674 vs 0,152 s) mais devant à pas égal (32k : 21,456 vs 21,306). **LPIPS non mesuré** (module absent de l'image Kaggle) : correctif `pip install lpips==0.1.4` ajouté au runner (D030). Un seul seed → pas d'intervalle de confiance. 20 cas d'échec par modèle (art plat, scènes très sombres), pire : −14,83 dB.

**PUBLIÉ** : dataset https://www.kaggle.com/datasets/aymencharafedn/ednupscale-benchmark (`ready`, 100 images × clean/easy/medium/hard + metadata/checksums/licence) ; modèle https://www.kaggle.com/models/aymencharafedn/ednupscale (PyTorch, instances `a-residual-unet`, `b-window-attention-unet`, model cards avec chiffres mesurés) ; code + package Python public : https://github.com/aimenachraff-jpg/ednupscale (`src/` → `ednupscale/`, `pyproject.toml`, Apache-2.0, CLI `ednupscale enhance`, wheel/sdist testés hors dépôt, 83 tests).

**DONNÉES** : pool local 12 000 images copiées en 1 523 s depuis le montage Pexels (~8 fichiers/s) ; split 11 700 / 300 ; catégories : portrait/landscape/urban/food/texture 1500, night 1417, indoor 711, text_signs 147, fill `other` 2225.

**DÉCISIONS** : Kaggle uniquement (D001) ; miroir Pexels (D020, amendé D026) ; publication publique (D021, faite D029) ; pool local `/tmp` + chien de garde (D026–D027) ; workers `spawn` + repli sans workers (D028) ; install LPIPS dans le runner (D030) ; B gardé à 32k (D031) ; repo public + package `ednupscale` (D034).

**OUVERT** : LPIPS sur A et B (re-évaluer) ; B jusqu'à 60k (~11 h) ; grille qualitative sur photos réelles ; DDP non implémenté.

**PROCHAIN** : lancer une ré-éval LPIPS (checkpoints déjà en local) puis pousser une nouvelle version des modèles si des chiffres LPIPS sont obtenus ; sync brain.

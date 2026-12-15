# Détection de défauts sur pièces de fonderie
### CNN entraînés de zéro vs transfer learning, PyTorch et TensorFlow, jusqu'à l'export ONNX

## Résumé

Ce projet entraîne et compare quatre modèles de classification binaire sur un jeu de photos de roues de pompe en métal coulé : deux CNN entraînés de zéro et deux modèles pré-entraînés sur ImageNet, dans deux frameworks (PyTorch et TensorFlow/Keras). L'objectif est de détecter automatiquement les pièces défectueuses (`def_front`) parmi les pièces conformes (`ok_front`), avec un rappel sur les défauts comme métrique prioritaire — un défaut manqué coûte plus cher qu'une fausse alerte en contrôle qualité.

| | |
|---|---|
| **Dataset** | Real-life industrial dataset of casting product (Kaggle, ravirajsinh45) |
| **Images** | 8 648 fichiers, 0 corrompu, 300×300 ou 512×512, niveaux de gris (RGB à 3 canaux identiques) |
| **Découpage final** | train 5 583 / val 986 / test 715 (test d'origine gelé) |
| **4 modèles** | `pt_scratch_cnn`, `pt_resnet18_ft`, `tf_scratch_cnn`, `tf_mobilenetv2_ft` |
| **Modèle retenu** | `pt_resnet18_ft` (plus faible perte de validation, choix déclaré avant le test) |
| **Seuil de déploiement** | 0,1461 (rappel = 1,0 en validation) |
| **Test au seuil de déploiement** | rappel 1,000, précision 0,978, F1 0,989, FN 0, FP 10 |
| **Livrable** | `defect_detector.onnx` (opset 18, batch 1, external data) + `predict.py` |

---

## 1. Contexte et objectifs

L'inspection visuelle manuelle de pièces métalliques coulées est lente et dépend de l'opérateur. Un contrôle automatisé par CNN peut maintenir un rappel très élevé sur les défauts (ne pas laisser passer une pièce défectueuse) tout en réduisant le volume de pièces à inspecter manuellement. Le cas d'usage est directement transposable au contrôle non destructif dans l'industrie (nucléaire, aéronautique, fonderie), où la traçabilité des décisions et la reproductibilité sont critiques.

**Contraintes fixées au départ :**

- Métrique principale = **rappel sur `def_front`**, pas la précision ni l'exactitude globale.
- **Réglage du seuil de décision** sur la validation, seuil figé et appliqué tel quel au test.
- **Grad-CAM** sur le modèle retenu pour vérifier que le réseau regarde au bon endroit.
- **Comparaison PyTorch ↔ TensorFlow** à architecture identique pour le CNN de zéro.
- **Export ONNX** avec vérification numérique, et script d'inférence autonome (`predict.py`).

---

## 2. Dataset

### 2.1 Source et licence

- **Source** : Kaggle, *Real-life industrial dataset of casting product*, auteur ravirajsinh45.
- **Licence** : **CC BY-NC-ND 4.0** (Attribution – Pas d'Utilisation Commerciale – Pas de Modification). Le dataset est utilisable pour un projet non commercial avec attribution ; la redistribution d'une version modifiée des images n'est pas autorisée. Le dépôt ne contient donc aucune image, seulement le code et les métriques.

### 2.2 Structure et effectifs

Le jeu est fourni en deux dossiers :

- `casting_data/casting_data/` : 300×300, avec un découpage `train` / `test` d'origine.
- `casting_512x512/casting_512x512/` : 512×512, sans découpage (utilisé pour l'analyse d'augmentation uniquement).

**Inventaire complet (8 648 fichiers, 0 corrompu) :**

| Source | `def_front` | `ok_front` | Total | Ratio défauts |
|---|---|---|---|---|
| `300_train` | 3 758 | 2 875 | 6 633 | 0,567 |
| `300_test` | 453 | 262 | 715 | 0,634 |
| `512_orig` | 781 | 519 | 1 300 | 0,601 |
| **Total** | **4 992** | **3 656** | **8 648** | **0,577** |

Tous les fichiers sont en `.jpeg`, taille unique par source (300×300 ou 512×512). Les images sont stockées en RGB mais les trois canaux sont identiques (écart maximal inter-canal = 0,0 pour toutes les images) : **la modalité réelle est le niveaux de gris**. Le CNN de zéro prend 1 canal en entrée ; ResNet18 et MobileNetV2 reçoivent 3 canaux identiques pour rester compatibles avec leurs poids ImageNet.

### 2.3 Augmentation des 300×300 : ce que les contrôles ont montré

Le dossier 300×300 contient **7 348 images** contre **1 300** pour les 512×512, soit un ratio d'environ 5,7×. La description Kaggle indique que des techniques d'augmentation (rotations, cisaillement, miroir, zoom, translations) ont été appliquées aux images pour diversifier les données d'entraînement. Le ratio et la description concordent pour dire que les 300×300 sont des **variantes augmentées** des 512×512 originaux.

Deux méthodes de détection de quasi-doublons ont été testées avec des contrôles positifs et négatifs, et **aucune n'a permis de retrouver la pièce source** :

- **pHash invariant aux 8 symétries (groupe diédral)** : le contrôle négatif échoue (deux pièces distinctes sur les 1 300 originaux 512×512 ont un pHash à distance 0 dans 16,4 % des cas, et à distance ≤ 2 dans 52,4 %). Toutes les roues étant photographiées de la même façon, les basses fréquences du pHash sont presque identiques d'une pièce à l'autre.
- **Embeddings ResNet18 moyennés sur les 8 symétries** : le contrôle positif échoue (rank-1 retrieval = 41,7 % sur des variantes synthétiques dont on connaît la source). Les distributions positive et négative sont inversées : la similarité médiane entre deux originaux distincts (0,9990) est supérieure à la similarité médiane entre une variante et sa source (0,9888).

**Conclusion** : la présence de variantes augmentées d'une même pièce dans `train` et `test` **ne peut être ni confirmée ni exclue**. C'est une limite documentée du jeu, pas une affirmation qu'il n'y a pas de fuite. Voir §8.1 pour l'impact sur l'interprétation des résultats.

### 2.4 Doublons exacts

L'inventaire par empreinte MD5 détecte **64 groupes de fichiers identiques au bit près**, tous présents à la fois dans `300_train` et `300_test`. Les 128 fichiers concernés sont tous de classe `ok_front`, aucune contradiction d'étiquette.

**Règle appliquée** : le test d'origine est gelé (pour rester comparable aux travaux publiés sur ce jeu), et les 64 copies sont **retirées du train**. Le train passe de 6 633 à 6 569 images. La liste `removed_from_train.csv` est archivée dans `reports/splits/`.

---

## 3. Découpage figé et préparation

### 3.1 Découpage

Après retrait des 64 copies exactes, la validation est tirée du train seul (le test d'origine est intouché), par découpage stratifié :

| Split | `def_front` | `ok_front` | Total | Ratio défauts |
|---|---|---|---|---|
| **train** | 3 194 | 2 389 | 5 583 | 0,572 |
| **val** | 564 | 422 | 986 | 0,572 |
| **test** | 453 | 262 | 715 | 0,634 |

**Reproductibilité** : la graine `SEED = 42` est fixée sur Python, NumPy, PyTorch (CPU + CUDA, avec `cudnn.deterministic=True`, `cudnn.benchmark=False`) et TensorFlow. Une relance du noyau puis la réexécution de la cellule de découpage donne exactement le même fichier `splits.csv` :

```
splits.csv md5: c07ba0d8603f0afed9faf9f82c990497
```

C'est la preuve que le découpage ne dépend que de la graine, pas de l'ordre d'exécution ni du redémarrage du noyau.

### 3.2 Contrat d'entrée commun aux 4 modèles

Tous les modèles reçoivent exactement le même tenseur, produit par le même code (`load_gray`, `augment`) :

- Niveaux de gris, redimensionné à **224×224** par PIL (`Image.BILINEAR`), `uint8` en cache.
- Converti en `float32` dans `[0, 1]` avant d'entrer dans le réseau.
- Forme : `(N, 1, 224, 224)` pour PyTorch (NCHW), `(N, 224, 224, 1)` pour Keras (NHWC).
- **Normalisation embarquée dans chaque modèle** : `Normalize` / `Rescaling` fait partie du graphe, avec les statistiques du train uniquement (`mean = 0,5640`, `std = 0,2369` pour le CNN de zéro ; moyennes/écarts ImageNet pour ResNet18 et MobileNetV2). Conséquence : `predict.py` n'a qu'un seul prétraitement à faire, et l'ONNX exporté est autonome.

Le redimensionnement PIL est fait **une seule fois**, mis en cache en `uint8` dans `/kaggle/working/cache/`. On évite ainsi les différences entre le resize PIL de PyTorch et le resize PIL de TensorFlow.

### 3.3 Augmentation (train uniquement)

Une seule fonction d'augmentation en NumPy est partagée par les deux frameworks, pour avoir les mêmes opérations avec les mêmes amplitudes :

- Retournements horizontal et vertical (p = 0,5 chacun).
- Rotation de 90° × k, k ∼ U{0, 1, 2, 3}.
- Contraste aléatoire dans [0,9 ; 1,1], luminosité aléatoire dans [−0,1 ; +0,1].

**Pas de zoom ni de recadrage fort**, qui pourraient faire sortir un défaut du cadre et rendre l'étiquette fausse. Les rotations de 90° et retournements sont valides parce que la roue est à symétrie de rotation.

Une augmentation **synthétique** (diédrale + rotation ±10° + luminosité + recompression JPEG) avait servi au contrôle positif de l'étape 1c ; elle a été réutilisée uniquement pour les contrôles, pas pour l'entraînement.

---

## 4. Modèles

### 4.1 Architectures

| Modèle | Framework | Paramètres entraînables | Entrée | Tête |
|---|---|---|---|---|
| `pt_scratch_cnn` | PyTorch | 388 577 | (N, 1, 224, 224) | GAP + Dropout(0,3) + Linear(256, 1) |
| `pt_resnet18_ft` | PyTorch | 11 177 025 | (N, 1, 224, 224) → 3 canaux + norm ImageNet | backbone ResNet18 (sans fc) + Dropout(0,3) + Linear(512, 1) |
| `tf_scratch_cnn` | Keras | 388 577 | (N, 224, 224, 1) | identique au ScratchCNN, couche pour couche |
| `tf_mobilenetv2_ft` | Keras | 2 191 041 | (N, 224, 224, 1) → 3 canaux + Rescaling [-1, 1] | MobileNetV2 (sans top, pooling=avg) + Dropout(0,3) + Dense(1) |

Le CNN de zéro est **identique dans les deux frameworks** : même nombre de paramètres (388 577), mêmes couches (4 blocs Conv3×3 + BN + ReLU + MaxPool2×2, puis GAP, Dropout, Dense 1). Pour Keras, `BatchNormalization(momentum=0.9)` correspond au `momentum=0.1` de PyTorch (`momentum` Keras = 1 − momentum PyTorch, par convention).

ResNet18 et MobileNetV2 sont **pré-entraînés sur ImageNet** (poids `IMAGENET1K_V1` / `imagenet`). Pour ResNet18, `pretrained=True` charge les poids ImageNet, puis ils sont écrasés par le `load_state_dict` du checkpoint. Keras ne fournit pas de ResNet18 : la comparaison PyTorch ↔ TensorFlow au sens strict ne vaut que pour le CNN de zéro. Le transfer learning compare donc deux solutions (ResNet18 à 11,2 M contre MobileNetV2 à 2,2 M) — compromis taille/vitesse intéressant en soi.

### 4.2 Entraînement

**Boucle commune aux 4 modèles** (reproduite à l'identique en Keras) :

- Optimiseur : **AdamW** (lr = 1e-3 pour le CNN de zéro et la tête des modèles pré-entraînés, lr = 1e-4 pour le corps, decay = 1e-4, weight decay = 1e-4).
- Scheduler : **ReduceLROnPlateau** (facteur 0,5, patience 2) sur la perte de validation.
- Perte : **BCEWithLogitsLoss** (une seule sortie = logit, sigmoïde utilisée seulement à l'évaluation).
- **Précision mixte** : AMP (PyTorch `torch.amp.GradScaler`) ou `mixed_float16` (Keras).
- **Early stopping** : patience 5 époques, sur la **perte de validation** (pas le rappel — un modèle qui prédit « défaut » pour tout a un rappel de 1, ce qui rendrait le rappel seul non-informatif).
- Taille de lot : 64.

**Taux d'apprentissage différenciés pour les modèles pré-entraînés** : la tête (initialisée au hasard) apprend à 1e-3, le corps (pré-entraîné) à 1e-4. Cette séparation évite le *catastrophic forgetting* : les caractéristiques ImageNet sont ajustées doucement, pas détruites.

### 4.3 Choix du modèle pour le déploiement

**Règle déclarée avant de regarder le test** : dans chaque framework, on retient le modèle qui a la **plus faible perte de validation**. Cela donne :

- **PyTorch** : `pt_resnet18_ft` (perte val min = 0,0051)
- **TensorFlow** : `tf_mobilenetv2_ft` (perte val min = 0,0058)

Ce sont ces deux modèles qui sont candidats au déploiement et qui font l'objet du Grad-CAM. **Les 4 modèles restent évalués sur le test** pour avoir la comparaison complète.

---

## 5. Résultats — validation

### 5.1 Courbes d'entraînement

Chaque modèle a sa figure de courbes (perte et exactitude/rappel par époque) et son CSV d'historique. Ce qui ressort :

- **`pt_resnet18_ft` et `tf_mobilenetv2_ft` convergent en 14–15 époques**, avec 0 époque instable (exactitude de validation ≥ 0,9919 à chaque époque). Le transfer learning atteint dès la 1re époque une perte que le CNN de zéro n'atteint qu'à la 7e.
- **Les deux CNN de zéro (`pt_scratch_cnn` et `tf_scratch_cnn`) ont 6 époques instables chacun** : à ces époques, l'exactitude de validation chute brutalement à 0,572 (la proportion de défauts), ce qui signifie que le modèle prédit « défaut » pour tout. Le PR-AUC reste ≥ 0,998 à chaque époque : la **capacité à séparer les classes ne change pas, seuls les logits se décalent en bloc**. Hypothèse la plus probable : la BatchNorm utilise en évaluation des statistiques moyennes qui suivent avec du retard des poids qui bougent vite avec un lr de 1e-3. Les oscillations disparaissent après l'époque 20, quand le lr est passé à 2,5e-4 puis 1,3e-4. L'early stopping sur la perte de validation a retenu une époque de la phase stable.

**Ce que cette instabilité dit** : la validation est saturée. Sur 986 images, l'écart entre deux bons modèles est de 1 ou 2 images. Ce n'est pas la validation qui départagera les modèles — c'est le test (étape 6).

### 5.2 Tableau de validation

| Modèle | Époques | Meilleure époque | Meilleure perte val | Époques instables | Val rappel | Val précision | Val F1 |
|---|---|---|---|---|---|---|---|
| `pt_scratch_cnn` | 30 | 29 | 0,0054 | 6 | 0,9982 | 1,0000 | 0,9991 |
| `pt_resnet18_ft` | 14 | 9 | 0,0051 | 0 | 0,9982 | 1,0000 | 0,9991 |
| `tf_scratch_cnn` | 30 | 25 | 0,0091 | 6 | 0,9965 | 1,0000 | 0,9982 |
| `tf_mobilenetv2_ft` | 15 | 14 | 0,0058 | 0 | 0,9982 | 1,0000 | 0,9991 |

À leur meilleure époque, les deux modèles pré-entraînés et le CNN PyTorch sont **indiscernables en validation** (1 défaut manqué, 0 fausse alerte sur 986 images). Le CNN Keras fait 1 défaut manqué de plus (2 FN). Le test tranchera.

---

## 6. Résultats — test et réglage du seuil

### 6.1 Règle de réglage du seuil

**Rappel cible sur la validation = 1,0** (zéro défaut manqué). On prend **le seuil le plus haut qui atteint ce rappel** — donc celui qui garde la meilleure précision sous cette contrainte. Le seuil est appliqué tel quel au test, sans retouche. Le rapport compare systématiquement le seuil 0,5 (défaut) et le seuil réglé.

**Seuils retenus sur la validation :**

| Modèle | Seuil réglé | FP validation à ce seuil |
|---|---|---|
| `pt_scratch_cnn` | 0,0916 | 3 |
| `pt_resnet18_ft` | 0,1461 | 8 |
| `tf_scratch_cnn` | 0,0633 | 10 |
| `tf_mobilenetv2_ft` | 0,0720 | 7 |

### 6.2 Test au seuil 0,5

| Modèle | FN | FP | Rappel | Précision | F1 |
|---|---|---|---|---|---|
| `pt_resnet18_ft` | **0** | **0** | 1,0000 | 1,0000 | **1,0000** |
| `tf_mobilenetv2_ft` | 1 | 0 | 0,9978 | 1,0000 | 0,9989 |
| `pt_scratch_cnn` | 2 | 0 | 0,9956 | 1,0000 | 0,9978 |
| `tf_scratch_cnn` | 2 | 0 | 0,9956 | 1,0000 | 0,9978 |

À 0,5, **`pt_resnet18_ft` est parfait sur le test** : 0 FN, 0 FP, F1 = 1,0.

### 6.3 Test au seuil de déploiement (rappel = 1,0 en validation)

| Modèle | Seuil | FN | FP | Rappel | Précision | F1 | Acc |
|---|---|---|---|---|---|---|---|
| `pt_scratch_cnn` | 0,0916 | **0** | **1** | 1,0000 | 0,9978 | **0,9989** | 0,9986 |
| `tf_mobilenetv2_ft` | 0,0720 | 0 | 7 | 1,0000 | 0,9848 | 0,9923 | 0,9902 |
| `pt_resnet18_ft` | 0,1461 | 0 | **10** | 1,0000 | 0,9784 | 0,9891 | 0,9860 |
| `tf_scratch_cnn` | 0,0633 | 0 | 11 | 1,0000 | 0,9763 | 0,9880 | 0,9846 |

Tous les modèles atteignent **rappel = 1,0** au seuil réglé (0 FN sur 453 défauts). Ce qui les distingue, ce sont les faux positifs.

### 6.4 Trois observations à retenir

**1. La calibration des probabilités varie d'un modèle à l'autre — comparer deux modèles par leur seuil 0,5 est trompeur.** `pt_resnet18_ft` est parfait à 0,5 mais fait **10 FP au seuil réglé**. C'est mécanique : sa validation contient 1 FN à p = 0,1461, ce qui force le seuil très bas, et 10 pièces conformes du test passent au-dessus. À l'inverse `pt_scratch_cnn` a un seuil réglé plus bas encore (0,0916) mais ne concède qu'**1 FP**. Le seuil réglé « rappel = 1,0 » pénalise le modèle dont la validation est la plus saturée. **Il faut lire la courbe Précision-Rappel, pas le seuil.**

**2. Le choix sur la validation reste cohérent avec le test à 0,5.** `pt_resnet18_ft` est bien le meilleur à 0,5 (F1 = 1,0). Le fait que `pt_scratch_cnn` prenne l'avantage **au seuil réglé** (F1 0,9989 vs 0,9891, FP 1 vs 10) est un **arbitrage déploiement**, pas une contradiction. La règle déclarée avant le test est tenue : `pt_resnet18_ft` est retenu pour l'export ONNX.

**3. 10 images sont mal classées par 2 à 3 modèles différents** : `cast_ok_0_1022`, `cast_ok_0_16`, `cast_ok_0_2869`, `cast_ok_0_62` (3 modèles), `cast_ok_0_1316`, `cast_ok_0_1426`, `cast_ok_0_259`, `cast_ok_0_2911`, `cast_ok_0_7560`, `cast_ok_0_9926` (2 modèles). Ces **hard negatives partagés** pointent vers des pièces d'étiquetage ambigu, pas vers un défaut isolé du modèle. Le Grad-CAM porte justement sur l'un d'eux (`cast_ok_0_62`).

### 6.5 Latence

Mesurées séparément : PyTorch GPU en notebook, Keras GPU/CPU en sous-processus isolé, PyTorch CPU en sous-processus sans GPU visible.

| Modèle | Taille | GPU médiane | CPU médiane |
|---|---|---|---|
| `pt_scratch_cnn` | 1,57 Mo | 1,27 ms | 25,7 ms |
| `pt_resnet18_ft` | 44,79 Mo | 3,60 ms | 32,6 ms |
| `tf_scratch_cnn` | 1,63 Mo | 1,74 ms | 14,4 ms |
| `tf_mobilenetv2_ft` | 9,63 Mo | 5,26 ms | 25,1 ms |

Le temps par époque est quasi identique (~10 s) sur les 4 modèles, alors que les tailles varient d'un facteur 29. Le goulot d'entraînement est **l'augmentation NumPy sur un seul processus**, pas le GPU.

---

## 7. Grad-CAM

Modèle analysé : `pt_resnet18_ft` (modèle retenu pour le déploiement), layer cible `backbone.layer4[-1]`, wrapper à deux sorties (classe 0 = ok, classe 1 = def_front). Les probabilités sont **relues depuis `test_logits_pt_resnet18_ft.npy`** (cellule 9) : aucune ré-inférence, la figure correspond exactement aux métriques du tableau test. Trois exemples sélectionnés avec graine fixe (SEED = 42) :

| Type | Fichier | p(défaut) | Vraie classe |
|---|---|---|---|
| Vrai positif | `cast_def_0_138.jpeg` | **1,0000** | def_front |
| Faux positif | `cast_ok_0_62.jpeg` | **0,1529** | ok_front |
| Vrai négatif | `cast_ok_0_5541.jpeg` | **0,0000** | ok_front |

Lecture visuelle de la figure `gradcam_pt_resnet18_ft.png` : *[à compléter — décrire où tombe le rouge pour chaque exemple, et si le FP correspond à un défaut non annoté (rouge sur le métal) ou à une confusion (rouge sur le fond/bords)]*

**Points à documenter :**

- Le FP sélectionné (`cast_ok_0_62.jpeg`) fait partie des hard negatives partagés par plusieurs modèles (§6.4, observation 3). Ce n'est pas un cas isolé du hasard.
- La marge du FP est très faible (0,1529 contre un seuil de 0,1461, soit 0,007 d'écart). C'est le compromis classique du réglage de seuil à rappel = 1,0 : baisser le seuil pour ne manquer aucun défaut fait basculer quelques pièces conformes au-dessus.

---

## 8. Limites et pistes

### 8.1 Fuites potentielles train/test

Le jeu de données étant partiellement augmenté (voir §2.3), il est possible que certaines images 300×300 du test soient des variantes augmentées d'images du train. Deux méthodes de détection de quasi-doublons (pHash diédral, embeddings ResNet18 moyennés sur les 8 symétries) ont été testées avec des contrôles, et **aucune n'a permis de retrouver la pièce source**. La présence de fuites par quasi-doublons **ne peut donc être ni confirmée ni exclue**.

**Ce qui a été fait pour atténuer** : les 64 copies exactes (identiques au bit près) ont été retirées du train. Le test reste celui d'origine pour rester comparable aux travaux publiés sur ce jeu.

**Impact sur l'interprétation** : si des variantes d'une même pièce apparaissent des deux côtés, la précision mesurée reflète en partie de la mémorisation, pas seulement la généralisation à de nouvelles pièces. C'est un point à garder en tête pour toute comparaison avec un usage réel sur pièces jamais vues. À signaler dans toute présentation orale.

### 8.2 Validation saturée

Avec 986 images de validation et des taux d'erreur de l'ordre de 1 à 2 images, la validation ne départage pas les modèles pré-entraînés. Elle reste utile pour **le réglage du seuil** (qui porte sur les probabilités, pas sur la classe) et pour l'**early stopping**, mais toute décision de sélection doit se faire soit sur la validation (choix a priori, ce qu'on a fait), soit sur le test (choix a posteriori, ce qu'on n'a pas fait pour le déploiement). Le rapport documente les deux.

### 8.3 Pistes non explorées (faute de temps)

- **BatchNorm avec recalcul des statistiques avant évaluation**, ou **moyenne glissante des poids (EMA)** : atténuerait les 6 époques instables des CNN de zéro.
- **Entraînement plus long** des modèles pré-entraînés (au-delà de 14–15 époques), l'early stopping ayant déclenché tôt.
- **Augmentation plus agressive** (Mixup, CutMix) — mais les rotations sont déjà la transformation naturelle pour des roues.
- **Résolution 512×512** : le jeu fournit les originaux 512×512 ; les 300×300 sont augmentés. Un entraînement sur 512×512 avec les originaux, en gelant le test sur les 512×512, éviterait le problème d'augmentation (§8.1) mais coûterait plus de temps de calcul.
- **Détection d'anomalies non supervisée** (autoencodeur sur les ok_front), pour capter les défauts rares non annotés.

---

## 9. Déploiement

### 9.1 Export ONNX

Modèle exporté : `pt_resnet18_ft` (choix validation, §4.3). Wrapper `SigmoidWrap` pour que la sortie de l'ONNX soit directement une probabilité `P(défaut)` dans [0, 1]. Normalisation (grayscale → 3 canaux + moyennes ImageNet) embarquée dans le graphe.

**Compromis imposés par PyTorch 2.11 (exporteur dynamo) :**

- **Opset 18** au lieu de 17 : le nouvel exporteur n'a pas d'implémentations pour opset 17 (l'adaptateur `axes_input_to_attribute` échoue à la conversion).
- **Batch fixe à 1** : `dynamic_axes` est ignoré par le nouvel exporteur ; un batch dynamique demanderait `dynamic_shapes`.

**Format de stockage : external data.**

| Fichier | Taille | Rôle |
|---|---|---|
| `defect_detector.onnx` | 0,12 Mo | graphe + métadonnées |
| `defect_detector.onnx.data` | 44,69 Mo | poids (external data) |

`onnxruntime` charge automatiquement le `.data` à partir du chemin du `.onnx`. **Les deux fichiers doivent être livrés ensemble dans le même dossier.** Total 44,81 Mo, cohérent avec le checkpoint PyTorch source (44,79 Mo).

### 9.2 Parité numérique ONNX ↔ PyTorch

Sur les 715 images de test :

| Métrique | Valeur |
|---|---|
| max \|ONNX − PyTorch\| | **0,000006** |
| mean | 0,000000 |
| p99 | 0,000000 |

Parité de la sixième décimale : les deux implémentations calculent la même fonction, seules les opérations GPU/CPU diffèrent au niveau du bit.

**Métriques au seuil de
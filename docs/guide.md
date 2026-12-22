# Guide des options et du fonctionnement

Les réglages d'office conviennent à la plupart des morceaux : déposer un fichier, choisir un objectif, cliquer sur **Séparer mon morceau**. Ce guide sert à aller plus loin. Pour l'installation, voir le [README](../README.md).

## Comment ça marche

1. **Le calcul a lieu chez Google.** Le morceau est envoyé dans une machine temporaire de Colab, équipée d'une carte graphique. L'ordinateur ne fait qu'afficher la page.
2. **Le modèle découpe le morceau** en passages de 4 secondes qui se chevauchent. Dans chacun, il estime ce que joue chaque famille d'instruments, puis les passages sont raccordés.
3. **On obtient une piste par famille**, de la même durée que l'original, à écouter ou à télécharger.
4. **Tout disparaît à la fermeture de la session** : il faut télécharger ses pistes avant.

Le modèle ne retrouve pas les enregistrements d'origine : il les estime. Une piste peut donc contenir un reste d'un autre instrument, ou perdre une partie du sien.

## Les 12 familles

- Guitare acoustique et ukulélé
- Guitare électrique
- Basse
- Voix
- Batterie
- Piano
- Claviers et synthétiseurs
- Cordes (violon, violoncelle…)
- Vents (flûte, saxophone, cuivres…)
- Percussions mélodiques (marimba…)
- Sitar et cordes traditionnelles
- Effets sonores

Si un instrument manque dans sa piste, il a pu être rangé dans une famille voisine. Pour un ukulélé absent de la guitare acoustique, extraire les 12 pistes, puis écouter les autres cordes.

## Avant de lancer la cellule

Ces choix se font au-dessus de l'atelier, avant de cliquer sur **▶**. Pour en changer, il faut relancer la cellule : les pistes affichées sont alors perdues.

- **modele_au_demarrage** : modèle préparé au lancement. On peut en changer ensuite dans l'atelier.
- **connecter_google_drive** : à cocher pour enregistrer ses pistes dans son Drive. Google demande une autorisation d'accès au Drive. Si elle est refusée, l'atelier s'ouvre quand même, sans l'enregistrement dans le Drive.
- **partager_par_lien_public** : crée une adresse et un mot de passe pour ouvrir l'atelier à quelqu'un. Tous les invités voient les mêmes pistes. Le Drive et le modèle personnalisé sont alors désactivés, même si **connecter_google_drive** est coché. Pour couper le lien, décocher la case et relancer la cellule. Ne pas partager le notebook tant que le lien est ouvert : le mot de passe s'affiche sous la cellule.

## Choisir un objectif

- **Isoler guitare acoustique / ukulélé** ou **Isoler la voix** : une seule piste, pour relever une partie ou l'étudier.
- **Créer un playback / karaoké (sans voix)** ou **sans guitare / ukulélé** : l'original dont on retire une piste, pour chanter ou jouer par-dessus. La piste retirée est fournie aussi.
- **Extraire les 12 instruments séparés** : toutes les familles, de la plus forte à la plus faible.
- **Choisir mes instruments sur mesure** : seulement les familles cochées.

Extraire 12 pistes demande environ 40 % de temps de plus qu'une seule avec le modèle S, et 10 % avec le modèle M. En cas de doute, mieux vaut tout extraire.

## Choisir un modèle

- **DeFormer-S** : rapide, à essayer en premier.
- **DeFormer-M** : plus gros et environ trois fois plus long. Il est annoncé meilleur ; à vérifier à l'oreille sur un extrait.
- **DeFormer Paper** et **Paper Adv** : versions de recherche publiées par Meta, non essayées ici.

**Début** et **Fin**, en secondes, limitent le calcul à un extrait. Exemple : `60` et `90` pour les 30 secondes qui suivent la première minute. `0` et `0` traitent tout le morceau.

## Réglages avancés

Ils peuvent rester tels quels.

- **Fréquence d'échantillonnage** : celle du fichier d'office. À changer seulement si un logiciel exige 44 100 ou 48 000 Hz. Le changement s'applique au prochain calcul ; les pistes déjà affichées restent telles quelles.
- **Recouvrement des fenêtres** (`0,50`) : part commune à deux passages voisins. Plus bas, le calcul est plus rapide, mais les raccords peuvent s'entendre. À `0,75`, il dure environ deux fois plus longtemps.
- **Fenêtres en parallèle** (`1`) : nombre de passages calculés ensemble. Une valeur plus haute demande plus de mémoire.
- **Mode économie de mémoire** (coché) : nécessaire sur L4 et T4.
- **Précision de calcul** (`auto`) : adaptée à la carte. Choisir `float32`, plus lent, seulement si l'atelier signale un son invalide.
- **Modèle personnalisé** : un fichier `.pt` compatible DeFormer. N'utiliser qu'un fichier de confiance.
- **Vérifier l'empreinte SHA-256** (coché) : s'assure que le modèle téléchargé est complet et conforme à celui publié.

## Écouter les pistes

Chaque piste porte une indication de niveau : **piste principale**, **présente**, **faible** ou **quasi silencieuse**. Elle mesure le volume, pas la qualité. Une piste faible ne contient souvent que des restes d'autres instruments.

L'écoute dans la page, original compris, se fait en MP3. Le format des fichiers à télécharger se choisit ensuite.

## Télécharger

- **MP3 320 kbps** : léger, pour écouter et partager.
- **WAV 24-bit** : sans perte, pour un logiciel de musique.
- **WAV 32-bit Float** : pour le mixage, sans écrêtage si **Éviter la saturation** est décoché.
- **FLAC** : sans perte, plus compact que le WAV.

Trois cases complètent ce choix :

- **Éviter la saturation** : baisse le volume d'une piste trop forte. À décocher seulement en WAV 32-bit Float, pour conserver l'équilibre exact entre les pistes : les autres formats couperaient les sons trop forts.
- **Laisser de côté les pistes quasi silencieuses** : n'exporte pas les pistes vides.
- **Créer aussi une archive ZIP** : un seul fichier à télécharger pour toutes les pistes.

**Enregistrer dans mon Google Drive** crée un nouveau dossier à chaque fois et n'écrase rien. Vérifier que les fichiers sont dans le Drive avant de fermer la session : l'envoi peut prendre un moment.

Déposer un nouveau morceau efface les pistes du précédent, puis ses fichiers après une dizaine de minutes : télécharger d'abord ce que l'on veut garder.

## Créer un mix

Sous **Aller plus loin**, sans refaire le calcul :

- **Additionner les pistes sélectionnées** : par exemple la basse et la batterie seules.
- **Retirer les pistes sélectionnées de l'original** : un playback sans plusieurs instruments à la fois.
- **Écouter le résidu du modèle** : ce qui reste quand on retire de l'original toutes les pistes extraites. Utile surtout après une extraction des 12 pistes, pour entendre ce que le modèle n'a rangé nulle part.

Le mix est fourni en WAV 24-bit.

## En cas de problème

- **« Mémoire du GPU insuffisante »** : choisir DeFormer-S et garder le mode économie de mémoire.
- **« Passage trop long pour la mémoire »** : traiter un extrait avec **Début** et **Fin**, ou demander moins de pistes.
- **« Google Drive n'est pas connecté »** : télécharger les fichiers, ou cocher `connecter_google_drive` et relancer la cellule.
- **La page a été rechargée** : le morceau, le calcul en cours, les pistes et les fichiers préparés réapparaissent. Les réglages reviennent à leur valeur de départ.
- **« Colab n'a pas donné l'adresse de l'atelier »** : garder l'onglet ouvert et relancer la cellule.
- **« Un calcul est déjà en cours »** : attendre la fin, ou cliquer sur **Arrêter le calcul**.
- **La page ne répond plus après une longue pause** : Colab a pu fermer la session. Relancer la cellule avec **▶** et déposer de nouveau le morceau.

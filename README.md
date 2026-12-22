# Séparateur d'instruments et de voix

Notebook Google Colab pour isoler un instrument ou la voix d'un morceau, créer un playback ou obtenir 12 pistes séparées. Il utilise le modèle [DeFormer](https://github.com/facebookresearch/DeFormer) de Meta.

**[Guide des options et du fonctionnement](docs/guide.md)** : objectifs, modèles, réglages, formats et problèmes courants.

## Installer le notebook dans Google Colab

Il faut un compte Google. Rien ne s'installe sur l'ordinateur.

1. Dans ce dépôt, ouvrir `separateur-instruments-et-voix.ipynb`, puis cliquer sur **Download raw file** (l'icône de téléchargement, en haut à droite du fichier).
2. Ouvrir [Google Colab](https://colab.research.google.com/) et se connecter avec son compte Google.
3. Choisir **Fichier → Importer le notebook**, puis déposer le fichier téléchargé. Colab en garde une copie dans Google Drive : cette étape ne se fait qu'une fois.
4. Choisir **Exécution → Modifier le type d'exécution**, puis **T4** (compte gratuit) ou **L4** (plus rapide, en principe réservé aux comptes payants). Enregistrer.

## Séparer un morceau

Cliquer d'abord sur **▶**, à gauche de la cellule, et patienter une à deux minutes. L'atelier s'affiche dans la page.

### 1. Déposer un morceau

<img src="docs/images/etape-1-deposer.png" width="600" alt="Étape 1 de l'atelier : le fichier morceau-exemple.wav est déposé, l'atelier indique « Fichier prêt », 12 secondes, et propose un lecteur pour écouter l'original.">

### 2. Choisir ce que l'on veut entendre

<img src="docs/images/etape-2-choisir.png" width="600" alt="Étape 2 de l'atelier : six objectifs, dont isoler la guitare, isoler la voix, créer un playback et extraire les 12 instruments, puis le choix du modèle et les champs Début et Fin en secondes.">

Cliquer ensuite sur **Séparer mon morceau**. Chaque choix est expliqué dans le [guide des options](docs/guide.md).

### 3. Écouter les pistes

<img src="docs/images/etape-3-ecouter.png" width="600" alt="Étape 3 de l'atelier : une carte par piste, ici Percussions mélodiques et Basse, avec l'indication « piste principale », la forme du son et un lecteur.">

### 4. Télécharger

<img src="docs/images/etape-4-telecharger.png" width="600" alt="Étape 4 de l'atelier : choix du format MP3, WAV ou FLAC, trois cases cochées d'office, et les boutons « Préparer les fichiers à télécharger » et « Enregistrer dans mon Google Drive ».">

Les pistes sont effacées à la fermeture de la session. Pour passer à un autre morceau, cliquer sur **Tout remettre à blanc**, en bas de l'atelier.

*Captures réalisées hors de Colab, avec le modèle S et un court morceau fabriqué pour l'exemple.*

À la fin, choisir **Exécution → Déconnecter et supprimer l'environnement d'exécution** pour ne plus consommer d'unités Colab.

## Clé Hugging Face (facultative)

**Le notebook fonctionne sans clé** : les modèles DeFormer sont en téléchargement libre. Une clé peut servir si Hugging Face limite les téléchargements anonymes ou en demande une plus tard.

1. Créer un compte sur [Hugging Face](https://huggingface.co/join), puis ouvrir la page [Access Tokens](https://huggingface.co/settings/tokens).
2. Créer une clé de type **Read** (lecture seule) et la copier. Elle commence par `hf_`.
3. Dans Colab, ouvrir le notebook et cliquer sur l'icône de **clé** (**Secrets**), dans la barre de gauche.
4. Ajouter un secret nommé exactement `HF_TOKEN` et coller la clé dans **Valeur**.
5. Activer **Accès au notebook** pour ce secret, puis cliquer sur **▶**. Si l'atelier tournait déjà, choisir d'abord **Exécution → Redémarrer la session**.

Ne jamais écrire la clé dans le notebook ni la transmettre : chacun crée la sienne. Une clé divulguée se supprime sur la page Access Tokens.

## Durées pour un morceau de 3 min, 12 pistes

- **L4** : 3 min avec le modèle S, 8 min avec le modèle M.
- **T4** : 8 min avec le modèle S, environ 22 min avec le modèle M (estimation).

## Limites connues

- Essayé dans Colab avec une carte T4 et 12,7 Go de mémoire : 12 pistes d'un morceau de 4 min en 9 min, export, rechargement de la page et lien public. Un compte gratuit suffit : dépôt, séparation et remise à blanc y ont été essayés.
- Non essayés : enregistrement dans un vrai Google Drive, carte A100.
- Un fichier déposé peut durer 3 heures au plus. Si le passage à traiter dépasse la mémoire de la machine, l'atelier propose d'en choisir un extrait.
- La qualité des pistes n'a pas été évaluée à l'écoute.
- Avec `partager_par_lien_public`, les invités partagent le même atelier et voient les mêmes pistes. Une page déjà ouverte doit être rechargée pour afficher un calcul lancé par quelqu'un d'autre.

## Tests

Ils s'exécutent sans Colab ni GPU, avec un petit modèle factice. Prérequis : Python 3.12 et `ffmpeg`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-test.txt
.venv/bin/python -m pytest tests
```

## Licence

Le contenu de ce dépôt est sous licence [CC BY-NC 4.0](LICENSE) : réutilisation et modification permises, avec attribution et sans usage commercial.

Le modèle DeFormer, de Meta, est sous la même licence. Les poids sont téléchargés depuis Hugging Face et ne sont pas versionnés ici. La fonction `separate_low_vram` du notebook est adaptée du code de DeFormer (© Meta, même licence), modifié pour calculer piste par piste.

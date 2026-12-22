# Séparateur d'instruments et de voix

Notebook Google Colab pour isoler un instrument ou la voix d'un morceau, créer un playback ou obtenir 12 pistes séparées. Il utilise le modèle [DeFormer](https://github.com/facebookresearch/DeFormer) de Meta.

**[Guide des options et du fonctionnement](docs/guide.md)** : objectifs, modèles, réglages, formats et problèmes courants.

## Installer le notebook dans Google Colab

Il faut un compte Google. Rien ne s'installe sur l'ordinateur.

1. Dans ce dépôt, ouvrir `separateur-instruments-et-voix.ipynb`, puis cliquer sur **Download raw file** (l'icône de téléchargement, en haut à droite du fichier).
2. Ouvrir [Google Colab](https://colab.research.google.com/) et se connecter avec son compte Google.
3. Choisir **Fichier → Importer le notebook**, puis déposer le fichier téléchargé. Colab en garde une copie dans Google Drive : cette étape ne se fait qu'une fois.
4. Choisir **Exécution → Modifier le type d'exécution**, puis **L4** (conseillé, en principe réservé aux comptes payants) ou **T4** (plus lent). Enregistrer.

## Séparer un morceau

1. Cliquer sur **▶**, à gauche de la cellule, et patienter une à deux minutes. L'atelier s'affiche dans la page.
2. Déposer un morceau et choisir ce que l'on veut entendre.
3. Lancer le calcul, puis télécharger les pistes : elles sont effacées à la fermeture de la session.
4. Pour passer à un autre morceau, cliquer sur **Tout remettre à blanc**, en bas de l'atelier.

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

- Non essayés : enregistrement dans un vrai Google Drive, carte A100, compte Colab gratuit, bouton de remise à blanc dans Colab même.
- La qualité des pistes n'a pas été évaluée à l'écoute.
- Avec `partager_par_lien_public`, les invités partagent le même atelier et voient les mêmes pistes.

## Tests

Ils s'exécutent sans Colab ni GPU, avec un petit modèle factice. Prérequis : Python 3.12 et `ffmpeg`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-test.txt
.venv/bin/python -m pytest tests
```

## Licence du modèle

DeFormer est sous licence CC BY-NC 4.0 : usage non commercial uniquement, avec attribution. Les poids sont téléchargés depuis Hugging Face et ne sont pas versionnés ici.

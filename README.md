# Séparateur d'instruments et de voix

Notebook Google Colab pour isoler un instrument ou la voix d'un morceau, créer un playback ou obtenir 12 pistes séparées. Il utilise le modèle [DeFormer](https://github.com/facebookresearch/DeFormer) de Meta.

## Utiliser le notebook

1. Dans [Google Colab](https://colab.research.google.com/), choisir **Fichier → Importer le notebook** et déposer `separateur-instruments-et-voix.ipynb`.
2. Choisir **Exécution → Modifier le type d'exécution → L4** (conseillé, en principe réservé aux comptes payants) ou **T4** (plus lent).
3. Cliquer sur **▶** et patienter une à deux minutes.
4. Déposer un morceau, choisir ce que l'on veut entendre, puis télécharger les pistes.

Le bouton **Tout remettre à blanc**, en bas de l'atelier, permet de passer à un autre morceau.

À la fin, choisir **Exécution → Déconnecter et supprimer l'environnement d'exécution** pour ne plus consommer d'unités Colab.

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

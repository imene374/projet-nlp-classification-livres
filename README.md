# Analyse et classification de textes arabes (Flask)

Application web Flask qui permet de :

- importer des livres (`.epub` ou `.txt`) classés dans **8 thèmes** ;
- prétraiter les textes arabes (normalisation, mots vides, tokenisation) ;
- afficher des statistiques, une analyse lexicale, des histogrammes et des nuages de mots ;
- classifier les livres avec **4 représentations** (Comptage de mots, TF-IDF, Word2Vec, FastText + TF-IDF) et **5 classifieurs** (SVM, Arbre de décision, Forêt aléatoire, KNN, Régression logistique).

---

## 1. Corpus

Le corpus de livres se télécharge ici :

👉 **https://drive.google.com/drive/folders/1o5Pe6866xYHK3n3-2u1OY1JRBJApmhlj?usp=sharing**

Les 8 thèmes attendus par l'application :

| Clé interne         | Dossier arabe   | Nom affiché             |
|---------------------|-----------------|-------------------------|
| `psychologie`       | علم_النفس       | Psychologie             |
| `economie`          | اقتصاد          | Économie                |
| `science`           | علوم            | Science                 |
| `politique`         | سياسة           | Politique               |
| `histoire`          | تاريخ           | Histoire                |
| `travel_literature` | أدب_الرحلات     | Littérature de voyage   |
| `kids_stories`      | قصص_الأطفال     | Histoires pour enfants  |
| `arts`              | فنون            | Arts                    |

> Il faut **au moins 1 livre par thème** pour afficher les statistiques, et **au moins 5 livres par thème** pour lancer la classification.

---

## 2. Prérequis

- **Python 3.9 ou plus récent**
- `pip` à jour : `python -m pip install --upgrade pip`

---

## 3. Bibliothèques à installer

### Bibliothèques externes (à télécharger)

| Nom d'import dans le code | Paquet à installer (`pip`) | Rôle dans le projet |
|---------------------------|----------------------------|---------------------|
| `flask`                   | `flask`                    | Serveur web, routes, templates HTML |
| `bs4`                     | `beautifulsoup4`           | Extraction du texte des fichiers EPUB (HTML) |
| `nltk`                    | `nltk`                     | Tokenisation, mots vides arabes, bigrammes, fréquences |
| `arabic_reshaper`         | `arabic-reshaper`          | Reformatage des lettres arabes pour l'affichage |
| `bidi`                    | `python-bidi`              | Affichage de droite à gauche (RTL) |
| `matplotlib`              | `matplotlib`               | Histogrammes, heatmaps, matrices de confusion |
| `wordcloud`               | `wordcloud`                | Nuages de mots |
| `PIL`                     | `Pillow`                   | Détection du support `raqm` pour le texte arabe |
| `numpy`                   | `numpy`                    | Calcul matriciel et vecteurs |
| `sklearn`                 | `scikit-learn`             | Classifieurs, découpage train/test, métriques |
| `gensim`                  | `gensim`                   | Modèles Word2Vec et FastText |

### Installation en une seule commande

```bash
pip install flask beautifulsoup4 nltk arabic-reshaper python-bidi matplotlib wordcloud Pillow numpy scikit-learn gensim
```

### Ou avec un fichier `requirements.txt`

Créer un fichier `requirements.txt` contenant :

```
flask
beautifulsoup4
nltk
arabic-reshaper
python-bidi
matplotlib
wordcloud
Pillow
numpy
scikit-learn
gensim
```

puis lancer :

```bash
pip install -r requirements.txt
```

### Bibliothèques standard de Python (rien à installer)

`os`, `re`, `json`, `zipfile`, `posixpath`, `xml.etree.ElementTree`, `collections`, `functools`, `math`, `textwrap`

---

## 4. Données NLTK

Les mots vides arabes (`stopwords`) sont téléchargés **automatiquement** au premier lancement. Pour les télécharger à l'avance :

```bash
python -m nltk.downloader stopwords
```

---

## 5. Structure du projet

```
projet/
├── app.py
├── requirements.txt
├── templates/
│   ├── index.html
│   ├── analysis.html
│   ├── lexical.html
│   ├── classification.html
│   ├── histogramme.html
│   └── message.html
├── static/
│   └── plots/            # créé automatiquement (images générées)
└── uploads/              # créé automatiquement
    ├── psychologie/
    ├── economie/
    ├── science/
    ├── politique/
    ├── histoire/
    ├── travel_literature/
    ├── kids_stories/
    └── arts/
```

Le dossier `templates/` doit contenir les 6 fichiers HTML listés ci-dessus : l'application en a besoin pour s'afficher. Les dossiers `uploads/` et `static/plots/` sont créés automatiquement au démarrage.

---

## 6. Lancer l'application

```bash
python app.py
```

Puis ouvrir dans le navigateur : **http://127.0.0.1:5000**

### Utilisation

1. Télécharger le corpus (lien de la section 1).
2. Sur la page d'accueil, importer les livres (`.epub` ou `.txt`) dans chacun des 8 thèmes.
3. Consulter les pages **Statistiques**, **Lexical**, **Histogrammes** et **Classification**.

---

## 7. Remarques

- **Premier calcul long** : l'entraînement de Word2Vec et FastText peut prendre du temps. Les résultats sont ensuite mis en cache (`classification_cache.json` et `static/plots/histogramme_cache.json`). Supprimer ces fichiers pour forcer un nouveau calcul.
- **Compatibilité NumPy / gensim** : si une erreur apparaît au lancement avec `gensim`, installer des versions compatibles, par exemple `pip install "numpy<2" "scipy<1.14" gensim`.
- **Affichage de l'arabe** : si les lettres s'affichent mal dans les graphiques, vérifier que `arabic-reshaper` et `python-bidi` sont bien installés.
- **Erreur d'import `bidi.algorithm`** : selon la version de `python-bidi`, essayer `pip install python-bidi==0.4.2`.

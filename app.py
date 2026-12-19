import os
import re
import json
import zipfile
import posixpath
import xml.etree.ElementTree as ET
from collections import Counter
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager
import nltk
import arabic_reshaper
from bidi.algorithm import get_display
from bs4 import BeautifulSoup
from PIL import features
from flask import Flask, render_template, request, redirect, url_for
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from wordcloud import WordCloud
import math
import numpy as np
from gensim.models import FastText
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

BASE = os.path.dirname(os.path.abspath(__file__))
UPLOADS = os.path.join(BASE, "uploads")
PLOTS = os.path.join(BASE, "static", "plots")

# ---------- Les huit thèmes ----------
THEMES = {
    "psychologie": "علم_النفس",
    "economie": "اقتصاد",
    "science": "علوم",
    "politique": "سياسة",
    "histoire": "تاريخ",
    "travel_literature": "أدب_الرحلات",
    "kids_stories": "قصص_الأطفال",
    "arts": "فنون",
}

# ---------- Noms des thèmes ----------
NOMS = {
    "psychologie": "Psychologie",
    "economie": "Économie",
    "science": "Science",
    "politique": "Politique",
    "histoire": "Histoire",
    "travel_literature": "Littérature de voyage",
    "kids_stories": "Histoires pour enfants",
    "arts": "Arts",
}

# ---------- Couleurs des thèmes ----------
COULEURS = {
    "psychologie": "#f43f5e",
    "economie": "#0ea5e9",
    "science": "#10b981",
    "politique": "#8b5cf6",
    "histoire": "#f59e0b",
    "travel_literature": "#06b6d4",
    "kids_stories": "#f97316",
    "arts": "#d946ef",
}

# ---------- Création des dossiers ----------
os.makedirs(PLOTS, exist_ok=True)

for theme in THEMES:
    os.makedirs(os.path.join(UPLOADS, theme), exist_ok=True)

# ---------- Extraction des livres EPUB ----------
def extraire_livre(source):
    """Retourne le texte du livre et son titre, dans l'ordre du spine EPUB."""
    ns = {
        "c": "urn:oasis:names:tc:opendocument:xmlns:container",
        "opf": "http://www.idpf.org/2007/opf",
    }
    chapitres = []

    with zipfile.ZipFile(source) as z:
        # Extraction du vrai titre depuis les métadonnées du fichier EPUB.
        titre = lire_titre_epub(z)

        chemin_opf = ET.fromstring(
            z.read("META-INF/container.xml")
        ).find(".//c:rootfile", ns).attrib["full-path"]

        opf = ET.fromstring(z.read(chemin_opf))

        manifest = {
            item.get("id"): item
            for item in opf.findall(".//opf:manifest/opf:item", ns)
        }

        for ref in opf.findall("opf:spine/opf:itemref", ns):
            item = manifest.get(ref.get("idref"))

            if item is None or item.get("media-type") not in (
                "application/xhtml+xml",
                "text/html",
            ):
                continue

            chemin = posixpath.normpath(
                posixpath.join(
                    posixpath.dirname(chemin_opf),
                    item.get("href"),
                )
            )

            if chemin not in z.namelist():
                continue

            soup = BeautifulSoup(z.read(chemin), "html.parser")

            for element in soup.select("script, style, nav, header, footer"):
                element.decompose()

            textes = (
                element.get_text(" ", strip=True)
                for element in soup.find_all(["h1", "h2", "h3", "h4", "p"])
            )
            contenu = "\n\n".join(t for t in textes if len(t) > 2)

            if contenu:
                chapitres.append(
                    f"\n\n========== CHAPITRE {len(chapitres) + 1} ==========\n\n{contenu}"
                )

    return "\n".join(chapitres), titre


# ---------- Pretraitement ----------
EXTRA = """هنداوي مؤسسة الناشر ترجمة مراجعة تأليف كانت يكون يمكن تكون عندما وقد فقد قال قالت وكان انني لكنها نفسه كنت وقال شيء بان سبيل المثال وفي انها ربما وعلي عليها كنت اليه لان وهم انه ان كان يكن
وهي وهو كما حيث ذلك هذه هذا تلك هناك هنا كل بعض احد اخرى اخري ايضا فقط جدا اما لكن بل ثم بعد قبل بين
عند منذ حول خلال وكانت وليس يتم ولقد ولم كانوا وانما وهكذا""".split()

CHAPITRE = re.compile(r"^=+\s*CHAPITRE\s+\d+\s*=+$", re.MULTILINE)
PARASITE = re.compile(
    r"هنداوي|hindawi|https?://|www\.|@|حقوق النشر|جميع الحقوق|الترقيم الدولي|تصميم الغلاف|قائمة الصور|قائمة الجداول",
    re.I,
)
TOK = nltk.RegexpTokenizer(r"[\u0621-\u064A]+")


def normaliser(t):
    t = re.sub(r"[\u064B-\u0652\u0670]", "", t).replace("\u0640", "")
    t = re.sub("[إأآٱ]", "ا", t)
    return t.replace("ى", "ي").replace("ة", "ه")


@lru_cache(maxsize=1)
def mots_vides():
    try:
        liste = stopwords.words("arabic")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        liste = stopwords.words("arabic")

    return {normaliser(w) for w in list(liste) + EXTRA}


def tokeniser(texte):
    t = CHAPITRE.sub(" ", texte)
    t = "\n".join(l for l in t.split("\n") if not PARASITE.search(l))
    t = re.sub(r"https?://\S+", " ", normaliser(t))
    t = re.sub(r"[^\u0621-\u064A\s]", " ", t)

    vides = mots_vides()
    return [w for w in TOK.tokenize(t) if w not in vides and len(w) >= 2]

#=========================================================================================
#creation de ficher texte avec le nom de vrai livre (titre.txt) 

#recuperer la liste des fichiers TXT
def fichiers(theme):
    dossier = os.path.join(UPLOADS, theme)
    if not os.path.isdir(dossier):
        return []

    return sorted(
        f for f in os.listdir(dossier)
        if f.lower().endswith(".txt")
    )

#transformer le titre en nom de fichier.txt
def nom_propre(titre, nom_original):
    """Nettoie le titre pour qu'il puisse être utilisé comme nom de fichier."""
    titre = (titre or "").strip()
    titre = re.sub(r'[\\/:*?"<>|\x00-\x1f]', " ", titre)
    titre = re.sub(r"\s+", " ", titre).strip(" ._-")

    if not titre:
        titre = os.path.splitext(os.path.basename(nom_original))[0]

    return titre[:120] or "Livre"


def titre_depuis_texte(texte):
    """Cherche un titre probable dans les premières lignes d'un fichier TXT."""
    lignes = [re.sub(r"\s+", " ", ligne).strip() for ligne in texte.splitlines()]

    for ligne in lignes[:20]:
        ligne = ligne.strip(" -*_=#")

        if (
            3 <= len(ligne) <= 120
            and not re.match(r"^(الفصل|الباب|chapter)\b", ligne, re.I)
            and not re.fullmatch(r"[\d\W_]+", ligne)
        ):
            return ligne

    return ""


def lire_titre_epub(archive):
    """Lit le vrai titre dans les métadonnées EPUB (élément dc:title / title)."""
    ns = {
        "c": "urn:oasis:names:tc:opendocument:xmlns:container",
    }

    container = ET.fromstring(archive.read("META-INF/container.xml"))
    rootfile = container.find(".//c:rootfile", ns)

    if rootfile is None:
        return ""

    chemin_opf = rootfile.attrib.get("full-path")
    if not chemin_opf:
        return ""

    opf = ET.fromstring(archive.read(chemin_opf))

    # Priorité à dc:title, puis à tout élément dont le nom local est "title".
    for element in opf.iter():
        if element.tag.split("}")[-1].lower() == "title":
            if element.text and element.text.strip():
                return re.sub(r"\s+", " ", element.text).strip()

    return ""


def lire_titre_enregistre(chemin_txt, texte):
    """Récupère le titre sauvegardé """
    chemin_meta = os.path.splitext(chemin_txt)[0] + ".json"

    if os.path.isfile(chemin_meta):
        try:
            with open(chemin_meta, encoding="utf-8") as fichier_meta:
                donnees = json.load(fichier_meta)
            titre = donnees.get("titre", "")
            if titre:
                return titre
        except (OSError, json.JSONDecodeError):
            pass
    return titre_depuis_texte(texte) or os.path.splitext(os.path.basename(chemin_txt))[0]

#==========================================================================================
@lru_cache(maxsize=1)
#charge les livres et appliquer tokenisation
def corpus():
    livres = []

    for theme in THEMES:
        for fichier in fichiers(theme):
            chemin = os.path.join(UPLOADS, theme, fichier)

            with open(chemin, encoding="utf-8") as fh:
                brut = fh.read()

            tokens = tokeniser(brut)
            titre = lire_titre_enregistre(chemin, brut)

            if tokens:
                livres.append({
                    "theme": theme,
                    "nom": titre,
                    "titre": titre,
                    "fichier": fichier,
                    "brut": brut,
                    "tokens": tokens,
                })

    return livres

# recupere token d'un theme.
def tokens_theme(theme):
    return [
        mot
        for livre in corpus()
        if livre["theme"] == theme
        for mot in livre["tokens"]
    ]
#==========================================================================
# affichage arabe dans Matplotlib.
def ar(mot):
    if matplotlib.__version_info__ >= (3, 11):
        return mot
    return get_display(arabic_reshaper.reshape(mot))

#affichage arabe dans WordCloud
def ar_nuage(mot):
    return mot if features.check("raqm") else get_display(arabic_reshaper.reshape(mot))

#========================================================================================
#application flask
@app.context_processor
def commun():
    return {"NOMS": NOMS}


def vide():
    return render_template(
        "message.html",
        titre="Corpus incomplet",
        texte="Chargez des livres dans les six thèmes depuis la page d’accueil.",
    )


def pret():
    # Chaque thème doit contenir au moins un livre exploitable.
    return all(tokens_theme(theme) for theme in THEMES)


# ---------- Routes principales ----------
#page d'acceuil
@app.route("/")
def index():
    return render_template(
        "index.html",
        nb={theme: len(fichiers(theme)) for theme in THEMES},
        erreurs=request.args.get("erreurs", 0, int),
        current_page="home",
    )


@app.route("/upload/<theme>", methods=["POST"])
def upload(theme):
    if theme not in THEMES:
        return redirect(url_for("index"))

    erreurs = 0

    for fichier in request.files.getlist("files"):
        nom_fichier = os.path.basename(fichier.filename.replace("\\", "/"))
        nom, ext = os.path.splitext(nom_fichier)

        if not nom_fichier:
            continue

        try:
            if ext.lower() == ".epub":
                #  Extraire le contenu du livre.
                texte, titre_epub = extraire_livre(fichier.stream)

                #  Le titre des métadonnées EPUB est prioritaire.
                titre = titre_epub or titre_depuis_texte(texte)

            elif ext.lower() == ".txt":
                texte = fichier.read().decode("utf-8-sig")
                titre = titre_depuis_texte(texte)

            else:
                continue

            if not texte.strip():
                raise ValueError("Livre vide")

            # Si aucun titre n'est trouvé, on conserve le nom d'origine en dernier recours.
            titre = (titre or nom).strip()
            nom_livre = nom_propre(titre, nom_fichier)

            dossier = os.path.join(UPLOADS, theme)
            base = nom_livre
            destination = os.path.join(dossier, base + ".txt")

            # Gérer les doublons sans écraser un livre déjà importé.
            numero = 2
            while os.path.exists(destination):
                destination = os.path.join(dossier, f"{base} ({numero}).txt")
                numero += 1

            # Enregistrer le texte.
            with open(destination, "w", encoding="utf-8") as out:
                out.write(texte)

            #  Enregistrer le vrai titre séparément, sans le modifier.
            chemin_meta = os.path.splitext(destination)[0] + ".json"
            with open(chemin_meta, "w", encoding="utf-8") as fichier_meta:
                json.dump(
                    {"titre": titre},
                    fichier_meta,
                    ensure_ascii=False,
                    indent=2,
                )

        except Exception as e:
            print("Erreur :", fichier.filename, e)
            erreurs += 1

    corpus.cache_clear()
    return redirect(url_for("index", erreurs=erreurs))


@app.route("/vider", methods=["POST"])
def vider():
    for theme in THEMES:
        for fichier in fichiers(theme):
            chemin = os.path.join(UPLOADS, theme, fichier)
            os.remove(chemin)

            # Supprimer aussi les métadonnées du livre correspondant.
            chemin_meta = os.path.splitext(chemin)[0] + ".json"
            if os.path.isfile(chemin_meta):
                os.remove(chemin_meta)

    corpus.cache_clear()
    return redirect(url_for("index"))

#====================================================================================
from nltk import FreqDist
# page de l' Analyse et statistiques ----------
@app.route("/analyze")
def analyze():
    if not pret():
        return vide()

    stats = {}

    for theme in THEMES:
        livres = [livre for livre in corpus() if livre["theme"] == theme]
        tokens = tokens_theme(theme)
        freq = FreqDist(tokens)
        hap = freq.hapaxes()
        stats[theme] = {
            "livres": len(livres),
            "avant": sum(len(livre["brut"].split()) for livre in livres),
            "apres": len(tokens),
            "vocab": len(set(tokens)),
            "ex_avant": " ".join(livres[0]["brut"].split()[:30]),
            "ex_apres": " ".join(livres[0]["tokens"][:30]),
            "top": freq.most_common(30),
            "bigrammes": Counter(nltk.bigrams(tokens)).most_common(15),
            "hapax": hap[:30],
            "nombre hapax": len(hap),
            # Détail de chaque livre pour afficher son vrai nom dans les statistiques.
            "details_livres": [
                {
                    "nom": livre["nom"],
                    "avant": len(livre["brut"].split()),
                    "apres": len(livre["tokens"]),
                    "vocab": len(set(livre["tokens"])),
                }
                for livre in livres
            ],
        }

    return render_template(
        "analysis.html",
        stats=stats,
        current_page="stats",
    )
#==========================================================================================
#page de lexical
@app.route("/lexical")
def lexical():
    if not pret():
        return vide()

    lignes = []

    for livre in corpus():
        freq = Counter(livre["tokens"])
        lignes.append({
            "theme": livre["theme"],
            "nom": livre["nom"],
            "taille": len(livre["tokens"]),
            "vocab": len(freq),
            "richesse": round(len(livre["tokens"]) / len(set(livre["tokens"])), 2) if livre["tokens"] else 0,
            "hapax": sum(compte == 1 for compte in freq.values()),
        })

    # Un terme représentatif par thème pour comparer les fréquences.
    mots = [
        "النفس",
        "الاقتصاد",
        "العلم",
        "السياسه",
        "التاريخ",
        "الرحلات",
        "الاطفال",
        "الفنون"
    ]

    frequences = {
        theme: Counter(tokens_theme(theme))
        for theme in THEMES
    }

    comparaison = [
        (mot, [frequences[theme][mot] for theme in THEMES])
        for mot in mots
    ]

    return render_template(
        "lexical.html",
        lignes=lignes,
        comparaison=comparaison,
        current_page="lexical",
    )


# =====================================================================
# CLASSIFICATION : FONCTIONS DE VECTORISATION, CACHE ET ROUTE
# =====================================================================


# ---------- Vectorisation manuelle (BoW et TF-IDF) ----------

def construire_vocabulaire(corpus, max_features=10000):

    frequences = Counter(
        mot
        for doc in corpus
        for mot in doc
    )

    mots = [
        mot for mot, compte in frequences.most_common(max_features)
    ]

    vocabulaire = {
        mot: i
        for i, mot in enumerate(mots)
    }

    return vocabulaire


def bow_vectoriser(doc, vocabulaire):

    vecteur = np.zeros(len(vocabulaire))

    for mot, compte in Counter(doc).items():

        if mot in vocabulaire:
            vecteur[vocabulaire[mot]] = compte

    return vecteur


def bow_vectoriser_corpus(corpus, vocabulaire):

    matrice = [
        bow_vectoriser(doc, vocabulaire)
        for doc in corpus
    ]

    return np.array(matrice)


def calculer_idf(corpus, vocabulaire):

    N = len(corpus)

    # Nombre de documents contenant chaque mot
    # (set => une seule comptabilisation par document, calcul rapide)
    nb_docs = Counter()

    for doc in corpus:
        nb_docs.update(set(doc))

    idf = {}

    for mot in vocabulaire:
        nt = nb_docs[mot]
        idf[mot] = math.log(N / (nt + 1))

    return idf


def tf_idf_vectoriser(doc, vocabulaire, idf):

    vecteur = [0.0] * len(vocabulaire)

    nd = len(doc)

    if nd == 0:
        return vecteur

    frequences = Counter(doc)

    for mot, compte in frequences.items():

        if mot in vocabulaire:

            position = vocabulaire[mot]

            tf = compte / nd

            vecteur[position] = tf * idf[mot]

    return vecteur


def tf_idf_vectoriser_corpus(corpus, vocabulaire, idf):

    matrice = []

    for doc in corpus:

        vecteur = tf_idf_vectoriser(
            doc,
            vocabulaire,
            idf
        )

        matrice.append(vecteur)

    return np.array(matrice)


# ---------- FastText + TF-IDF ----------

def fasttext_train(docs, dim=100, window=5, epochs=20):

    model = FastText(
        sentences=docs,
        vector_size=dim,
        window=window,
        min_count=1,
        sg=1,
        epochs=epochs,
        min_n=3,
        max_n=6,
        seed=42,
        workers=1
    )

    return model


def fasttext_compute_df(docs):

    df = {}

    for doc in docs:

        mots_uniques = set(doc)

        for word in mots_uniques:

            if word in df:
                df[word] += 1

            else:
                df[word] = 1

    return df


def fasttext_calculer_idf(word, df, n_docs):

    count = df.get(word, 0)

    idf = math.log(
        (1 + n_docs) / (1 + count)
    ) + 1

    return idf


def fasttext_doc_vector(doc, model, df, n_docs, dim):

    total = np.zeros(dim)

    weight_sum = 0.0

    counts = Counter(doc)

    nombre_mots = len(doc)

    if nombre_mots == 0:
        return total

    for word, count in counts.items():

        try:

            # Vecteur FastText du mot
            vec = model.wv[word]

        except KeyError:

            continue

        # Calcul TF
        tf = count / nombre_mots

        # Calcul IDF
        idf = fasttext_calculer_idf(
            word,
            df,
            n_docs
        )

        # Poids TF-IDF
        weight = tf * idf

        # Accumulation des vecteurs pondérés
        total += weight * vec

        weight_sum += weight

    # Moyenne pondérée
    if weight_sum > 0:

        total = total / weight_sum

    return total


def fasttext_docs_to_matrix(docs, model, df, n_docs, dim):

    rows = []

    for doc in docs:

        vecteur = fasttext_doc_vector(
            doc,
            model,
            df,
            n_docs,
            dim
        )

        rows.append(vecteur)

    return np.array(rows).reshape(len(docs), dim)


def fasttext_oov_stats(docs, info):

    model = info["model"]

    vocab = model.wv.key_to_index

    tokens = []

    for doc in docs:
        tokens.extend(doc)

    types = set(tokens)

    if not tokens:

        return {
            "total_tokens": 0,
            "total_types": 0,
            "oov_tokens": 0,
            "oov_types": 0,
            "oov_token_rate": 0,
            "oov_type_rate": 0,
            "oov_representable": 0,
            "oov_representable_rate": 0
        }

    # Mots OOV en nombre d'occurrences
    oov_tokens = sum(
        1 for word in tokens
        if word not in vocab
    )

    # Mots OOV distincts
    oov_words = [
        word for word in types
        if word not in vocab
    ]

    oov_types = len(oov_words)

    # Vérifier si FastText peut produire un vecteur
    oov_representable = 0

    for word in oov_words:

        try:

            vec = model.wv[word]

            if np.linalg.norm(vec) > 0:

                oov_representable += 1

        except KeyError:

            pass

    if oov_types > 0:

        representable_rate = (
            oov_representable / oov_types
        ) * 100

    else:

        representable_rate = 0

    return {

        "total_tokens": len(tokens),

        "total_types": len(types),

        "oov_tokens": oov_tokens,

        "oov_types": oov_types,

        "oov_token_rate": round(
            (oov_tokens / len(tokens)) * 100, 2
        ),

        "oov_type_rate": round(
            (oov_types / len(types)) * 100, 2
        ),

        "oov_representable": oov_representable,

        "oov_representable_rate": round(
            representable_rate, 2
        )
    }


# ---------- CLASSIFICATION : 4 REPRESENTATIONS ET 5 CLASSIFIEURS ----------

# Cache : l'entrainement Word2Vec / FastText est long, on ne le refait
# que si le corpus change (ajout / suppression de livres).
_CACHE_CLASSIFICATION = {}


@app.route("/classification")
def classification():

    from gensim.models import Word2Vec

    livres = corpus()

    # --------------------------------------------------
    # 1. GROUPES ET REPRESENTATIONS TEXTUELLES
    # --------------------------------------------------

    GROUPES = {
        "Comptage de mots": ["science", "politique"],
        "TF-IDF": ["economie", "psychologie"],
        "Word2Vec": ["kids_stories", "arts"],
        "FastText + TF-IDF": ["travel_literature", "histoire"]
    }

    # --------------------------------------------------
    # 2. VERIFICATION DU CORPUS (au moins 5 livres / theme)
    # --------------------------------------------------

    insuffisants = {}

    for methode, themes_groupe in GROUPES.items():

        for theme in themes_groupe:

            nombre = sum(
                livre["theme"] == theme
                for livre in livres
            )

            if nombre < 5:
                insuffisants[NOMS[theme]] = nombre

    if insuffisants:

        details = ", ".join(
            f"{nom}: {nombre}/5"
            for nom, nombre in insuffisants.items()
        )

        return render_template(
            "message.html",
            titre="Pas assez de livres",
            texte=(
                "Il faut au moins 5 livres par thème "
                "pour effectuer la classification. "
                + details
            )
        )

    # --------------------------------------------------
    # 3. CACHE (change des que le corpus change)
    # --------------------------------------------------

    cle = tuple(
        (livre["theme"], livre["fichier"], len(livre["tokens"]))
        for livre in livres
    )

    # Cache disque : survit aux redémarrages du serveur
    # (supprimer classification_cache.json pour forcer le recalcul).
    fichier_cache = os.path.join(BASE, "classification_cache.json")

    if cle not in _CACHE_CLASSIFICATION and os.path.isfile(fichier_cache):
        try:
            with open(fichier_cache, encoding="utf-8") as f:
                memo = json.load(f)

            if memo.get("cle") == [list(x) for x in cle]:
                _CACHE_CLASSIFICATION.clear()
                _CACHE_CLASSIFICATION[cle] = memo["donnees"]
                print("[classification] résultats rechargés depuis le disque")
        except (OSError, ValueError, KeyError):
            pass

    if cle in _CACHE_CLASSIFICATION:

        print("[classification] cache utilisé")

        return render_template(
            "classification.html",
            current_page="classification",
            **_CACHE_CLASSIFICATION[cle]
        )

    print("[classification] calcul complet (aucun cache valide)")

    # --------------------------------------------------
    # 4. LES CINQ CLASSIFIEURS
    # --------------------------------------------------

    def creer_modeles():

        return {
            "SVM": SVC(
                kernel="linear",
                C=1
            ),

            "Arbre de décision": DecisionTreeClassifier(
                random_state=42
            ),

            "Forêt aléatoire": RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),

            "KNN": KNeighborsClassifier(
                n_neighbors=3,
                metric="cosine",
                weights="distance",
                algorithm="brute"
            ),

            "Régression logistique": LogisticRegression(
                max_iter=2000,
                random_state=42
            )
        }

    # gensim ignore tout ce qui dépasse 10 000 mots dans une phrase :
    # on découpe donc chaque livre en blocs pour l'entraînement.
    def decouper(corpus_docs, taille=1000):

        blocs = []

        for doc in corpus_docs:
            for debut in range(0, len(doc), taille):
                blocs.append(doc[debut:debut + taille])

        return blocs

    # --------------------------------------------------
    # 5. INITIALISATION DES RESULTATS
    # --------------------------------------------------

    resultats = {}
    meilleurs = {}
    matrices = {}
    predictions = {}
    representations = {}

    # --------------------------------------------------
    # 6. TRAITEMENT DES QUATRE GROUPES
    # --------------------------------------------------

    for methode, themes_groupe in GROUPES.items():

        # Sélection des livres des deux thèmes
        livres_groupe = [
            livre for livre in livres
            if livre["theme"] in themes_groupe
        ]

        # Documents, classes et vrais titres des livres
        docs = [livre["tokens"] for livre in livres_groupe]
        y = [livre["theme"] for livre in livres_groupe]
        noms_livres = [livre["nom"] for livre in livres_groupe]

        # --------------------------------------------------
        # 7. SEPARATION ENTRAINEMENT / TEST
        # --------------------------------------------------

        tr, te = train_test_split(
            np.arange(len(docs)),
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        y_train = [y[i] for i in tr]
        y_test = [y[i] for i in te]

        corpus_train = [docs[i] for i in tr]
        corpus_test = [docs[i] for i in te]

        stats_oov = None

        # --------------------------------------------------
        # 8. REPRESENTATION TEXTUELLE
        # --------------------------------------------------

        # A. COMPTAGE DE MOTS : SCIENCE ET POLITIQUE

        if methode == "Comptage de mots":

            vocabulaire = construire_vocabulaire(
                corpus_train,
                max_features=10000
            )

            X_train = bow_vectoriser_corpus(
                corpus_train,
                vocabulaire
            )

            X_test = bow_vectoriser_corpus(
                corpus_test,
                vocabulaire
            )

        # B. TF-IDF : ECONOMIE ET PSYCHOLOGIE

        elif methode == "TF-IDF":

            vocabulaire = construire_vocabulaire(
                corpus_train,
                max_features=10000
            )

            idf = calculer_idf(
                corpus_train,
                vocabulaire
            )

            X_train = tf_idf_vectoriser_corpus(
                corpus_train,
                vocabulaire,
                idf
            )

            X_test = tf_idf_vectoriser_corpus(
                corpus_test,
                vocabulaire,
                idf
            )

        # C. WORD2VEC : KIDS_STORIES ET ARTS

        elif methode == "Word2Vec":

            # Apprentissage sur les livres d'entraînement uniquement
            w2v = Word2Vec(
                sentences=decouper(corpus_train),
                vector_size=100,
                window=5,
                min_count=1,
                workers=1,
                sg=1,
                seed=42,
                epochs=20
            )

            # Vecteur moyen des mots connus du livre
            def representation_word2vec(tokens):

                vecteurs = [
                    w2v.wv[mot]
                    for mot in tokens
                    if mot in w2v.wv
                ]

                if not vecteurs:
                    return np.zeros(100)

                return np.mean(vecteurs, axis=0)

            X_train = np.array([
                representation_word2vec(doc)
                for doc in corpus_train
            ])

            X_test = np.array([
                representation_word2vec(doc)
                for doc in corpus_test
            ])

        # D. FASTTEXT + TF-IDF : TRAVEL_LITERATURE ET HISTOIRE

        else:

            dim = 100

            # FastText appris sur les livres d'entraînement uniquement
            modele_ft = fasttext_train(
                decouper(corpus_train),
                dim=dim,
                epochs=20
            )

            # DF calculé sur les livres entiers d'entraînement
            df_ft = fasttext_compute_df(corpus_train)
            n_docs_ft = len(corpus_train)

            info_ft = {
                "model": modele_ft,
                "df": df_ft,
                "n_docs": n_docs_ft,
                "dim": dim
            }

            # Moyenne des vecteurs FastText pondérée par TF-IDF
            X_train = fasttext_docs_to_matrix(
                corpus_train, modele_ft, df_ft, n_docs_ft, dim
            )

            X_test = fasttext_docs_to_matrix(
                corpus_test, modele_ft, df_ft, n_docs_ft, dim
            )

            # Statistiques des mots hors vocabulaire (livres de test)
            stats_oov = fasttext_oov_stats(corpus_test, info_ft)

        dimensions = X_train.shape[1]

        # --------------------------------------------------
        # 9. ENTRAINEMENT DES CINQ CLASSIFIEURS
        # --------------------------------------------------

        resultats[methode] = {}
        matrices[methode] = {}
        predictions[methode] = {}

        for nom_modele, modele in creer_modeles().items():

            modele.fit(X_train, y_train)

            pred = modele.predict(X_test)

            resultats[methode][nom_modele] = {

                "accuracy": accuracy_score(y_test, pred),

                "precision": precision_score(
                    y_test, pred,
                    average="macro", zero_division=0
                ),

                "recall": recall_score(
                    y_test, pred,
                    average="macro", zero_division=0
                ),

                "f1": f1_score(
                    y_test, pred,
                    average="macro", zero_division=0
                )
            }

            # Matrice de confusion 2 x 2
            matrices[methode][nom_modele] = confusion_matrix(
                y_test,
                pred,
                labels=themes_groupe
            ).tolist()

            # Prédictions avec les vrais noms EPUB
            predictions[methode][nom_modele] = [
                {
                    "nom": noms_livres[te[j]],
                    "reel": NOMS[y_test[j]],
                    "prediction": NOMS[pred[j]],
                    "correct": bool(y_test[j] == pred[j])
                }
                for j in range(len(te))
            ]

        # --------------------------------------------------
        # 10. MEILLEUR CLASSIFIEUR (selon le F1 macro)
        # --------------------------------------------------

        meilleurs[methode] = max(
            resultats[methode],
            key=lambda nom: resultats[methode][nom]["f1"]
        )

        # --------------------------------------------------
        # 11. INFORMATIONS SUR LA REPRESENTATION
        # --------------------------------------------------

        representations[methode] = {
            "themes": themes_groupe,
            "train": len(tr),
            "test": len(te),
            "dimensions": dimensions,
            "oov": stats_oov   # None sauf pour FastText + TF-IDF
        }

    # --------------------------------------------------
    # 12. MISE EN CACHE ET AFFICHAGE
    # --------------------------------------------------

    donnees = dict(
        resultats=resultats,
        meilleurs=meilleurs,
        matrices=matrices,
        predictions=predictions,
        representations=representations,
        groupes=GROUPES,
        themes=THEMES,
        noms=NOMS
    )

    _CACHE_CLASSIFICATION.clear()
    _CACHE_CLASSIFICATION[cle] = donnees

    try:
        with open(fichier_cache, "w", encoding="utf-8") as f:
            json.dump(
                {"cle": [list(x) for x in cle], "donnees": donnees},
                f,
                ensure_ascii=False,
                default=lambda o: o.item() if hasattr(o, "item") else str(o),
            )
    except OSError:
        pass

    return render_template(
        "classification.html",
        current_page="classification",
        **donnees
    )

# ---------- Histogrammes, nuages de mots et comparaison des modèles ----------
@app.route("/histogramme")
def histogramme():
    if not pret():
        return vide()

    import textwrap

    # ------------------------------------------------------
    # CACHE DISQUE : si le corpus n'a pas changé et que toutes les images
    # existent, on réaffiche directement la page (aucun calcul).
    # Il survit aux redémarrages du serveur. Pour forcer le recalcul,
    # supprimer static/plots/histogramme_cache.json.
    # ------------------------------------------------------
    livres = corpus()
    cle = tuple(
        (livre["theme"], livre["fichier"], len(livre["tokens"]))
        for livre in livres
    )
    cle_json = [list(x) for x in cle]
    fichier_cache = os.path.join(PLOTS, "histogramme_cache.json")

    if os.path.isfile(fichier_cache):
        try:
            with open(fichier_cache, encoding="utf-8") as f:
                memo = json.load(f)

            ctx = memo["contexte"]
            attendus = list(ctx["images"]) + [
                g["fichier"]
                for sec in (ctx["comparaison"] or {}).get("sections", [])
                for g in sec["images"]
            ]

            if memo.get("cle") == cle_json and all(
                os.path.isfile(os.path.join(PLOTS, n)) for n in attendus
            ):
                return render_template(
                    "histogramme.html",
                    current_page="histogramme",
                    **ctx,
                )
        except (OSError, ValueError, KeyError, TypeError):
            pass

    police = matplotlib.font_manager.findfont("DejaVu Sans")
    images = []

    # ======================================================
    # PARTIE 1 : histogrammes de fréquence et nuages de mots
    # (inchangée)
    # ======================================================
    for theme in THEMES:
        freq = Counter(tokens_theme(theme))
        top = freq.most_common(20)

        plt.figure(figsize=(12, 5))
        plt.bar(
            [ar(mot) for mot, _ in top],
            [compte for _, compte in top],
            color=COULEURS[theme],
        )
        plt.title(f"Les 20 mots les plus fréquents : {NOMS[theme]}")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(
            os.path.join(PLOTS, f"freq_{theme}.png"),
            dpi=150,
        )
        plt.close()

        if freq:
            WordCloud(
                font_path=police,
                width=1200,
                height=600,
                background_color="white",
            ).generate_from_frequencies(
                {
                    ar_nuage(mot): compte
                    for mot, compte in freq.most_common(200)
                }
            ).to_file(
                os.path.join(PLOTS, f"nuage_{theme}.png")
            )

        images.extend([
            f"freq_{theme}.png",
            f"nuage_{theme}.png",
        ])

    total_tokens = sum(len(tokens_theme(theme)) for theme in THEMES)

    # ======================================================
    # PARTIE 2 : comparaison 4 représentations x 5 classifieurs
    # ======================================================
    # Les résultats viennent du cache de la route /classification.
    # S'ils n'existent pas encore pour le corpus actuel, on appelle
    # classification() une fois : elle entraîne les modèles et remplit
    # _CACHE_CLASSIFICATION (le premier affichage peut donc être long).
    comparaison = None
    erreur_comparaison = None
    echec = False

    if cle not in _CACHE_CLASSIFICATION:
        try:
            classification()
        except Exception as e:
            erreur_comparaison = f"Erreur pendant la classification : {e}"
            echec = True

    donnees = _CACHE_CLASSIFICATION.get(cle)

    if donnees is None and erreur_comparaison is None:
        erreur_comparaison = (
            "Il faut au moins 5 livres par thème de classification "
            "pour afficher la comparaison des représentations et des classifieurs."
        )

    if donnees:
        resultats = donnees["resultats"]
        matrices = donnees["matrices"]
        infos = donnees["representations"]

        reps = list(resultats)                    # les 4 représentations
        clfs = list(resultats[reps[0]])           # les 5 classifieurs

        METRIQUES = {
            "accuracy": "Accuracy",
            "precision": "Précision (macro)",
            "recall": "Rappel (macro)",
            "f1": "F1-score (macro)",
        }
        COUL_REP = ["#0ea5e9", "#10b981", "#f59e0b", "#d946ef"]
        COUL_MET = ["#6366f1", "#0ea5e9", "#10b981", "#f59e0b"]

        def etiquette(texte, largeur=12):
            return "\n".join(textwrap.wrap(texte, largeur)) or texte

        def barres_groupees(categories, series, valeurs, titre, fichier, couleurs):
            """valeurs[serie][categorie] est un score entre 0 et 1."""
            x = np.arange(len(categories))
            largeur = 0.8 / len(series)

            fig, ax = plt.subplots(figsize=(13, 5.5))

            for i, serie in enumerate(series):
                notes = [valeurs[serie][c] * 100 for c in categories]
                barres = ax.bar(
                    x + (i - (len(series) - 1) / 2) * largeur,
                    notes,
                    largeur,
                    label=serie,
                    color=couleurs[i % len(couleurs)],
                )
                ax.bar_label(barres, fmt="%.1f", fontsize=7, padding=2)

            ax.set_xticks(x)
            ax.set_xticklabels([etiquette(c) for c in categories])
            ax.set_yticks(range(0, 101, 20))
            ax.set_ylim(0, 125)
            ax.set_ylabel("Score (%)")
            ax.set_title(titre)
            ax.grid(axis="y", alpha=0.3)
            ax.set_axisbelow(True)
            ax.legend(
                loc="upper center",
                ncol=len(series),
                frameon=False,
            )

            fig.tight_layout()
            fig.savefig(os.path.join(PLOTS, fichier), dpi=150)
            plt.close(fig)

        sections = []

        # ---- 2.1 Une figure par métrique : représentations côte à côte ----
        imgs = []
        for cle_m, nom_m in METRIQUES.items():
            fichier = f"cmp_metrique_{cle_m}.png"
            barres_groupees(
                clfs,
                reps,
                {r: {c: resultats[r][c][cle_m] for c in clfs} for r in reps},
                f"{nom_m} : 4 représentations × 5 classifieurs",
                fichier,
                COUL_REP,
            )
            imgs.append({"titre": nom_m, "fichier": fichier})

        sections.append({
            "titre": "Comparaison par métrique",
            "texte": "Pour chaque métrique, les 5 classifieurs sont comparés "
                     "avec chacune des 4 représentations.",
            "images": imgs,
        })

        # ---- 2.2 Une figure par représentation : toutes les métriques ----
        imgs = []
        for i, r in enumerate(reps):
            fichier = f"cmp_representation_{i + 1}.png"
            themes_r = " / ".join(NOMS[t] for t in infos[r]["themes"])
            barres_groupees(
                clfs,
                list(METRIQUES.values()),
                {
                    nom_m: {c: resultats[r][c][cle_m] for c in clfs}
                    for cle_m, nom_m in METRIQUES.items()
                },
                f"{r} ({themes_r}) : les 5 classifieurs, toutes les métriques",
                fichier,
                COUL_MET,
            )
            imgs.append({"titre": f"{r} ({themes_r})", "fichier": fichier})

        sections.append({
            "titre": "Comparaison par représentation",
            "texte": "Pour chaque représentation, les 4 métriques de chaque classifieur.",
            "images": imgs,
        })

        # ---- 2.3 Cartes de chaleur (représentation x classifieur) ----
        fig, axes = plt.subplots(2, 2, figsize=(14, 8))

        for ax, (cle_m, nom_m) in zip(axes.ravel(), METRIQUES.items()):
            m = np.array([
                [resultats[r][c][cle_m] * 100 for c in clfs]
                for r in reps
            ])
            ax.imshow(m, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
            ax.set_xticks(range(len(clfs)))
            ax.set_xticklabels([etiquette(c, 10) for c in clfs], fontsize=8)
            ax.set_yticks(range(len(reps)))
            ax.set_yticklabels([etiquette(r, 14) for r in reps], fontsize=8)

            for i in range(len(reps)):
                for j in range(len(clfs)):
                    ax.text(
                        j, i, f"{m[i, j]:.1f}",
                        ha="center", va="center", fontsize=9,
                        color="white" if m[i, j] > 60 else "black",
                    )
            ax.set_title(nom_m)

        fig.suptitle("Cartes de chaleur : représentation × classifieur (%)", fontsize=14)
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS, "cmp_heatmaps.png"), dpi=150)
        plt.close(fig)

        # ---- 2.4 Moyennes par représentation et par classifieur ----
        barres_groupees(
            reps,
            list(METRIQUES.values()),
            {
                nom_m: {
                    r: float(np.mean([resultats[r][c][cle_m] for c in clfs]))
                    for r in reps
                }
                for cle_m, nom_m in METRIQUES.items()
            },
            "Moyenne des 5 classifieurs pour chaque représentation",
            "cmp_moyenne_representations.png",
            COUL_MET,
        )

        barres_groupees(
            clfs,
            list(METRIQUES.values()),
            {
                nom_m: {
                    c: float(np.mean([resultats[r][c][cle_m] for r in reps]))
                    for c in clfs
                }
                for cle_m, nom_m in METRIQUES.items()
            },
            "Moyenne des 4 représentations pour chaque classifieur",
            "cmp_moyenne_classifieurs.png",
            COUL_MET,
        )

        sections.append({
            "titre": "Vue d'ensemble",
            "texte": "Cartes de chaleur et moyennes, pour repérer rapidement "
                     "les meilleures représentations et les meilleurs classifieurs.",
            "images": [
                {"titre": "Cartes de chaleur des 4 métriques", "fichier": "cmp_heatmaps.png"},
                {"titre": "Moyenne par représentation", "fichier": "cmp_moyenne_representations.png"},
                {"titre": "Moyenne par classifieur", "fichier": "cmp_moyenne_classifieurs.png"},
            ],
        })

        # ---- 2.5 Meilleur classifieur de chaque représentation ----
        def score(r, c):
            # F1 macro d'abord, accuracy en cas d'égalité
            return (resultats[r][c]["f1"], resultats[r][c]["accuracy"])

        meilleur_rep = {r: max(clfs, key=lambda c: score(r, c)) for r in reps}

        fig, axes = plt.subplots(1, len(reps), figsize=(4.5 * len(reps), 4.8))

        for ax, r in zip(np.atleast_1d(axes), reps):
            m = np.array(matrices[r][meilleur_rep[r]])
            noms_cls = [etiquette(NOMS[t], 10) for t in infos[r]["themes"]]

            ax.imshow(m, cmap="Blues")
            ax.set_xticks(range(len(noms_cls)))
            ax.set_xticklabels(noms_cls, fontsize=8)
            ax.set_yticks(range(len(noms_cls)))
            ax.set_yticklabels(noms_cls, fontsize=8)
            ax.set_xlabel("Prédit")
            ax.set_ylabel("Réel")
            ax.set_title(f"{r}\n{meilleur_rep[r]}", fontsize=10)

            seuil = m.max() / 2 if m.max() else 0
            for i in range(m.shape[0]):
                for j in range(m.shape[1]):
                    ax.text(
                        j, i, int(m[i, j]),
                        ha="center", va="center", fontsize=12,
                        color="white" if m[i, j] > seuil else "black",
                    )

        fig.suptitle("Matrices de confusion du meilleur classifieur de chaque représentation")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOTS, "cmp_confusion_meilleurs.png"), dpi=150)
        plt.close(fig)

        sections.append({
            "titre": "Matrices de confusion",
            "texte": "Meilleur classifieur (F1 macro) de chaque représentation, sur le jeu de test.",
            "images": [
                {"titre": "Matrices de confusion", "fichier": "cmp_confusion_meilleurs.png"},
            ],
        })

        # ---- 2.6 Tableaux pour le template ----
        classement = sorted(
            ((r, c) for r in reps for c in clfs),
            key=lambda rc: score(*rc),
            reverse=True,
        )
        rang = {rc: i + 1 for i, rc in enumerate(classement)}
        r_best, c_best = classement[0]

        tableau = [
            {
                "representation": r,
                "classifieur": c,
                "rang": rang[(r, c)],
                **{k: resultats[r][c][k] for k in METRIQUES},
                "meilleur_rep": meilleur_rep[r] == c,
                "meilleur_global": (r, c) == (r_best, c_best),
            }
            for r in reps
            for c in clfs
        ]

        resume_rep = [
            {
                "representation": r,
                "themes": [NOMS[t] for t in infos[r]["themes"]],
                "train": infos[r]["train"],
                "test": infos[r]["test"],
                "dimensions": infos[r]["dimensions"],
                "meilleur": meilleur_rep[r],
                **{k: resultats[r][meilleur_rep[r]][k] for k in METRIQUES},
                **{
                    f"moy_{k}": float(np.mean([resultats[r][c][k] for c in clfs]))
                    for k in METRIQUES
                },
            }
            for r in reps
        ]

        resume_clf = sorted(
            [
                {
                    "classifieur": c,
                    "meilleure_rep": max(reps, key=lambda r: score(r, c)),
                    **{
                        f"moy_{k}": float(np.mean([resultats[r][c][k] for r in reps]))
                        for k in METRIQUES
                    },
                }
                for c in clfs
            ],
            key=lambda ligne: ligne["moy_f1"],
            reverse=True,
        )

        comparaison = {
            "sections": sections,
            "tableau": tableau,
            "resume_rep": resume_rep,
            "resume_clf": resume_clf,
            "metriques": METRIQUES,
            "meilleur_global": {
                "representation": r_best,
                "classifieur": c_best,
                **{k: resultats[r_best][c_best][k] for k in METRIQUES},
            },
            "v": abs(hash(cle)) % 10**8,
        }

    contexte = dict(
        images=images,
        v=total_tokens,
        comparaison=comparaison,
        erreur_comparaison=erreur_comparaison,
    )

    if not echec:
        try:
            with open(fichier_cache, "w", encoding="utf-8") as f:
                json.dump(
                    {"cle": cle_json, "contexte": contexte},
                    f,
                    ensure_ascii=False,
                    default=lambda o: o.item() if hasattr(o, "item") else str(o),
                )
        except OSError:
            pass

    return render_template(
        "histogramme.html",
        current_page="histogramme",
        **contexte,
    )


if __name__ == "__main__":
    app.run(debug=True)
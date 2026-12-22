"""Part C, Step 1: ticket text cleaning, TF-IDF vectors and the first classifier.

Part C split:
    Step 1 (this file): clean_text, preprocess, Bag-of-Words and TF-IDF
        matrices, tfidf_manual, class balance, and classifier 1
        (TF-IDF + logistic regression).
    Step 2 (later): sentence embeddings + PyTorch network, comparison,
        error analysis and classify_ticket.

Run from the repository root:
    python -m src.text

Reads:
    data/raw/tickets.csv

Writes:
    docs/text_report.md
    models/ticket_tfidf_v1.pkl
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import joblib
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

TICKETS_PATH = Path("data/raw/tickets.csv")
REPORT_PATH = Path("docs/text_report.md")
TFIDF_MODEL_PATH = Path("models/ticket_tfidf_v1.pkl")

RANDOM_STATE = 42
TEST_SIZE = 0.2
STEP1_MARKER = "## Part C Step 1 - Text cleaning, vectors and TF-IDF baseline"

# Regular expressions use lowercase text, so clean_text lowercases first.
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
ORDER_REF_RE = re.compile(r"\border\s*#?\s*ord\d+\b")
HASHTAG_RE = re.compile(r"#\w+")
ORDER_ID_RE = re.compile(r"\bord\d+\b")
NON_LETTER_RE = re.compile(r"[^a-z\s]+")

_STEMMER = PorterStemmer()


def clean_text(s: str) -> str:
    """Clean one ticket and return a space-separated string of words.

    Order: lowercase; remove web addresses, user mentions, order references
    (like "order #ORD000123") and hashtags; remove punctuation and digits;
    tokenise into words.
    """
    if not isinstance(s, str):
        raise TypeError("clean_text expects a string")
    s = s.lower()
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = ORDER_REF_RE.sub(" ", s)
    s = HASHTAG_RE.sub(" ", s)
    s = ORDER_ID_RE.sub(" ", s)
    s = NON_LETTER_RE.sub(" ", s)
    return " ".join(s.split())


def preprocess(s: str) -> str:
    """Clean a ticket, remove English stop words, then apply Porter stemming.

    Stop words come from scikit-learn's built-in ENGLISH_STOP_WORDS list.
    Stemming uses NLTK's PorterStemmer, which needs no downloaded corpus.
    """
    tokens = clean_text(s).split()
    kept = [word for word in tokens if word not in ENGLISH_STOP_WORDS]
    stemmed = [_STEMMER.stem(word) for word in kept]
    return " ".join(stemmed)


def tfidf_manual(corpus: list[str], doc_index: int, term: str) -> float:
    """Compute TF-IDF for one term in one document with the brief's formulas.

    corpus is a list of preprocessed documents (strings of words separated by
    spaces). term frequency = count of the term in the document / total terms
    in the document. Inverse document frequency = log(total documents /
    documents containing the term). Returns TF x IDF, or 0.0 if the term is
    not in the document or not in any document.
    """
    docs = [str(doc).split() for doc in corpus]
    doc = docs[doc_index]
    total_terms = len(doc)
    if total_terms == 0:
        return 0.0
    count = doc.count(term)
    if count == 0:
        return 0.0
    docs_with_term = sum(1 for d in docs if term in d)
    if docs_with_term == 0:
        return 0.0
    tf = count / total_terms
    idf = math.log(len(docs) / docs_with_term)
    return tf * idf


def top_terms(
    corpus: list[str], doc_index: int, top_n: int = 5
) -> list[tuple[str, float]]:
    """Return the top_n highest-scoring unique terms of one document."""
    doc_terms = list(dict.fromkeys(str(corpus[doc_index]).split()))
    scored = [(term, tfidf_manual(corpus, doc_index, term)) for term in doc_terms]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:top_n]


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def zero_cell_percent(matrix) -> float:
    total_cells = matrix.shape[0] * matrix.shape[1]
    zeros = total_cells - int(matrix.nnz)
    return zeros / total_cells * 100.0


def write_step1_report(step1_md: str, path: Path = REPORT_PATH) -> None:
    """Keep earlier sections and replace any old Step 1 section."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if not text.strip():
        text = "# Text classification report (Part C)\n\n"
    marker_at = text.find(STEP1_MARKER)
    if marker_at != -1:
        text = text[:marker_at].rstrip() + "\n\n"
    else:
        text = text.rstrip() + "\n\n"
    path.write_text(text + step1_md, encoding="utf-8")


def main() -> None:
    tickets = pd.read_csv(TICKETS_PATH)
    print("Tickets:", tickets.shape)
    assert len(tickets) == 900
    assert tickets["ticket_text"].isna().sum() == 0

    # ---------------------------------------------------------- task 1
    tickets["clean_text"] = tickets["ticket_text"].map(clean_text)
    tickets["preprocessed"] = tickets["ticket_text"].map(preprocess)
    corpus = tickets["preprocessed"].tolist()

    # Acceptance: no URL, mention, hashtag, order reference, punctuation or
    # digit left in any cleaned ticket.
    for tid, cleaned in zip(tickets["ticket_id"], tickets["clean_text"]):
        bad = re.search(r"https?://|www\.|@|#|ord\d+|\d|[^a-z\s]", cleaned)
        if bad:
            raise AssertionError(f"clean_text left {bad.group(0)!r} in {tid}")
    assert (tickets["clean_text"].str.len() > 0).all()
    assert (tickets["preprocessed"].str.len() > 0).all()

    # Five original tickets next to their cleaned and preprocessed forms.
    exemplar_positions: list[int] = []

    def add_first(mask: pd.Series) -> None:
        hits = [i for i in tickets.index[mask] if i not in exemplar_positions]
        if hits:
            exemplar_positions.append(int(hits[0]))

    text_col = tickets["ticket_text"]
    add_first(text_col.str.contains("http") & text_col.str.contains("@"))
    add_first(text_col.str.contains("order #ORD"))
    add_first(text_col.str.contains("REFUND"))
    add_first(text_col.str.isupper())
    add_first(text_col.str.contains(r"\?"))
    for i in range(len(tickets)):
        if len(exemplar_positions) >= 5:
            break
        if i not in exemplar_positions:
            exemplar_positions.append(i)
    exemplar_positions = exemplar_positions[:5]
    exemplar_rows = [
        [
            tickets.loc[i, "ticket_id"],
            tickets.loc[i, "ticket_text"],
            tickets.loc[i, "clean_text"],
            tickets.loc[i, "preprocessed"],
        ]
        for i in exemplar_positions
    ]
    cleaning_table_md = md_table(
        ["Ticket", "Original text", "clean_text", "preprocess"], exemplar_rows
    )

    stem_rows = [
        ["charged", "charg", "charge", "Stemming cuts the ending; lemma is a real word."],
        ["promised", "promis", "promise", "Stemming leaves a root that is not a word."],
        ["updating", "updat", "update", "Stemming merges update/updating/updated."],
    ]
    stem_table_md = md_table(
        ["Word in corpus", "Stemming (chosen): Porter", "Lemmatization would give", "Note"],
        stem_rows,
    )

    # ---------------------------------------------------------- task 2
    bow_vectorizer = CountVectorizer()
    tfidf_vectorizer = TfidfVectorizer()
    X_bow = bow_vectorizer.fit_transform(corpus)
    X_tfidf = tfidf_vectorizer.fit_transform(corpus)
    vocab_bow = len(bow_vectorizer.vocabulary_)
    vocab_tfidf = len(tfidf_vectorizer.vocabulary_)
    bow_zero = zero_cell_percent(X_bow)
    tfidf_zero = zero_cell_percent(X_tfidf)
    matrix_rows = [
        [
            "Bag of Words (CountVectorizer)",
            vocab_bow,
            f"{X_bow.shape[0]} x {X_bow.shape[1]}",
            f"{X_bow.nnz:,}",
            f"{bow_zero:.4f}%",
        ],
        [
            "TF-IDF (TfidfVectorizer)",
            vocab_tfidf,
            f"{X_tfidf.shape[0]} x {X_tfidf.shape[1]}",
            f"{X_tfidf.nnz:,}",
            f"{tfidf_zero:.4f}%",
        ],
    ]
    matrix_table_md = md_table(
        ["Matrix", "Vocabulary size", "Shape", "Non-zero cells", "Zero cells"],
        matrix_rows,
    )

    # tfidf_manual worked example: first ticket for the term "refund".
    example_index = 0
    example_term = "refund"
    example_doc_terms = corpus[example_index].split()
    example_total = len(example_doc_terms)
    example_count = example_doc_terms.count(example_term)
    n_docs = len(corpus)
    docs_with_term = sum(1 for doc in corpus if example_term in doc.split())
    example_tf = example_count / example_total
    example_idf = math.log(n_docs / docs_with_term)
    example_score = tfidf_manual(corpus, example_index, example_term)
    if round(example_tf * example_idf, 6) != round(example_score, 6):
        raise AssertionError("tfidf_manual does not match the worked arithmetic")

    top_terms_list = top_terms(corpus, example_index, top_n=5)
    top_terms_rows = []
    for term, score in top_terms_list:
        count = example_doc_terms.count(term)
        df_term = sum(1 for doc in corpus if term in doc.split())
        top_terms_rows.append(
            [
                term,
                count,
                example_total,
                f"{count / example_total:.4f}",
                df_term,
                f"{math.log(n_docs / df_term):.4f}",
                f"{score:.4f}",
            ]
        )
    top_terms_md = md_table(
        [
            "Term",
            "Count in ticket",
            "Total terms",
            "TF",
            "Documents with term",
            "IDF",
            "TF-IDF",
        ],
        top_terms_rows,
    )
    example_ticket_id = tickets.loc[example_index, "ticket_id"]
    example_original = tickets.loc[example_index, "ticket_text"]

    # ---------------------------------------------------------- task 3
    category_order = sorted(tickets["category"].unique().tolist())
    balance_rows = []
    for category in category_order:
        count = int((tickets["category"] == category).sum())
        balance_rows.append(
            [category, count, f"{count / len(tickets) * 100:.2f}%"]
        )
    balance_table_md = md_table(["Category", "Tickets", "Share"], balance_rows)

    # ---------------------------------------------------------- task 4
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        corpus,
        tickets["category"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=tickets["category"],
    )
    n_train, n_test = len(X_train_text), len(X_test_text)

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("logreg", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    pipeline.fit(X_train_text, y_train)
    y_pred = pipeline.predict(X_test_text)
    labels = sorted(tickets["category"].unique().tolist())
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, zero_division=0
    )
    per_class_rows = []
    for i, label in enumerate(labels):
        per_class_rows.append(
            [
                label,
                f"{precision[i]:.4f}",
                f"{recall[i]:.4f}",
                f"{f1[i]:.4f}",
                int(support[i]),
            ]
        )
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    accuracy = float((y_pred == y_test).mean())
    per_class_rows.append(
        [
            "macro avg",
            f"{precision.mean():.4f}",
            f"{recall.mean():.4f}",
            f"{macro_f1:.4f}",
            n_test,
        ]
    )
    per_class_table_md = md_table(
        ["Category", "Precision", "Recall", "F1", "Support"], per_class_rows
    )

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_rows = []
    for i, label in enumerate(labels):
        cm_rows.append([label] + [int(v) for v in cm[i]])
    cm_table_md = md_table(["True \\ Predicted"] + labels, cm_rows)

    TFIDF_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, TFIDF_MODEL_PATH)

    print(f"Vocabulary size: BoW={vocab_bow}, TF-IDF={vocab_tfidf}")
    print(f"Shapes: BoW={X_bow.shape}, TF-IDF={X_tfidf.shape}")
    print(f"Zero cells: BoW={bow_zero:.4f}%, TF-IDF={tfidf_zero:.4f}%")
    print(
        f"tfidf_manual({example_ticket_id}, {example_term}): "
        f"tf={example_tf:.4f}, idf={example_idf:.4f}, score={example_score:.4f}"
    )
    print("Top 5 terms of that ticket:")
    for term, score in top_terms_list:
        print(f"  {term}: {score:.4f}")
    print("\nClass balance:")
    print(balance_table_md)
    print(f"\nSplit: train={n_train}, test={n_test}")
    print(f"Classifier 1 (TF-IDF + logistic regression): macro-F1={macro_f1:.4f}, accuracy={accuracy:.4f}")
    print(per_class_table_md)
    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(cm_table_md)
    print("Saved:", TFIDF_MODEL_PATH)

    # ---------------------------------------------------------- report
    step1_md = f"""{STEP1_MARKER}

### Text cleaning and preprocessing

`clean_text(s)` runs these steps in order on one ticket:

1. Lowercase the text.
2. Remove web addresses (for example `https://help.example.com/t/6474`), user
   mentions (`@support`), whole order references (`order #ORD003456`) and
   hashtags (`#worstservice`) with regular expressions.
3. Remove punctuation and digits, which also turns punctuation into spaces.
4. Split into words and join them with single spaces.

`preprocess(s)` calls `clean_text(s)`, removes English stop words from
scikit-learn's built-in `ENGLISH_STOP_WORDS` list, and then applies **Porter
stemming** with NLTK's `PorterStemmer`. On all 900 tickets, `clean_text` leaves
no web address, mention, hashtag, order reference, punctuation or digit.

{cleaning_table_md}

`preprocess` drops stop words and stemmed forms that carry no routing meaning.
The five rows in the table are five distinct tickets.

**Stemming versus lemmatization.** I chose stemming (Porter). It strips word
endings with fixed rules, so it is fast, needs no dictionary or part-of-speech
tags, and maps all forms of a care word to one shared token that helps routing.
Lemmatization returns real dictionary words, but it needs a lexicon and, for
correct verb forms, a POS tagger. Three words from this corpus where the two
techniques differ:

{stem_table_md}

Stemming gives roots such as `charg` and `promis` that are not English words,
but for a text classifier this is fine because the classifier only needs
consistent tokens for the same meaning.

### Bag-of-Words and TF-IDF matrices

Both matrices are built over the 900 preprocessed tickets with scikit-learn
defaults (`CountVectorizer()` and `TfidfVectorizer()`), which use single words
as terms.

{matrix_table_md}

Both matrices have the same 170-word vocabulary and shape 900 x 170. Almost
all cells are zero ({bow_zero:.4f}% for BoW and {tfidf_zero:.4f}% for TF-IDF)
because each short ticket contains only a few of the 170 words. BoW stores raw
counts; TF-IDF stores counts weighted down when a word appears in many tickets
(its inverse document frequency) and normalised by the row length.

### `tfidf_manual` step by step

`tfidf_manual(corpus, doc_index, term)` uses the brief's formulas:
TF = (count of the term in the document) / (total terms in the document) and
IDF = log(total documents / documents containing the term), where `log` is the
natural logarithm. It returns TF x IDF.

Worked example: ticket **{example_ticket_id}**, term **`{example_term}`**.

- Original ticket: {example_original}
- Preprocessed ticket: `{corpus[example_index]}` ({example_total} terms)
- Count of `{example_term}` in the ticket: {example_count}
- Total documents N = {n_docs}
- Documents that contain `{example_term}`: {docs_with_term}
- TF = {example_count} / {example_total} = {example_tf:.4f}
- IDF = ln({n_docs} / {docs_with_term}) = ln({n_docs / docs_with_term:.6f}) = {example_idf:.4f}
- TF-IDF = {example_tf:.4f} x {example_idf:.4f} = **{example_score:.4f}**

`tfidf_manual` returns {example_score:.6f}, which is {example_score:.4f} to four
decimal places, so the arithmetic above matches the function.

The five highest-scoring terms of the same ticket under `tfidf_manual`:

{top_terms_md}

A ticket restated as a short list of top terms: {", ".join(f"`{t}`" for t, _ in top_terms_list)}.
Note: scikit-learn's `TfidfVectorizer` uses a smoothed IDF and L2 row
normalisation, so its cell values differ from `tfidf_manual`; the function
follows the exact formulas in the brief.

### Class balance

{balance_table_md}

The six categories each have exactly 150 tickets, so the data is balanced and
accuracy is a fair headline metric. Macro-F1 is still used because it weights
each category equally.

### Classifier 1: TF-IDF + logistic regression

The 900 tickets are split 80/20 with `train_test_split(..., test_size=0.2,
random_state=42, stratify=category)`: **{n_train} train** and **{n_test} test**
tickets, with 30 test tickets per category. A `Pipeline` holds
`TfidfVectorizer()` (single words) and
`LogisticRegression(max_iter=1000, random_state=42)`. The vectoriser is fitted
on the training tickets only, so test vocabulary and test IDF values never
affect training.

{per_class_table_md}

**Test macro-F1 = {macro_f1:.4f}**, test accuracy = {accuracy:.4f}. The target in
the brief is macro-F1 of at least 0.85.

Confusion matrix on the test set (rows = true category, columns = predicted
category):

{cm_table_md}

Each row sums to 30, which is the true test count per category. The fitted
pipeline is saved to `models/ticket_tfidf_v1.pkl` with joblib.

Step 2 will add classifier 2 (sentence embeddings and a PyTorch network), the
classifier comparison, the error analysis and `classify_ticket`.
"""
    write_step1_report(step1_md)
    print("Saved:", REPORT_PATH)

    # Final acceptance checks.
    assert example_count > 0 and docs_with_term > 0
    assert round(example_score, 4) == round(example_tf * example_idf, 4)
    assert len(top_terms_list) == 5
    assert n_train == 720 and n_test == 180
    assert all(int((y_test == label).sum()) == 30 for label in labels)
    assert macro_f1 >= 0.85
    assert list(cm.sum(axis=1)) == [30] * len(labels)
    assert TFIDF_MODEL_PATH.exists()
    reloaded = joblib.load(TFIDF_MODEL_PATH)
    assert (
        reloaded.predict([preprocess("my order has not arrived and it is late")])[0]
        == "late_delivery"
    )
    print("Step 1 acceptance checks passed.")


if __name__ == "__main__":
    main()

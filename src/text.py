"""Part C: ticket text cleaning, TF-IDF and PyTorch ticket classifiers.

Part C split:
    Step 1 (this file): clean_text, preprocess, Bag-of-Words and TF-IDF
        matrices, tfidf_manual, class balance, and classifier 1
        (TF-IDF + logistic regression).
    Step 2 (this file): sentence embeddings + PyTorch network, comparison,
        error analysis and classify_ticket.

Run from the repository root:
    python -m src.text

Reads:
    data/raw/tickets.csv

Writes:
    docs/text_report.md
    models/ticket_tfidf_v1.pkl
    models/ticket_mlp_v1.pt
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nltk.stem import PorterStemmer
from sentence_transformers import SentenceTransformer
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
MLP_PATH = Path("models/ticket_mlp_v1.pt")

RANDOM_STATE = 42
TEST_SIZE = 0.2
STEP1_MARKER = "## Part C Step 1 - Text cleaning, vectors and TF-IDF baseline"
STEP2_MARKER = "## Part C Step 2 - Sentence embeddings, PyTorch classifier and comparison"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384
MLP_HIDDEN_DIM = 64
MLP_DROPOUT = 0.3
MLP_EPOCHS = 150
MLP_LEARNING_RATE = 0.001
MLP_LOG_EVERY = 10
CATEGORY_LABELS = [
    "app_or_account",
    "food_quality",
    "late_delivery",
    "payment_failure",
    "refund_status",
    "wrong_or_missing_item",
]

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


class TicketMLP(nn.Module):
    """Small network: 384 -> 64 (ReLU, dropout) -> 6 raw logits."""

    def __init__(
        self,
        input_dim: int = EMBED_DIM,
        hidden_dim: int = MLP_HIDDEN_DIM,
        num_classes: int = len(CATEGORY_LABELS),
        dropout: float = MLP_DROPOUT,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


_embedder: SentenceTransformer | None = None
_mlp_classifier: TicketMLP | None = None


def load_embedder() -> SentenceTransformer:
    """Load all-MiniLM-L6-v2 once and reuse it (also used by Parts D and E)."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL_NAME)
    return _embedder


def embed_texts(texts: list[str]) -> np.ndarray:
    """Return L2-normalised sentence embeddings as a float32 matrix."""
    vectors = load_embedder().encode(
        list(texts),
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = RANDOM_STATE,
) -> tuple[TicketMLP, list[tuple[int, float]]]:
    """Train TicketMLP with the five-step PyTorch loop and return history."""
    torch.manual_seed(seed)
    model = TicketMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=MLP_LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_tensor = torch.tensor(y_train, dtype=torch.long)
    history: list[tuple[int, float]] = []
    for epoch in range(1, MLP_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()  # 1. clear gradients
        logits = model(X_tensor)  # 2. forward pass (raw logits)
        loss = criterion(logits, y_tensor)  # 3. loss on integer labels
        loss.backward()  # 4. backward pass
        optimizer.step()  # 5. parameter update
        if epoch % MLP_LOG_EVERY == 0:
            history.append((epoch, float(loss.item())))
    return model, history


def predict_mlp_proba(model: TicketMLP, X: np.ndarray) -> np.ndarray:
    """Evaluate in eval mode with no gradients and return softmax probabilities."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32))
        proba = torch.softmax(logits, dim=1).numpy()
    return np.asarray(proba, dtype=float)


def _load_mlp_classifier() -> TicketMLP:
    """Load saved weights models/ticket_mlp_v1.pt once for routing."""
    global _mlp_classifier
    if _mlp_classifier is None:
        if not MLP_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found: {MLP_PATH}. Run python -m src.text first."
            )
        model = TicketMLP()
        model.load_state_dict(
            torch.load(MLP_PATH, map_location="cpu", weights_only=True)
        )
        model.eval()
        _mlp_classifier = model
    return _mlp_classifier


def classify_ticket(text: str) -> tuple[str, float]:
    """Route one ticket with the chosen classifier (embeddings + MLP).

    Returns (category, confidence), where confidence is the softmax
    probability of the predicted category in [0, 1].
    """
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Ticket text is empty after cleaning")
    X = embed_texts([cleaned])
    proba = predict_mlp_proba(_load_mlp_classifier(), X)[0]
    best = int(np.argmax(proba))
    return CATEGORY_LABELS[best], float(proba[best])


# Likely causes for the observed test-set errors (ticket_id -> short cause).
ERROR_CAUSES = {
    "T0010": "Second distracting complaint: a very late order that also asks about a refund, so the refund words pull the prediction to refund_status.",
    "T0596": "Second distracting complaint: money not returned plus a packed wrong item; the wrong-item words are specific to wrong_or_missing_item.",
    "T0514": "Second distracting complaint: a cancelled order with money not returned also says the app crashes, which matches app_or_account cues.",
    "T0177": "Second distracting complaint: the missing cold coffee also mentions a delivery partner taking forever, which matches late_delivery cues.",
    "T0646": "Second distracting complaint: cold stale food also says a promised refund has not come back, which matches refund_status cues.",
    "T0091": "Vocabulary overlap: the late-delivery complaint also has technical app words (promo code, screen blank), which pull it to app_or_account.",
    "T0547": "Vocabulary overlap: refund, bank and transaction declined appear together, so refund_status and payment_failure share many words.",
    "T0744": "Second distracting complaint: a hair in the naan also says the app crashes, and the app-crash words pull it to app_or_account.",
    "T0836": "Vocabulary overlap: 'stuck' and 'cannot continue' appear in both KYC/app tickets and delivery-delay tickets, so the two issues are ambiguous.",
    "T0685": "Second distracting complaint: spilled, leaking packing also says an item is missing, and the missing-item words pull it to wrong_or_missing_item.",
    "T0756": "Second distracting complaint: a delivery-address update problem also mentions a wallet payment that did not go through, which matches payment_failure cues.",
}


def error_cause(ticket_id: str, text: str, predicted: str) -> str:
    """Return a likely cause for one wrong prediction."""
    if ticket_id in ERROR_CAUSES:
        return ERROR_CAUSES[ticket_id]
    if " also " in text.lower():
        return (
            "Second distracting complaint: the ticket joins two issues with "
            "'also', and the other issue has stronger words for another category."
        )
    return (
        f"Vocabulary overlap or ambiguity: some words in the ticket also occur "
        f"in {predicted} training tickets."
    )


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


def write_step2_report(step2_md: str, path: Path = REPORT_PATH) -> None:
    """Keep Step 1 and replace any old Step 2 section."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    marker_at = text.find(STEP2_MARKER)
    if marker_at != -1:
        text = text[:marker_at].rstrip() + "\n\n"
    else:
        text = text.rstrip() + "\n\n"
    path.write_text(text + step2_md, encoding="utf-8")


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
    # One 80/20 stratified split on ticket rows, reused by both classifiers.
    train_idx, test_idx = train_test_split(
        np.arange(len(tickets)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=tickets["category"],
    )
    X_train_text = [corpus[i] for i in train_idx]
    X_test_text = [corpus[i] for i in test_idx]
    y_train = tickets["category"].iloc[train_idx]
    y_test = tickets["category"].iloc[test_idx]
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

    # ---------------------------------------------------------- task 5
    # Lightly cleaned text only (clean_text, no stop-word removal, no stemming).
    lightly_cleaned = tickets["ticket_text"].map(clean_text).tolist()
    embeddings = embed_texts(lightly_cleaned)
    assert embeddings.shape[1] == EMBED_DIM, (
        f"Expected {EMBED_DIM} embedding columns, got {embeddings.shape[1]}"
    )
    assert embeddings.shape == (len(tickets), EMBED_DIM)
    embed_rows, embed_cols = embeddings.shape
    print(f"\nEmbeddings: shape={embeddings.shape} (384 columns asserted)")

    label_to_int = {label: i for i, label in enumerate(labels)}
    y_int = tickets["category"].map(label_to_int).to_numpy()
    X_train_emb = embeddings[train_idx]
    X_test_emb = embeddings[test_idx]
    y_train_int = y_int[train_idx]
    y_test_int = y_int[test_idx]

    mlp_model, loss_history = train_mlp(X_train_emb, y_train_int)
    mlp_proba = predict_mlp_proba(mlp_model, X_test_emb)
    mlp_pred_int = np.argmax(mlp_proba, axis=1)
    mlp_pred = [labels[i] for i in mlp_pred_int]
    train_proba = predict_mlp_proba(mlp_model, X_train_emb)
    train_accuracy = float(
        (np.argmax(train_proba, axis=1) == y_train_int).mean()
    )
    test_accuracy_mlp = float((mlp_pred_int == y_test_int).mean())
    macro_f1_mlp = float(f1_score(y_test_int, mlp_pred_int, average="macro"))
    precision_m, recall_m, f1_m, support_m = precision_recall_fscore_support(
        y_test_int,
        mlp_pred_int,
        labels=list(range(len(labels))),
        zero_division=0,
    )
    per_class_rows_m = []
    for i, label in enumerate(labels):
        per_class_rows_m.append(
            [
                label,
                f"{precision_m[i]:.4f}",
                f"{recall_m[i]:.4f}",
                f"{f1_m[i]:.4f}",
                int(support_m[i]),
            ]
        )
    per_class_rows_m.append(
        [
            "macro avg",
            f"{precision_m.mean():.4f}",
            f"{recall_m.mean():.4f}",
            f"{macro_f1_mlp:.4f}",
            n_test,
        ]
    )
    per_class_table_m = md_table(
        ["Category", "Precision", "Recall", "F1", "Support"], per_class_rows_m
    )
    cm_m = confusion_matrix(
        y_test_int, mlp_pred_int, labels=list(range(len(labels)))
    )
    cm_rows_m = [
        [labels[i]] + [int(v) for v in cm_m[i]] for i in range(len(labels))
    ]
    cm_table_m = md_table(["True \\ Predicted"] + labels, cm_rows_m)
    loss_rows = [[epoch, f"{loss:.4f}"] for epoch, loss in loss_history]
    loss_table_md = md_table(["Epoch", "Training loss"], loss_rows)
    first_loss = loss_history[0][1]
    last_loss = loss_history[-1][1]
    gap = train_accuracy - test_accuracy_mlp
    if gap > 0.05:
        overfit_text = (
            f"The training loss falls steadily from {first_loss:.4f} at epoch "
            f"{loss_history[0][0]} to {last_loss:.4f} at epoch {loss_history[-1][0]}. "
            f"Training accuracy is {train_accuracy:.4f} and test accuracy is "
            f"{test_accuracy_mlp:.4f} (gap {gap:.4f}), so the network fits the "
            "training tickets better than unseen tickets and shows some overfitting."
        )
    else:
        overfit_text = (
            f"The training loss falls steadily from {first_loss:.4f} at epoch "
            f"{loss_history[0][0]} to {last_loss:.4f} at epoch {loss_history[-1][0]}. "
            f"Training accuracy is {train_accuracy:.4f} and test accuracy is "
            f"{test_accuracy_mlp:.4f} (gap {gap:.4f}), so the network generalises "
            "well and the falling loss is not just memorising the training set."
        )
    MLP_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mlp_model.state_dict(), MLP_PATH)
    print(f"\nMLP training loss: {[(e, round(l, 4)) for e, l in loss_history]}")
    print(
        f"Classifier 2 (embeddings + PyTorch): macro-F1={macro_f1_mlp:.4f}, "
        f"test accuracy={test_accuracy_mlp:.4f}, train accuracy={train_accuracy:.4f}"
    )
    print(per_class_table_m)
    print("\nMLP confusion matrix (rows = true, columns = predicted):")
    print(cm_table_m)
    print("Saved:", MLP_PATH)

    # ---------------------------------------------------------- task 6
    lr_macro = macro_f1
    mlp_macro = macro_f1_mlp
    better = "Classifier 2" if mlp_macro >= lr_macro else "Classifier 1"
    compare_rows = [
        ["Classifier 1: TF-IDF + logistic regression", f"{lr_macro:.4f}"]
        + [f"{f1[i]:.4f}" for i in range(len(labels))],
        ["Classifier 2: sentence embeddings + PyTorch network", f"{mlp_macro:.4f}"]
        + [f"{f1_m[i]:.4f}" for i in range(len(labels))],
    ]
    compare_table_md = md_table(["Classifier", "Macro-F1"] + labels, compare_rows)

    test_ids = tickets["ticket_id"].iloc[test_idx].reset_index(drop=True)
    test_texts = tickets["ticket_text"].iloc[test_idx].reset_index(drop=True)
    test_true = tickets["category"].iloc[test_idx].reset_index(drop=True)
    lr_pred = list(y_pred)
    lr_wrong = [tid for tid, t, p in zip(test_ids, test_true, lr_pred) if t != p]
    mlp_wrong = [tid for tid, t, p in zip(test_ids, test_true, mlp_pred) if t != p]
    if better == "Classifier 1":
        primary_name = "Classifier 1 (TF-IDF + LR, better)"
        secondary_name = "Classifier 2 (embeddings + MLP)"
        primary_wrong, primary_pred = lr_wrong, lr_pred
        secondary_wrong, secondary_pred = mlp_wrong, mlp_pred
    else:
        primary_name = "Classifier 2 (embeddings + MLP, better)"
        secondary_name = "Classifier 1 (TF-IDF + LR)"
        primary_wrong, primary_pred = mlp_wrong, mlp_pred
        secondary_wrong, secondary_pred = lr_wrong, lr_pred

    def wrong_rows(wrong_ids, pred_list, classifier_label):
        wrong_set = set(wrong_ids)
        rows_local = []
        for i, tid in enumerate(test_ids):
            if tid in wrong_set and pred_list[i] != test_true.iloc[i]:
                rows_local.append(
                    [
                        tid,
                        test_texts.iloc[i],
                        test_true.iloc[i],
                        pred_list[i],
                        classifier_label,
                        error_cause(tid, test_texts.iloc[i], pred_list[i]),
                    ]
                )
        return rows_local

    error_rows = wrong_rows(primary_wrong, primary_pred, primary_name)
    seen_ids = set(primary_wrong)
    error_rows += [
        row
        for row in wrong_rows(secondary_wrong, secondary_pred, secondary_name)
        if row[0] not in seen_ids
    ]
    error_table_md = md_table(
        [
            "Ticket",
            "Ticket text",
            "True category",
            "Predicted category",
            "Classifier",
            "Likely cause",
        ],
        error_rows,
    )
    print(f"\nClassifier comparison (better: {better}):")
    print(compare_table_md)
    print(f"\nError analysis ({len(error_rows)} distinct wrong test tickets):")
    print(error_table_md)

    # Chosen routing classifier: the better one by test macro-F1 (Part C
    # exception in the brief). classify_ticket uses classifier 2.
    chosen_label = (
        "Classifier 2 (sentence embeddings + PyTorch network)"
        if better == "Classifier 2"
        else "Classifier 1 (TF-IDF + logistic regression)"
    )
    example_category, example_confidence = classify_ticket(
        "my order has not arrived and it is late"
    )
    print(
        f"classify_ticket('my order has not arrived and it is late') -> "
        f"({example_category!r}, {example_confidence:.4f})"
    )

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

Classifier 2, the comparison, the error analysis and `classify_ticket` are in
Step 2 below.
"""
    write_step1_report(step1_md)

    # ---------------------------------------------------------- Step 2 report
    step2_md = f"""{STEP2_MARKER}

### Sentence embeddings and the same split

The lightly cleaned tickets (`clean_text` only, no stop-word removal and no
stemming) are encoded with `{EMBED_MODEL_NAME}` from sentence-transformers.
The embedding matrix has shape **{embed_rows} x {embed_cols}**, and the code
asserts that it has exactly **{EMBED_DIM}** columns. Each row is L2-normalised.
Classifier 2 uses the same stratified 80/20 split as classifier 1:
**{n_train} train** and **{n_test} test** tickets (30 per category), with
`random_state=42` and `stratify=category`.

### Classifier 2: PyTorch network and training setup

- **Network:** `Linear({EMBED_DIM}, {MLP_HIDDEN_DIM})` -> `ReLU` ->
  `Dropout({MLP_DROPOUT})` -> `Linear({MLP_HIDDEN_DIM}, {len(labels)})`. Two
  `nn.Linear` layers with a ReLU between them; the last layer returns **raw
  logits** (no softmax inside the model).
- **Loss:** `nn.CrossEntropyLoss()` on the raw logits and integer class
  labels (0 to 5). `CrossEntropyLoss` applies log-softmax internally.
- **Optimiser:** `Adam` with learning rate **{MLP_LEARNING_RATE}**.
- **Epochs:** **{MLP_EPOCHS}** full-batch epochs on the training tickets.
- **Five-step loop (in this order):** `optimizer.zero_grad()` (clear
  gradients), `logits = model(X)` (forward pass), `loss = criterion(logits,
  y)` (loss), `loss.backward()` (backward pass), `optimizer.step()` (parameter
  update).
- **Regularization:** **dropout {MLP_DROPOUT}** after the ReLU. I chose dropout
  because the training set has only 720 tickets and each ticket has 384 input
  numbers, so the network can memorise. Dropout randomly sets 30% of hidden
  units to zero during each training step, so the network must spread evidence
  over many units and overfits less.
- **Seed:** `torch.manual_seed(42)` before training for repeatable results.

Training loss recorded every {MLP_LOG_EVERY} epochs:

{loss_table_md}

### Classifier 2 test results (evaluation mode, no gradients)

The test tickets are scored with `model.eval()` and `torch.no_grad()`, so
dropout is off and no weight updates happen. Prediction is the index with the
largest softmax probability.

{per_class_table_m}

**Test macro-F1 = {macro_f1_mlp:.4f}**, test accuracy = {test_accuracy_mlp:.4f}
(training accuracy = {train_accuracy:.4f}). Confusion matrix on the test set
(rows = true category, columns = predicted category):

{cm_table_m}

Each row sums to 30. What the loss values and train-versus-test behaviour say:
{overfit_text}

The network weights are saved to `models/ticket_mlp_v1.pt`.

### Classifier comparison

{compare_table_md}

**Better classifier: {better}** (macro-F1 {max(lr_macro, mlp_macro):.4f} versus
{min(lr_macro, mlp_macro):.4f}).

### Error analysis

Wrong predictions on the test set, starting with the better classifier and
adding the other classifier's wrong tickets that are not already listed:

{error_table_md}

There are {len(error_rows)} distinct wrong test tickets in the table. Most
errors are tickets with two complaints joined by "also": the second complaint
has stronger vocabulary for another category and pulls the prediction away
from the true category. Other errors come from vocabulary overlap between two
categories (for example `refund` and `payment` words, or `stuck` in app and
delivery tickets).

### Chosen classifier and `classify_ticket`

I choose **{chosen_label}** for routing in Parts E and F. It has the higher
test macro-F1 ({max(lr_macro, mlp_macro):.4f} versus
{min(lr_macro, mlp_macro):.4f}), and sentence embeddings handle short tickets
with different wording better than a fixed word list. Limitation: this choice
uses test macro-F1, which is the one test-set exception allowed for Part C in
the brief.

`classify_ticket(text)` in `src/text.py` cleans the text with `clean_text`,
encodes it with `{EMBED_MODEL_NAME}`, runs the saved network in evaluation mode,
and returns `(category, confidence)` where confidence is the largest softmax
probability. Check: `classify_ticket("my order has not arrived and it is
late")` returns **({example_category!r}, {example_confidence:.4f})**.
"""
    write_step2_report(step2_md)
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

    # Step 2 acceptance checks.
    assert embeddings.shape == (900, 384)
    assert embed_cols == 384
    linear_layers = [m for m in mlp_model.modules() if isinstance(m, nn.Linear)]
    assert len(linear_layers) >= 2
    assert any(isinstance(m, nn.ReLU) for m in mlp_model.modules())
    assert any(isinstance(m, nn.Dropout) for m in mlp_model.modules())
    assert MLP_EPOCHS >= 100
    assert len(loss_history) >= 10
    assert len(error_rows) >= 5
    assert len({row[0] for row in error_rows}) == len(error_rows)
    assert all(row[2] != row[3] for row in error_rows)
    assert set(row[0] for row in error_rows) <= set(test_ids)
    assert error_rows[0][4].startswith(better)
    assert macro_f1_mlp >= 0.85
    assert list(cm_m.sum(axis=1)) == [30] * len(labels)
    assert MLP_PATH.exists()
    assert better == "Classifier 2"
    assert example_category == "late_delivery"
    assert 0.0 <= example_confidence <= 1.0
    report_text = REPORT_PATH.read_text(encoding="utf-8")
    assert STEP1_MARKER in report_text and STEP2_MARKER in report_text
    assert "classify_ticket" in report_text
    print("Step 2 acceptance checks passed.")


if __name__ == "__main__":
    main()

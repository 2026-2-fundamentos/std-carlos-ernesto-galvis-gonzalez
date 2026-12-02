"""P202 - Tokenización de abstracts de Scopus.

Genera en submission/:
    - tokenized_abstracts.csv
    - vocabulary.csv
    - document_term_matrix.npz
    - matrix_metadata.json
"""

import json
import re
from pathlib import Path

import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "scopus_abstracts.csv.gz"
SUBMISSION_DIR = ACTIVITY_DIR / "submission"

TOKEN_PATTERN = re.compile(r"[a-z][a-z\-]+[a-z]")
MIN_DOCUMENT_FREQUENCY = 2


def load_abstracts():
    df = pd.read_csv(DATA_FILE, compression="gzip")
    df = df.dropna(subset=["abstract"]).drop_duplicates(subset=["scopus_record_id"])
    return df.reset_index(drop=True)


def tokenize(text):
    """Minúsculas, tokens alfabéticos de 3+ letras, sin stopwords en inglés."""
    tokens = TOKEN_PATTERN.findall(str(text).lower())
    return [token for token in tokens if token not in ENGLISH_STOP_WORDS]


def main():
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    df = load_abstracts()
    df["tokens"] = df["abstract"].apply(tokenize)
    df["n_tokens"] = df["tokens"].apply(len)

    tokenized = pd.DataFrame(
        {
            "scopus_record_id": df["scopus_record_id"],
            "publication_title": df["publication_title"],
            "n_tokens": df["n_tokens"],
            "tokens": df["tokens"].apply(" ".join),
        }
    )
    tokenized.to_csv(SUBMISSION_DIR / "tokenized_abstracts.csv", index=False)

    # Matriz documento-término a partir de los tokens ya limpios
    vectorizer = CountVectorizer(
        analyzer=lambda tokens: tokens,
        min_df=MIN_DOCUMENT_FREQUENCY,
    )
    matrix = vectorizer.fit_transform(df["tokens"])
    sparse.save_npz(SUBMISSION_DIR / "document_term_matrix.npz", matrix.tocsr())

    terms = vectorizer.get_feature_names_out()
    vocabulary = pd.DataFrame(
        {
            "term_id": range(len(terms)),
            "term": terms,
            "document_frequency": (matrix > 0).sum(axis=0).A1,
            "total_frequency": matrix.sum(axis=0).A1,
        }
    )
    vocabulary.to_csv(SUBMISSION_DIR / "vocabulary.csv", index=False)

    n_docs, n_terms = matrix.shape
    metadata = {
        "source_file": "data/scopus_abstracts.csv.gz",
        "n_documents": int(n_docs),
        "n_terms": int(n_terms),
        "nonzero_entries": int(matrix.nnz),
        "density": float(matrix.nnz / (n_docs * n_terms)),
        "lowercase": True,
        "stop_words": "sklearn ENGLISH_STOP_WORDS",
        "token_pattern": TOKEN_PATTERN.pattern,
        "min_document_frequency": MIN_DOCUMENT_FREQUENCY,
        "row_id_column": "scopus_record_id",
        "row_order_file": "tokenized_abstracts.csv",
        "column_order_file": "vocabulary.csv",
    }
    with open(SUBMISSION_DIR / "matrix_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print(f"Documentos: {n_docs} | Términos: {n_terms}")


if __name__ == "__main__":
    main()

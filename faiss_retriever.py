import pickle
from pathlib import Path

import faiss
import numpy as np
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DATA_DIR = Path("data/2401")
INDEX_DIR = Path("data/faiss")

INDEX_FILE = INDEX_DIR / "scholar.index"
DATA_FILE = INDEX_DIR / "documents.pkl"


class FAISSRetriever:

    def __init__(self):

        INDEX_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        print(
            "Loading FAISS embedding model...",
            flush=True
        )

        self.model = SentenceTransformer(
            MODEL_NAME,
            device="cpu"
        )

        self.index = None
        self.documents = []

        if (
            INDEX_FILE.exists()
            and DATA_FILE.exists()
        ):
            self.load()
        else:
            self.build()

    # ---------------------------------------------------------
    # LOAD EXISTING INDEX
    # ---------------------------------------------------------

    def load(self):

        print(
            "Loading existing FAISS index...",
            flush=True
        )

        self.index = faiss.read_index(
            str(INDEX_FILE)
        )

        with open(
            DATA_FILE,
            "rb"
        ) as f:
            self.documents = pickle.load(f)

        print(
            f"FAISS vectors: {self.index.ntotal}",
            flush=True
        )

    # ---------------------------------------------------------
    # EXTRACT HTML TEXT
    # ---------------------------------------------------------

    def extract_text(
        self,
        html_file
    ):

        with open(
            html_file,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as f:
            html = f.read()

        soup = BeautifulSoup(
            html,
            "html.parser"
        )

        for tag in soup(
            ["script", "style", "nav"]
        ):
            tag.decompose()

        return soup.get_text(
            separator=" ",
            strip=True
        )

    # ---------------------------------------------------------
    # CHUNK DOCUMENT
    # ---------------------------------------------------------

    def chunk_text(
        self,
        text,
        chunk_size=800,
        overlap=100
    ):

        words = text.split()

        chunks = []

        start = 0

        while start < len(words):

            end = min(
                start + chunk_size,
                len(words)
            )

            chunk = " ".join(
                words[start:end]
            )

            if chunk.strip():
                chunks.append(chunk)

            if end >= len(words):
                break

            start = end - overlap

        return chunks

    # ---------------------------------------------------------
    # BUILD FAISS INDEX
    # ---------------------------------------------------------

    def build(self):

        print(
            "Building FAISS index...",
            flush=True
        )

        documents = []

        if not DATA_DIR.exists():
            raise RuntimeError(
                f"Data directory not found: {DATA_DIR}"
            )

        for paper_dir in sorted(
            DATA_DIR.iterdir()
        ):

            if not paper_dir.is_dir():
                continue

            html_file = (
                paper_dir / "doc.html"
            )

            if not html_file.exists():
                continue

            paper_id = paper_dir.name

            print(
                f"Processing {paper_id}...",
                flush=True
            )

            text = self.extract_text(
                html_file
            )

            chunks = self.chunk_text(
                text
            )

            for chunk_id, chunk in enumerate(
                chunks
            ):

                documents.append(
                    {
                        "id": paper_id,
                        "title": paper_id,
                        "chunk_id": chunk_id,
                        "text": chunk
                    }
                )

        if not documents:
            raise RuntimeError(
                "No documents/chunks found."
            )

        print(
            f"Total chunks: {len(documents)}",
            flush=True
        )

        texts = [
            item["text"]
            for item in documents
        ]

        print(
            "Creating embeddings...",
            flush=True
        )

        embeddings = self.model.encode(
            texts,
            batch_size=8,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        dimension = embeddings.shape[1]

        print(
            f"Embedding dimension: {dimension}",
            flush=True
        )

        self.index = faiss.IndexFlatIP(
            dimension
        )

        self.index.add(
            embeddings
        )

        self.documents = documents

        faiss.write_index(
            self.index,
            str(INDEX_FILE)
        )

        with open(
            DATA_FILE,
            "wb"
        ) as f:
            pickle.dump(
                self.documents,
                f
            )

        print(
            f"FAISS index created with "
            f"{self.index.ntotal} vectors.",
            flush=True
        )

    # ---------------------------------------------------------
    # RETRIEVE
    # ---------------------------------------------------------

    def retrieve(
        self,
        query,
        top_k=5
    ):

        if self.index is None:
            raise RuntimeError(
                "FAISS index is not loaded."
            )

        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, index_id in zip(
            scores[0],
            indices[0]
        ):

            if index_id < 0:
                continue

            document = dict(
                self.documents[index_id]
            )

            document["score"] = float(
                score
            )

            results.append(
                document
            )

        return results
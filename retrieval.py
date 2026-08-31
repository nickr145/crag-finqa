import numpy as np
from typing import List, Tuple
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import config


class HybridRetriever:
    def __init__(self, documents: List[str]):
        self.documents = documents

        # Tokenize for BM25
        tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)

        # Dense embeddings
        self.embed_model = SentenceTransformer(config.EMBEDDING_MODEL)
        self.doc_embeddings = self.embed_model.encode(
            documents, convert_to_tensor=False
        )

    def retrieve(
        self, query: str, top_k: int = config.HYBRID_TOP_K
    ) -> List[Tuple[int, str, float]]:
        # Compute BM25 scores
        bm25_scores = self.bm25.get_scores(query.lower().split())

        # Compute Dense cosine similarity
        query_emb = self.embed_model.encode(query, convert_to_tensor=False)
        dense_scores = np.dot(self.doc_embeddings, query_emb) / (
            np.linalg.norm(self.doc_embeddings, axis=1) * np.linalg.norm(query_emb)
            + 1e-9
        )

        # Min-max normalization
        bm25_norm = (bm25_scores - bm25_scores.min()) / (
            bm25_scores.max() - bm25_scores.min() + 1e-9
        )
        dense_norm = (dense_scores - dense_scores.min()) / (
            dense_scores.max() - dense_scores.min() + 1e-9
        )

        hybrid_scores = (config.BM25_WEIGHT * bm25_norm) + (
            config.DENSE_WEIGHT * dense_norm
        )
        top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

        return [
            (idx, self.documents[idx], float(hybrid_scores[idx])) for idx in top_indices
        ]

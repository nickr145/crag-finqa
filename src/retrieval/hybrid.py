import numpy as np
from typing import List, Tuple
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from config.settings import settings


class ProductionRetriever:
    def __init__(self, corpus: List[str]):
        self.corpus = corpus
        self.bm25 = BM25Okapi([doc.lower().split() for doc in corpus])
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.embeddings = self.model.encode(corpus, convert_to_tensor=False)

    def search(
        self, query: str, top_k: int = settings.HYBRID_TOP_K
    ) -> List[Tuple[str, float]]:
        """Perform hybrid BM25 + Dense vector similarity search."""
        bm_scores = self.bm25.get_scores(query.lower().split())
        q_emb = self.model.encode(query, convert_to_tensor=False)

        dense_scores = np.dot(self.embeddings, q_emb) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(q_emb) + 1e-9
        )

        bm_norm = (bm_scores - bm_scores.min()) / (
            bm_scores.max() - bm_scores.min() + 1e-9
        )
        dense_norm = (dense_scores - dense_scores.min()) / (
            dense_scores.max() - dense_scores.min() + 1e-9
        )

        final_scores = 0.4 * bm_norm + 0.6 * dense_norm
        indices = np.argsort(final_scores)[::-1][:top_k]
        return [(self.corpus[i], float(final_scores[i])) for i in indices]

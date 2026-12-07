"""Second-stage reranker: a cross-encoder rescored the vector-search candidates."""
from sentence_transformers import CrossEncoder

from config import RERANK_MODEL

_model = None  # loaded on first use, so importing this file stays cheap


def rerank(question, docs, top_n):
    """Score each (question, chunk) pair together and return the top_n chunks."""
    global _model
    if _model is None:
        _model = CrossEncoder(RERANK_MODEL)
    scores = _model.predict([(question, d.page_content) for d in docs])
    ranked = sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)
    return [d for d, _ in ranked[:top_n]]

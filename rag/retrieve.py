r"""
============================================================================
 retrieve.py  -  Hybrid search + rerank against the Pinecone KB index
============================================================================

WHAT THIS FILE DOES
    One function, search(query) -> list[dict], that:
        1. embeds the query (dense) and encodes it (BM25 sparse)
        2. scales both by alpha and queries Pinecone (hybrid retrieve)
        3. reranks the top candidates with a cross-encoder (precision pass)
        4. returns the top-K, ready to hand to the model

    It is imported directly by tools.py's search_knowledge_base.

WHY HYBRID SEARCH, CONCRETELY
    Try the query "what does error VPN-4092 mean". Pure dense search
    struggles with it - VPN-4091 and VPN-4092 embed almost identically to
    a semantic model, since neither code carries meaning on its own. BM25
    catches the literal token "VPN-4092" and pulls KB-060 (the right
    article) to the top regardless of embedding similarity.

LOADING THE FITTED BM25 ENCODER
    /!\ retrieve.py loads the SAME BM25Encoder that ingest.py fit and saved
        (rag/bm25_support_kb.json). Fitting a NEW encoder here - even on
        the "same" corpus - can produce different term-frequency statistics
        and WILL desync sparse vector dimensions from what was indexed.
        Always load, never re-fit, at query time.
============================================================================
"""

import os

from pinecone import Pinecone
from pinecone_text.sparse import BM25Encoder

from rag.ingest import INDEX_NAME, NAMESPACE, EMBED_MODEL, EMBED_DIM, BM25_PATH

_pc = None
_index = None
_bm25 = None
_reranker = None


def _lazy_init():
    """Connect to Pinecone and load the fitted BM25 encoder + reranker once,
    on first use - not at import time, so importing this module never
    requires a live PINECONE_API_KEY (matters for tests / dry imports)."""
    global _pc, _index, _bm25, _reranker
    if _index is not None:
        return

    _pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    _index = _pc.Index(INDEX_NAME)

    if not os.path.exists(BM25_PATH):
        raise RuntimeError(
            f"No fitted BM25 encoder at {BM25_PATH}. "
            "Run `uv run python -m rag.ingest` first to populate the index."
        )
    _bm25 = BM25Encoder().load(BM25_PATH)

    # Loaded lazily and once - this is a 22MB model file, no reason to pay
    # that cost unless search_knowledge_base is actually called.
    from sentence_transformers import CrossEncoder
    _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def _hybrid_scale(dense: list[float], sparse: dict, alpha: float = 0.7):
    """alpha is NOT a Pinecone query
    parameter, both vectors must be pre-scaled before index.query().

    alpha=1.0 -> pure dense (semantic).  alpha=0.0 -> pure BM25 (keyword).
    The default, 0.7, is balanced but dense-leaning.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    return (
        [v * alpha for v in dense],
        {"indices": sparse["indices"], "values": [v * (1 - alpha) for v in sparse["values"]]},
    )


def _embed_query(text: str) -> list[float]:
    """Same class as ingest.py's _embed_texts - see that docstring for why
    it's the LangChain wrapper and not the (now fully deprecated)
    google.generativeai SDK directly."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBED_MODEL,
        google_api_key=os.environ["GOOGLE_API_KEY"],
    )
    return embeddings.embed_query(text, task_type="retrieval_query", output_dimensionality=EMBED_DIM)


def search(query: str, category: str | None = None, top_k: int = 5, alpha: float = 0.7) -> list[dict]:
    """Hybrid search + cross-encoder rerank against the support KB.

    Args:
        query:    Natural-language search text.
        category: Optional metadata filter - 'billing', 'technical',
                  'returns', 'account', 'escalation'.
        top_k:    How many reranked results to return.
        alpha:    Dense/sparse blend (see _hybrid_scale).

    Returns:
        Up to top_k dicts, best match first:
        {"article_id", "title", "category", "text", "score"}

    EXAMPLE:
        search("what does error VPN-4092 mean")
        -> [{"article_id": "KB-060", "title": "Error VPN-4092: certificate expired",
             "category": "technical", "text": "...", "score": 7.91}, ...]
    """
    _lazy_init()

    dense = _embed_query(query)
    sparse = _bm25.encode_queries([query])[0]
    dense_scaled, sparse_scaled = _hybrid_scale(dense, sparse, alpha=alpha)

    # STAGE 1: hybrid retrieve - cast a slightly wider net than top_k,
    # because reranking works best with more candidates to sort through.
    query_kwargs = dict(
        vector=dense_scaled,
        sparse_vector=sparse_scaled,
        top_k=max(top_k * 4, 20),
        include_metadata=True,
        namespace=NAMESPACE,
    )
    if category:
        query_kwargs["filter"] = {"category": {"$eq": category}}

    hits = _index.query(**query_kwargs)
    candidates = [
        {
            "article_id": m["metadata"]["article_id"],
            "title": m["metadata"]["title"],
            "category": m["metadata"]["category"],
            "text": m["metadata"]["text"],
        }
        for m in hits["matches"]
    ]
    if not candidates:
        return []

    # STAGE 2: cross-encoder rerank - the precision pass. Hybrid retrieve
    # is fast but approximate; the cross-encoder looks at (query, doc)
    # PAIRS together and produces a much more separated, trustworthy score.
    pairs = [(query, c["text"]) for c in candidates]
    scores = _reranker.predict(pairs)
    for c, s in zip(candidates, scores):
        c["score"] = float(s)

    candidates.sort(key=lambda c: c["score"], reverse=True)

    # De-duplicate by article - multiple chunks of the same article can
    # both rank highly; the tool-facing result should be one entry per
    # article, not several near-identical chunks from the same source.
    seen_articles = set()
    deduped = []
    for c in candidates:
        if c["article_id"] in seen_articles:
            continue
        seen_articles.add(c["article_id"])
        deduped.append(c)
        if len(deduped) >= top_k:
            break

    return deduped

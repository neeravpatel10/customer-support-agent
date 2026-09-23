r"""
============================================================================
 ingest.py  -  Populate the Pinecone hybrid index from kb_content.py
============================================================================

WHAT THIS FILE DOES
    Chunks every article in kb_content.py, builds BOTH a dense embedding
    (semantic meaning) and a sparse BM25 vector (exact-token matching) for
    each chunk, and upserts everything to a Pinecone hybrid index.

    Run this ONCE before using the app. search_knowledge_base (in
    tools.py, via retrieve.py) reads from what this script writes.

THE STACK
        chunking    RecursiveCharacterTextSplitter(chunk_size=800, overlap=100)
        dense       Google gemini-embedding-001, 768 dimensions
        sparse      pinecone_text.sparse.BM25Encoder, fit on THIS corpus
        index       metric="dotproduct"  <- the only valid choice for hybrid
                    (cosine silently breaks sparse scoring)

RUN IT
    uv run python -m rag.ingest
    (needs PINECONE_API_KEY and GOOGLE_API_KEY in .env)
============================================================================
"""

import os
import sys

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from pinecone_text.sparse import BM25Encoder

load_dotenv()

# /!\ Both configurable via .env, not hardcoded - Pinecone's free tier caps
#     serverless indexes at 5. A fresh account creates its own; an account
#     already at that cap can point PINECONE_INDEX_NAME at an EXISTING
#     compatible index (dimension=768, metric=dotproduct) and set
#     PINECONE_NAMESPACE to something unused in it, isolating this
#     app's ~53 chunks from whatever else already lives there. Verified
#     against a real account at the cap: create_index() raised
#     ForbiddenError ("max serverless indexes... use namespaces"); reusing
#     an existing 768-dim/dotproduct index under a fresh namespace worked
#     cleanly with zero risk to that index's other data.
INDEX_NAME = os.environ.get("PINECONE_INDEX_NAME", "support-kb-hybrid")
NAMESPACE = os.environ.get("PINECONE_NAMESPACE", "")
# /!\ text-embedding-004 has been fully retired - calling it now returns 404
#     NOT_FOUND. Verified live against the real API which models currently
#     support embedContent: gemini-embedding-001 (stable),
#     gemini-embedding-2(-preview). Using the stable one. It defaults to 3072
#     dimensions; explicit output_dimensionality=768 below keeps the index
#     smaller and cheaper.
EMBED_MODEL = "models/gemini-embedding-001"
EMBED_DIM = 768
BM25_PATH = os.path.join(os.path.dirname(__file__), "bm25_support_kb.json")


def _get_articles():
    from rag.kb_content import ARTICLES
    return ARTICLES


def _embed_texts(texts: list[str]) -> list[list[float]]:
    """Embeds a batch of texts with EMBED_MODEL.

    Uses langchain_google_genai.GoogleGenerativeAIEmbeddings, not the raw
    google.generativeai SDK, which is fully deprecated: "All support for the
    google.generativeai package has ended." The LangChain wrapper insulates
    you from exactly that kind of churn underneath it.

    EXAMPLE: _embed_texts(["reset password"])[0][:3]
        -> [0.0123, -0.0456, 0.0789]   (first 3 of 768 dims)
    """
    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBED_MODEL,
        google_api_key=os.environ["GOOGLE_API_KEY"],
    )
    return embeddings.embed_documents(texts, task_type="retrieval_document", output_dimensionality=EMBED_DIM)


def chunk_articles() -> list[dict]:
    """Splits every article into chunks, keeping metadata attached to each.

    EXAMPLE output shape (one chunk):
        {"chunk_id": "KB-010-0", "article_id": "KB-010",
         "title": "VPN connection troubleshooting", "category": "technical",
         "text": "If a customer reports VPN connection failures..."}
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = []
    for article in _get_articles():
        pieces = splitter.split_text(article["body"])
        for i, piece in enumerate(pieces):
            chunks.append({
                "chunk_id": f"{article['id']}-{i}",
                "article_id": article["id"],
                "title": article["title"],
                "category": article["category"],
                "text": piece,
            })
    return chunks


def build_or_get_index(pc: Pinecone):
    r"""Creates the hybrid index if it doesn't exist yet, else returns it.

    /!\ metric="dotproduct" is not a style choice - it is REQUIRED for
        hybrid search. Sparse (BM25) vectors are not normalised; combining
        a normalised dense vector with a non-normalised sparse vector under
        cosine similarity produces incompatible, meaningless scores. This
        is an easy gotcha to hit.

    /!\ Free-tier accounts cap out at 5 serverless indexes. If creation
        fails with ForbiddenError, this prints Pinecone's own suggested fix
        (reuse an existing compatible index via PINECONE_INDEX_NAME +
        PINECONE_NAMESPACE) rather than a raw traceback.
    """
    from pinecone.exceptions import PineconeApiException

    existing = [idx.name for idx in pc.list_indexes()]
    if INDEX_NAME not in existing:
        try:
            pc.create_index(
                name=INDEX_NAME,
                dimension=EMBED_DIM,
                metric="dotproduct",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        except PineconeApiException as e:
            if "max serverless indexes" not in str(e).lower() and getattr(e, "status_code", None) != 403:
                raise
            print(
                f"\nCould not create index '{INDEX_NAME}' - account is at its serverless index limit.\n"
                f"Fix: set PINECONE_INDEX_NAME in .env to an EXISTING index with "
                f"dimension={EMBED_DIM} and metric=dotproduct, and set PINECONE_NAMESPACE "
                f"to something unused in it (e.g. 'support-kb') to isolate this app's "
                f"data from whatever else lives in that index.\n",
                file=sys.stderr,
            )
            sys.exit(1)
    return pc.Index(INDEX_NAME)


def main():
    if not os.environ.get("PINECONE_API_KEY"):
        print("PINECONE_API_KEY not set. Add it to .env.", file=sys.stderr)
        sys.exit(1)
    if not os.environ.get("GOOGLE_API_KEY"):
        print("GOOGLE_API_KEY not set. Add it to .env.", file=sys.stderr)
        sys.exit(1)

    chunks = chunk_articles()
    print(f"Chunked {len(_get_articles())} articles into {len(chunks)} chunks.")

    # ── Sparse: fit BM25 on THIS corpus, then save it ──────────────────────
    # /!\ BM25Encoder must be FIT on your own corpus, not used pretrained -
    #     it needs real term-frequency statistics from these specific
    #     documents to produce meaningful sparse vectors. It is also saved
    #     to disk so retrieve.py can load the identical fitted encoder
    #     later - encoding a query with a DIFFERENT encoder than the one
    #     used at ingest time produces incompatible sparse vectors.
    print("Fitting BM25Encoder on the corpus...")
    bm25 = BM25Encoder()
    bm25.fit([c["text"] for c in chunks])
    bm25.dump(BM25_PATH)
    print(f"  saved fitted encoder -> {BM25_PATH}")

    # ── Dense: embed every chunk ────────────────────────────────────────────
    print(f"Embedding chunks with {EMBED_MODEL}...")
    dense_vectors = _embed_texts([c["text"] for c in chunks])

    # ── Upsert: dense + sparse + metadata, one record per chunk ────────────
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = build_or_get_index(pc)

    records = []
    for chunk, dense in zip(chunks, dense_vectors):
        sparse = bm25.encode_documents([chunk["text"]])[0]
        records.append({
            "id": chunk["chunk_id"],
            "values": dense,
            # /!\ the key is "sparse_values" (plural) - Pinecone silently
            #     ignores an unrecognised key like "sparse_vector" with NO
            #     error, so a typo here produces dense-only search that
            #     looks like it's working but never uses BM25 at all.
            "sparse_values": sparse,
            "metadata": {
                "article_id": chunk["article_id"],
                "title": chunk["title"],
                "category": chunk["category"],
                "text": chunk["text"],
            },
        })

    ns_label = f"'{INDEX_NAME}' namespace='{NAMESPACE or '(default)'}'"
    print(f"Upserting {len(records)} records to {ns_label}...")
    # Batch upserts - Pinecone recommends <= 100 records per call.
    for i in range(0, len(records), 100):
        index.upsert(vectors=records[i:i + 100], namespace=NAMESPACE)

    stats = index.describe_index_stats()
    ns_entry = (stats.namespaces or {}).get(NAMESPACE)
    ns_count = ns_entry.vector_count if ns_entry is not None else 0
    print(f"Done. Namespace '{NAMESPACE or '(default)'}' now has {ns_count} vectors "
          f"(index total: {stats.total_vector_count}).")


if __name__ == "__main__":
    main()

"""PlowPal: answer agricultural questions from your own documents (RAG).

Retrieval-Augmented Generation in three steps:
  1. index:    split PDFs in data/documents/ into ~800-character chunks, turn
               each into a vector (an "embedding") and store them in Chroma.
  2. retrieve: embed the question and fetch the top_k most similar chunks.
  3. generate: ask an LLM to answer ONLY from those chunks, citing them.
The answer is grounded in documents you chose (e.g. TARI crop guides, MOA
bulletins) instead of whatever the LLM remembers.

Embeddings/LLM run locally with Ollama by default (free, private), or via AWS
Bedrock (`rag.embeddings: bedrock` in config.yaml, as the original project did).
Imports are lazy so the forecasting API works without any of these packages.
"""

from __future__ import annotations

import logging
import shutil

from smart_agri.config import Config

log = logging.getLogger(__name__)

PROMPT = """You are {bot}, an assistant for farmers and agronomists in Taiwan.
Answer the question using ONLY the context below. If the context does not
contain the answer, say you don't know. Answer in the language of the question
(Traditional Chinese or English).

Context:
{context}

---
Question: {question}
"""


class RagUnavailable(RuntimeError):
    pass


def _embeddings(cfg: Config):
    rag = cfg.rag
    try:
        if rag["embeddings"] == "bedrock":
            from langchain_aws import BedrockEmbeddings

            return BedrockEmbeddings(model_id=rag["bedrock_embedding_model"], region_name=rag["bedrock_region"])
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=rag["ollama_embedding_model"], base_url=rag["ollama_base_url"])
    except ImportError as e:
        raise RagUnavailable(f"RAG packages not installed ({e}); pip install -r requirements-rag.txt") from e


def _store(cfg: Config):
    try:
        from langchain_chroma import Chroma
    except ImportError as e:
        raise RagUnavailable(f"RAG packages not installed ({e}); pip install -r requirements-rag.txt") from e
    return Chroma(persist_directory=str(cfg.path("chroma_dir")), embedding_function=_embeddings(cfg))


def chunk_ids(chunks) -> list[str]:
    """Stable ids 'file.pdf:page:n' so re-indexing only adds new chunks."""
    ids, last, n = [], None, 0
    for c in chunks:
        page = f"{c.metadata.get('source')}:{c.metadata.get('page')}"
        n = n + 1 if page == last else 0
        last = page
        c.metadata["id"] = f"{page}:{n}"
        ids.append(c.metadata["id"])
    return ids


def build_index(cfg: Config, reset: bool = False) -> int:
    from langchain_community.document_loaders import PyPDFDirectoryLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    if reset:
        shutil.rmtree(cfg.path("chroma_dir"), ignore_errors=True)
    docs_dir = cfg.path("documents_dir")
    docs_dir.mkdir(parents=True, exist_ok=True)
    docs = PyPDFDirectoryLoader(str(docs_dir)).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=cfg.rag["chunk_size"], chunk_overlap=cfg.rag["chunk_overlap"])
    chunks = splitter.split_documents(docs)
    ids = chunk_ids(chunks)
    db = _store(cfg)
    existing = set(db.get(include=[])["ids"])
    new = [(c, i) for c, i in zip(chunks, ids, strict=True) if i not in existing]
    for start in range(0, len(new), 5000):  # Chroma caps batch size
        batch = new[start:start + 5000]
        db.add_documents([c for c, _ in batch], ids=[i for _, i in batch])
    log.info("RAG index: %d documents, %d chunks, %d new", len(docs), len(chunks), len(new))
    return len(new)


def answer(cfg: Config, question: str) -> dict:
    if not cfg.path("chroma_dir").exists():
        raise RagUnavailable("no document index yet - put PDFs in data/documents and run `python -m smart_agri rag-index`")
    db = _store(cfg)
    results = db.similarity_search_with_score(question, k=cfg.rag["top_k"])
    context = "\n\n---\n\n".join(doc.page_content for doc, _ in results)
    prompt = PROMPT.format(bot=cfg.rag["bot_name"], context=context, question=question)
    try:
        if cfg.rag["llm"] == "bedrock":
            raise RagUnavailable("Bedrock LLM not configured; set rag.llm: ollama or add a Bedrock chat model here")
        from langchain_ollama import OllamaLLM

        text = OllamaLLM(model=cfg.rag["ollama_llm_model"], base_url=cfg.rag["ollama_base_url"]).invoke(prompt)
    except ImportError as e:
        raise RagUnavailable(f"RAG packages not installed ({e})") from e
    except RagUnavailable:
        raise
    except Exception as e:  # LLM server down, model not pulled, ...
        raise RagUnavailable(f"LLM call failed: {e}") from e
    return {"answer": text, "sources": [doc.metadata.get("id") for doc, _ in results]}

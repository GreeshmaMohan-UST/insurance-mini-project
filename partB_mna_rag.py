"""Part B - M&A Knowledge Assistant (LangChain + FAISS RAG).

The ONLY knowledge source is the M&A Due Diligence Playbook PDF.

Pipeline
  1. Load the PDF (PyPDFLoader) and split it into chunks
     (RecursiveCharacterTextSplitter). Chunk size/overlap are compared on a small
     set of labelled questions and the best setting is used.
  2. Embed chunks with a local sentence-transformers model (no API cost).
  3. Store the embeddings in a FAISS vector store built ONLY from the playbook.
  4. Retrieve top-k chunks for a question, pass them to the LLM with a strict
     grounding prompt, return the answer plus the source pages.

Generation needs an OpenAI key (OPENAI_API_KEY). Without one the script still
runs retrieval and shows the retrieved sources, but does not generate an answer.

Usage:
  python partB_mna_rag.py                 # runs chunk experiment, then interactive Q&A
  python partB_mna_rag.py --eval-only     # only the chunk-size experiment
  python partB_mna_rag.py --ask "What is EV/EBITDA?"
"""
import argparse
import os
from pathlib import Path

import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

PDF_PATH = Path(r"C:\Users\290791\Documents\Greesh\Mini project\M&A_Due_Diligence_Playbook.pdf")
INDEX_DIR = Path(__file__).resolve().parent / "faiss_index_mna"
EMBED_MODEL = "text-embedding-3-small"   # used when OPENAI_API_KEY is set
LLM_MODEL = "gpt-4o-mini"


class OfflineTfidfEmbeddings(Embeddings):
    """Fallback embedding model that needs no API key or internet access.
    TF-IDF followed by truncated SVD (LSA), fitted on the playbook chunks only.
    Captures word overlap and some topical similarity, but is weaker than a
    neural embedding model. Used only when no OpenAI key is available."""

    def __init__(self, corpus: list[str], dims: int = 128):
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))
        X = self.vec.fit_transform(corpus)
        self.svd = TruncatedSVD(n_components=min(dims, X.shape[1] - 1), random_state=42)
        self.svd.fit(X)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        emb = self.svd.transform(self.vec.transform(texts))
        norm = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
        return (emb / norm).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


def get_embeddings(chunks_text: list[str]) -> Embeddings:
    if os.environ.get("OPENAI_API_KEY"):
        from langchain_openai import OpenAIEmbeddings
        print(f"Embeddings: OpenAI {EMBED_MODEL}")
        return OpenAIEmbeddings(model=EMBED_MODEL)
    print("Embeddings: offline TF-IDF/LSA fallback (no OPENAI_API_KEY set)")
    return OfflineTfidfEmbeddings(chunks_text)
TOP_K = 4

# Chunk configurations compared in the experiment (size, overlap)
CHUNK_CONFIGS = [(200, 20), (400, 50), (800, 100), (1500, 200)]

# Labelled questions for the experiment: (question, keyword that a relevant chunk must contain)
EVAL_SET = [
    ("What is the purpose of a confidentiality agreement or NDA?", "confidential"),
    ("What does EV/EBITDA mean?", "ev/ebitda"),
    ("What are representations and warranties?", "warrant"),
    ("What is a DCF valuation?", "dcf"),
    ("What are special indemnities used for?", "special indemn"),
    ("What is a TSA in integration planning?", "tsa"),
    ("What are cost synergies?", "synerg"),
    ("What is quality of earnings?", "qoe"),
    ("What is a reverse break fee?", "reverse fee"),
    ("What is an earn-out?", "earn"),
]

SYSTEM_PROMPT = """You are an M&A knowledge assistant. You answer ONLY from the
context passages taken from the M&A Due Diligence Playbook.

Rules:
- Use only the information in the context. Do not use general knowledge,
  the internet or any other source.
- If the answer is not in the context, reply exactly:
  "The information is not available in the M&A Playbook."
  Do not guess and do not fill gaps from memory.
- Be concise but complete. Use short bullet points when listing items.
- Cite the page numbers you used, e.g. (p.2).
- If the context only partly answers the question, give the part that is
  supported and say which part is not covered by the playbook."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def load_pages() -> list[Document]:
    """Task 1.1-1.2: load the PDF and extract its text, one Document per page."""
    docs = PyPDFLoader(str(PDF_PATH)).load()
    print(f"Loaded {len(docs)} pages from {PDF_PATH.name}")
    return docs


def split(docs: list[Document], size: int, overlap: int) -> list[Document]:
    """Task 1.3: divide the document into chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""])
    return splitter.split_documents(docs)


def build_store(chunks: list[Document]) -> FAISS:
    """Task 3: FAISS store containing only chunks from the playbook."""
    embeddings = get_embeddings([c.page_content for c in chunks])  # Task 2: embeddings
    return FAISS.from_documents(chunks, embeddings)


def chunk_experiment(docs) -> tuple[int, int]:
    """Task 1.4: compare chunk sizes/overlaps. Score = share of questions whose
    top-k retrieved chunks contain the expected keyword."""
    print("\n=== Chunk size / overlap experiment ===")
    print(f"{'size':>6} {'overlap':>8} {'chunks':>7} {'hit@%d' % TOP_K:>8}")
    best = None
    for size, overlap in CHUNK_CONFIGS:
        chunks = split(docs, size, overlap)
        store = build_store(chunks)
        hits = 0
        for question, keyword in EVAL_SET:
            top = store.similarity_search(question, k=TOP_K)
            if any(keyword in d.page_content.lower() for d in top):
                hits += 1
        score = hits / len(EVAL_SET)
        print(f"{size:>6} {overlap:>8} {len(chunks):>7} {score:>8.0%}")
        # Prefer the higher score; on a tie prefer the smaller chunk size
        if best is None or score > best[0] or (score == best[0] and size < best[1]):
            best = (score, size, overlap)
    print(f"Selected chunk_size={best[1]}, chunk_overlap={best[2]} (hit rate {best[0]:.0%})")
    return best[1], best[2]


def get_llm():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=LLM_MODEL, temperature=0)


def build_rag_chain(store: FAISS, llm):
    """Task 4: retrieve -> prompt -> LLM -> string answer."""
    retriever = store.as_retriever(search_kwargs={"k": TOP_K})

    def format_docs(docs: list[Document]) -> str:
        return "\n\n".join(f"[p.{d.metadata.get('page', 0) + 1}] {d.page_content}" for d in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def ask(question: str, chain, retriever, show_sources: bool = True) -> None:
    """Task 4.5-4.6: display the answer and the retrieved sources."""
    sources = retriever.invoke(question)
    answer = chain.invoke(question)
    print("\nANSWER:\n" + answer)
    if show_sources:
        print("\nRETRIEVED SOURCES:")
        for i, d in enumerate(sources, 1):
            page = d.metadata.get("page", 0) + 1
            snippet = " ".join(d.page_content.split())[:300]
            print(f"  [{i}] p.{page}: {snippet}...")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--ask", type=str, default=None)
    args = parser.parse_args()

    docs = load_pages()

    size, overlap = chunk_experiment(docs)
    if args.eval_only:
        return

    chunks = split(docs, size, overlap)
    store = build_store(chunks)
    store.save_local(str(INDEX_DIR))
    print(f"\nFAISS index with {len(chunks)} chunks saved to {INDEX_DIR}")

    if not os.environ.get("OPENAI_API_KEY"):
        print("\nOPENAI_API_KEY not set: generation is disabled. Retrieval only.")
        questions = [args.ask] if args.ask else [q for q, _ in EVAL_SET[:2]]
        for q in questions:
            print(f"\nQ: {q}")
            for i, d in enumerate(store.similarity_search(q, k=TOP_K), 1):
                print(f"  [{i}] p.{d.metadata.get('page', 0) + 1}: "
                      f"{' '.join(d.page_content.split())[:200]}...")
        return

    chain, retriever = build_rag_chain(store, get_llm())
    if args.ask:
        print(f"\nQ: {args.ask}")
        ask(args.ask, chain, retriever)
        return

    print("\nM&A Knowledge Assistant. Type a question, or 'exit' to quit.")
    while True:
        q = input("\nQ: ").strip()
        if q.lower() in {"exit", "quit", ""}:
            break
        ask(q, chain, retriever)


if __name__ == "__main__":
    main()

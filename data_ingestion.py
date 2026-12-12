from pathlib import Path
from src.config import get_settings
from src.ingestion import ingest_directory, SUPPORTED, run_ingestion_job as _run_ingestion_job
from src.vectorstore import ensure_vector_store

ROOT = Path(__file__).resolve().parent
DOCUMENTS_DIR = ROOT / "documents"


def run_ingestion_job(job_id: str, file_path: str):
    """Callable background-job entry point; state is persisted in SQLite."""
    return _run_ingestion_job(job_id, file_path)


def main():
    s = get_settings()

    if s.embedding_provider == "openai" and not s.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")
    if s.embedding_provider not in {"openai", "ollama", "huggingface"}:
        raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {s.embedding_provider}")
    if s.vector_store_provider == "pinecone" and not s.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing. Add it to your .env file.")

    print("=" * 68)
    print("CloudOps Sentinel - Knowledge Base Ingestion")
    print("=" * 68)
    print(f"Embedding provider     : {s.embedding_provider}")
    print(f"Embedding model        : {s.embedding_model}")
    print(f"Vector store           : {s.vector_store_provider}")
    if s.vector_store_provider == "chroma":
        print(f"Chroma collection      : {s.chroma_collection_name}")
        print(f"Chroma directory       : {s.chroma_directory}")
    else:
        print(f"Pinecone index         : {s.pinecone_index_name}")
        print(f"Pinecone namespace     : {s.pinecone_namespace}")
    print(f"Documents directory    : {DOCUMENTS_DIR}")
    print()

    ensure_vector_store()
    print(f"[1/2] {s.vector_store_provider} vector store is ready.")

    files = [
        p for p in sorted(DOCUMENTS_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED
    ] if DOCUMENTS_DIR.exists() else []

    if not files:
        print("[2/2] No supported documents found. Add files to ./documents and run again.")
        return

    print(f"[2/2] Ingesting {len(files)} document(s)...")
    for path in files:
        print(f"      - {path.name}")

    total_chunks = ingest_directory(DOCUMENTS_DIR)

    print()
    print("Knowledge base is ready.")
    print(f"Indexed chunks: {total_chunks}")
    if s.vector_store_provider == "chroma":
        print(f"Collection: {s.chroma_collection_name}")
    else:
        print(f"Index: {s.pinecone_index_name}")
        print(f"Namespace: {s.pinecone_namespace}")


if __name__ == "__main__":
    main()

from pathlib import Path
from typing import List
from hashlib import sha256
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from docx import Document as DocxDocument
from src.config import get_settings
from src.vectorstore import get_vector_store



SUPPORTED = {".pdf", ".txt", ".md", ".docx"}


def _load_docx(path: Path) -> List[Document]:
    doc = DocxDocument(path)
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return [Document(page_content=text, metadata={"source": str(path), "title": path.name})]



def load_file(path: Path) -> List[Document]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        docs = PyPDFLoader(str(path)).load()
    elif ext in {".txt", ".md"}:
        docs = TextLoader(str(path), encoding="utf-8").load()
    elif ext == ".docx":
        docs = _load_docx(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Use PDF, TXT, MD, or DOCX.")

    for d in docs:
        d.metadata.setdefault("source", str(path))
        d.metadata.setdefault("title", path.name)
        d.metadata["document_name"] = path.name
    return docs



def _stable_chunk_id(path: Path, chunk: Document, position: int) -> str:
    """Stable IDs make repeat ingestion idempotent instead of creating duplicates."""
    material = f"{path.name}|{position}|{chunk.page_content}".encode("utf-8")
    digest = sha256(material).hexdigest()[:24]
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "-" for c in path.stem)[:60]
    return f"{safe_stem}-{position}-{digest}"




def ingest_file(path: Path, progress_callback=None) -> int:
    if progress_callback: progress_callback({"stage":"loading","chunks_indexed":0})
    docs = load_file(path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=160,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
        s = get_settings()
        chunk.metadata["knowledge_base"] = (
            s.chroma_collection_name
            if s.vector_store_provider == "chroma"
            else s.pinecone_namespace
        )

    if progress_callback: progress_callback({"stage":"indexing","chunks_total":len(chunks),"chunks_indexed":0})
    ids = [_stable_chunk_id(path, chunk, i) for i, chunk in enumerate(chunks)]
    get_vector_store().add_documents(chunks, ids=ids)
    if progress_callback: progress_callback({"stage":"completed","chunks_total":len(chunks),"chunks_indexed":len(chunks)})
    return len(chunks)




def ingest_directory(directory: Path) -> int:
    total = 0
    if not directory.exists():
        return 0
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            total += ingest_file(path)
    return total


def namespace() -> str:
    s = get_settings()
    return s.chroma_collection_name if s.vector_store_provider == "chroma" else s.pinecone_namespace

def run_ingestion_job(job_id: str, file_path: str):
    from src.db import update_ingestion_job
    try:
        update_ingestion_job(job_id, "processing", {"stage":"starting","chunks_indexed":0})
        count = ingest_file(Path(file_path), lambda p: update_ingestion_job(job_id, "processing", p))
        update_ingestion_job(job_id, "completed", {"stage":"completed","chunks_indexed":count})
    except Exception as exc:
        update_ingestion_job(job_id, "failed", {"stage":"failed"}, str(exc))
        raise

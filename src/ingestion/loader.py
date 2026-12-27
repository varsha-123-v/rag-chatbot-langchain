import json
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
OCR_CACHE_DIR = Path(".cache/ocr")

_ocr_engine = None


def _get_ocr_engine():
    """Lazy-load RapidOCR only when a PDF page actually needs OCR."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


def _cache_file_for(file_path: Path) -> Path:
    """Return a cache file path unique to the file's name and size."""
    stat = file_path.stat()
    safe_name = f"{file_path.stem}_{stat.st_size}.json"
    return OCR_CACHE_DIR / safe_name


def _load_ocr_cache(cache_path: Path) -> dict[str, str]:
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_ocr_cache(cache_path: Path, cache: dict[str, str]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")


def _ocr_pdf_pages(file_path: Path, page_indices: list[int], dpi: int = 160) -> dict[int, str]:
    """Open a PDF once, OCR only requested uncached pages, and cache results to disk."""
    import pymupdf

    cache_path = _cache_file_for(file_path)
    cache = _load_ocr_cache(cache_path)
    results: dict[int, str] = {}
    missing_indices: list[int] = []

    for idx in page_indices:
        key = str(idx)
        if key in cache:
            results[idx] = cache[key]
        else:
            missing_indices.append(idx)

    if not missing_indices:
        return results

    ocr = _get_ocr_engine()
    with pymupdf.open(str(file_path)) as pdf:
        for idx in missing_indices:
            print(f"  [OCR] '{file_path.name}' page {idx + 1} (first time only, caching)...")
            pix = pdf[idx].get_pixmap(dpi=dpi)
            ocr_out, _ = ocr(pix.tobytes("png"))
            text = "\n".join(line[1] for line in ocr_out).strip() if ocr_out else ""
            cache[str(idx)] = text
            results[idx] = text
            _save_ocr_cache(cache_path, cache)

    return results


def load_single_file(
    file_path: Path,
    use_ocr: bool = True,
    max_pages: int | None = None,
) -> list[Document]:
    """Load one supported file into a list of LangChain Document objects.

    For PDFs, tries fast text extraction first (PyPDFLoader) and falls back
    to local OCR (with disk caching) only for pages with no selectable text.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if file_path.stat().st_size == 0:
        raise ValueError(f"File is empty (0 bytes): {file_path.name}")

    ext = file_path.suffix.lower()

    if ext == ".pdf":
        loader = PyPDFLoader(str(file_path))
        documents = loader.load()
        if max_pages is not None:
            documents = documents[:max_pages]

        empty_indices = [
            doc.metadata.get("page", 0)
            for doc in documents
            if not doc.page_content.strip()
        ]

        ocr_texts: dict[int, str] = {}
        if empty_indices and use_ocr:
            ocr_texts = _ocr_pdf_pages(file_path, empty_indices)

        for doc in documents:
            page_idx = doc.metadata.get("page", 0)
            if doc.page_content.strip():
                doc.metadata["extraction_method"] = "pypdf"
            elif page_idx in ocr_texts:
                doc.page_content = ocr_texts[page_idx]
                doc.metadata["extraction_method"] = "ocr"
            else:
                doc.metadata["extraction_method"] = "empty"

    elif ext in {".txt", ".md"}:
        loader = TextLoader(str(file_path), encoding="utf-8", autodetect_encoding=True)
        documents = loader.load()
        for doc in documents:
            doc.metadata["extraction_method"] = "text"
    else:
        raise ValueError(f"Unsupported file type '{ext}' for file: {file_path.name}")

    # Add clean metadata for easier source citations later
    for doc in documents:
        doc.metadata["file_name"] = file_path.name
        if "page" in doc.metadata:
            doc.metadata["page_number"] = doc.metadata["page"] + 1

    return documents


def load_documents_from_directory(
    directory_path: str | Path,
    use_ocr: bool = True,
    max_pages_per_pdf: int | None = None,
) -> list[Document]:
    """Load all supported documents from a folder (including subfolders)."""
    dir_path = Path(directory_path)
    if not dir_path.exists() or not dir_path.is_dir():
        raise NotADirectoryError(f"Directory not found: {dir_path}")

    all_documents: list[Document] = []

    for file_path in sorted(dir_path.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            docs = load_single_file(file_path, use_ocr=use_ocr, max_pages=max_pages_per_pdf)
            non_empty = sum(1 for d in docs if d.page_content.strip())
            all_documents.extend(docs)
            print(f"Loaded '{file_path.name}' -> {len(docs)} page(s), {non_empty} with text")
        except Exception as exc:
            print(f"Warning: Skipping '{file_path.name}' due to error: {exc}")

    return all_documents


if __name__ == "__main__":
    loaded_docs = load_documents_from_directory("data", max_pages_per_pdf=None)
    print(f"\nTotal Document objects loaded: {len(loaded_docs)}")

    for doc in loaded_docs[:3]:
        print("\n--- Sample Document ---")
        print("Metadata:", doc.metadata)
        print("Characters:", len(doc.page_content))
        print("Preview (first 300 chars):")
        print(doc.page_content[:300])

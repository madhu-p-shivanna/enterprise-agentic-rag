
from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def load_document(file_path: str | Path) -> list[Document]:
    """Load a PDF, DOCX, or TXT file into LangChain documents."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file, received: {path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {extension}. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if extension == ".pdf":
        documents = []
        reader = PdfReader(str(path))

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": str(path.resolve()),
                            "file_name": path.name,
                            "page": page_number,
                            "file_type": "pdf",
                        },
                    )
                )

        return documents

    if extension == ".docx":
        docx_file = DocxDocument(str(path))
        text = "\n".join(
            paragraph.text
            for paragraph in docx_file.paragraphs
            if paragraph.text.strip()
        )

    else:  # .txt
        text = path.read_text(encoding="utf-8-sig")

    if not text.strip():
        return []

    return [
        Document(
            page_content=text,
            metadata={
                "source": str(path.resolve()),
                "file_name": path.name,
                "file_type": extension.lstrip("."),
            },
        )
    ]


def load_documents_from_directory(
    directory: str | Path,
) -> list[Document]:
    """Load all supported documents from a directory and its subdirectories."""
    folder = Path(directory)

    if not folder.exists() or not folder.is_dir():
        raise NotADirectoryError(f"Directory not found: {folder}")

    documents = []

    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            documents.extend(load_document(path))

    return documents
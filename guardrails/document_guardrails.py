"""Security screening for retrieved enterprise documents."""

from langchain_core.documents import Document

from guardrails.prompt_guardrails import (
    detect_prompt_injection,
)


def get_document_security_issues(
    document: Document,
) -> list[str]:
    """Identify security issues in document content and source metadata."""

    if not isinstance(document, Document):
        return ["invalid_document_type"]

    issues = []

    content = document.page_content

    if not isinstance(content, str):
        return ["invalid_document_content"]

    if not content.strip():
        issues.append("empty_document_content")

    else:

        content_categories = detect_prompt_injection(
            content
        )

        for category in content_categories:

            issues.append(
                f"content:{category}"
            )

    metadata = document.metadata

    if not isinstance(metadata, dict):
        issues.append("invalid_document_metadata")
        return issues

    file_name = metadata.get(
        "file_name",
        "Unknown",
    )

    if (
        not isinstance(file_name, str)
        or not file_name.strip()
    ):

        issues.append("invalid_source_filename")

    else:

        filename_categories = detect_prompt_injection(
            file_name
        )

        for category in filename_categories:

            issues.append(
                f"metadata:file_name:{category}"
            )

    page = metadata.get("page")

    if page is not None:

        if type(page) is not int or page < 0:

            issues.append("invalid_source_page")

    return issues


def is_document_safe(
    document: Document,
) -> bool:
    """Return True when no document security issues are detected."""

    return not get_document_security_issues(
        document
    )


def filter_safe_documents(
    documents: list[Document],
) -> tuple[list[Document], int]:
    """Retain accepted documents and count rejected documents."""

    safe_documents = []

    rejected_count = 0

    for document in documents:

        if is_document_safe(document):

            safe_documents.append(document)

        else:

            rejected_count += 1

    return safe_documents, rejected_count
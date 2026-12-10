
from pathlib import Path

from ingestion.upload_processor import process_uploaded_files


class MockUploadedFile:
    """Simulate a file uploaded through Streamlit."""

    def __init__(self, file_path: Path):
        self.name = file_path.name
        self.content = file_path.read_bytes()

    def getvalue(self):
        return self.content


def main():
    sample_path = Path("data/sample_documents/sample.txt")

    if not sample_path.exists():
        raise FileNotFoundError(sample_path)

    uploaded_file = MockUploadedFile(sample_path)

    print("\nTEST 1: Processing uploaded document")

    file_count, chunk_count = process_uploaded_files(
        [uploaded_file]
    )

    print("Files processed:", file_count)
    print("Chunks created:", chunk_count)

    assert file_count == 1
    assert chunk_count > 0

    print("\nUPLOAD PROCESSOR TEST PASSED!")


if __name__ == "__main__":
    main()

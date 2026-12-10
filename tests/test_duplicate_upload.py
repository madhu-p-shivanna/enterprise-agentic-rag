
from pathlib import Path

from ingestion.upload_processor import process_uploaded_files


class MockUploadedFile:
    """Simulate a file uploaded through Streamlit."""

    def __init__(self, file_path):
        self.name = file_path.name
        self.content = file_path.read_bytes()

    def getvalue(self):
        return self.content


def main():
    sample_path = Path("data/sample_documents/sample.txt")

    uploaded_file = MockUploadedFile(sample_path)

    print("\n========== TEST 1 ==========")
    print("Uploading document for the first time")

    files_1, chunks_1 = process_uploaded_files([uploaded_file])

    print("Files indexed:", files_1)
    print("Chunks indexed:", chunks_1)

    print("\n========== TEST 2 ==========")
    print("Uploading the SAME document again")

    files_2, chunks_2 = process_uploaded_files([uploaded_file])

    print("Files indexed:", files_2)
    print("Chunks indexed:", chunks_2)

    assert files_2 == 0, "Duplicate file was indexed!"
    assert chunks_2 == 0, "Duplicate chunks were created!"

    print("\nSUCCESS: Duplicate detection test passed!")


if __name__ == "__main__":
    main()

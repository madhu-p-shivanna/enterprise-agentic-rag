# Enterprise Agentic RAG & AI Knowledge Automation Platform

An enterprise-focused Retrieval-Augmented Generation (RAG) application that enables users to upload internal knowledge documents and ask natural-language questions, with answers generated from retrieved document context.

The platform combines document ingestion, semantic search, LangGraph-based workflow orchestration, LLM-powered answer generation, and automated evaluation.

## Project Overview

Organizations often store important information across HR policies, employee handbooks, IT support documentation, and other internal knowledge sources.

Finding accurate answers manually can be time-consuming.

This project demonstrates an AI-powered knowledge assistant designed to:

- Ingest PDF, DOCX, and TXT documents.
- Convert document content into searchable vector embeddings.
- Retrieve relevant information using semantic similarity.
- Generate context-aware answers using a large language model.
- Provide document source references.
- Return a fallback response when relevant information is unavailable.
- Support duplicate document detection and document deletion.
- Evaluate answer correctness, source matching, and groundedness.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| User Interface | Streamlit |
| Workflow Orchestration | LangGraph |
| LLM Integration | LangChain and Groq |
| Vector Database | ChromaDB |
| Embedding Model | Sentence Transformers (all-MiniLM-L6-v2) |
| Document Processing | PyPDF, python-docx, LangChain Text Splitters |
| Evaluation | Automated test cases and LLM-as-Judge |
| Containerization | Docker |
| Version Control | Git and GitHub |

## Current Implementation Status

The application has been tested locally using Streamlit and Docker.

Implemented capabilities include document upload, indexing, retrieval, question answering, duplicate detection, document deletion, persistent vector storage, and automated RAG evaluation.

The evaluation pipeline currently uses a small set of three test cases. Broader evaluation, security hardening, and cloud deployment remain future improvements.

## System Architecture

The application follows a Retrieval-Augmented Generation (RAG) architecture, separating document ingestion, retrieval, answer generation, and evaluation.

### High-Level Architecture

```text
                 USER
                   |
                   v
            Streamlit Interface
                   |
          +--------+--------+
          |                 |
          v                 v
    Document Upload     User Question
          |                 |
          v                 v
    Document Loader     LangGraph Workflow
    (PDF/DOCX/TXT)           |
          |                 v
          v           Semantic Retrieval
    Text Chunking            |
          |                 v
          v           Relevance Filtering
    Local Embeddings          |
          |           +------+------+
          v           |             |
    ChromaDB Store    Relevant    No Relevant
          |           Context       Context
          |             |             |
          +------------>|             v
                        v        Fallback Answer
                   Groq LLM
                        |
                        v
                  Generated Answer
                        |
                        v
               Streamlit Interface
```

### Document Ingestion Pipeline

1. Users upload supported documents through the Streamlit interface.
2. The document loader extracts text and metadata.
3. Text is divided into smaller chunks for semantic retrieval.
4. The Sentence Transformers model generates vector embeddings.
5. Chunks and their metadata are stored in ChromaDB.
6. SHA-256 file hashes help detect duplicate uploads.

### Question-Answering Pipeline

1. A user submits a natural-language question.
2. The LangGraph workflow coordinates retrieval and answer generation.
3. ChromaDB retrieves semantically similar document chunks.
4. Retrieved results are filtered using a relevance threshold.
5. Relevant document context is provided to the Groq-hosted LLM.
6. The application returns a generated answer with source information.
7. If no sufficiently relevant context is available, the workflow returns a fallback response.

### Evaluation Pipeline

The evaluation module checks the RAG system using predefined questions and expected results.

Current evaluation checks include:

- **Answer correctness:** Whether the generated answer contains expected factual information.
- **Source matching:** Whether the expected source document is identified.
- **Groundedness:** Whether the generated answer is supported by retrieved context, assessed using an LLM-as-judge.
- **Fallback behavior:** Whether the system responds appropriately when relevant context is unavailable.

Evaluation results can be saved as timestamped JSON reports for later inspection.

The initial evaluation dataset contains three test cases. These tests demonstrate the evaluation workflow but do not establish comprehensive system reliability.

## Installation and Local Setup

### Prerequisites

Before running the application, ensure you have:

- Python 3.11
- Git
- An API key for Groq
- Internet access for the initial embedding-model download and LLM requests

### 1. Clone the Repository

```bash
git clone https://github.com/madhu-p-shivanna/enterprise-agentic-rag.git
cd enterprise-agentic-rag
```



### 2. Create a Virtual Environment

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install -r requirements-deploy.txt
```

The first run may require additional time to download the Sentence Transformers embedding model.

### 4. Configure Environment Variables

Copy the example environment configuration file:

```powershell
Copy-Item .env.example .env
```

Open the `.env` file and replace `your_groq_api_key_here` with your own Groq API key.

```dotenv
GROQ_API_KEY=your_groq_api_key_here
```

Never commit actual API keys or the `.env` file to GitHub.

### 5. Start the Streamlit Application

Run the following command from the project root:

```powershell
python -m streamlit run app/streamlit_app.py
```

Open the application in your browser:

http://localhost:8501

### 6. Test the Application

1. Upload a supported PDF, DOCX, or TXT document.
2. Wait for document indexing to complete.
3. Enter a question related to the uploaded document.
4. Review the generated answer and source information.
5. Test duplicate upload detection by uploading the same document again.
6. Test document deletion and confirm that deleted content is no longer retrieved.

## Configuration Notes

The application uses local Sentence Transformers embeddings and a Groq-hosted LLM.

The embedding model runs locally after download, while answer generation requires access to the configured Groq service.

ChromaDB stores indexed document data locally. The application is currently intended for local demonstration and development rather than unrestricted public deployment.

## Docker Deployment

The application can run inside a Docker container, providing a consistent runtime environment without requiring users to install Python dependencies directly on their computers.

### Prerequisites

- Docker Desktop or Docker Engine
- A valid Groq API key
- Sufficient disk space for the container image, Python dependencies, and embedding model

### 1. Build the Docker Image

From the project root, run:

```powershell
docker build -t enterprise-agentic-rag:1.0 .
```

The first build may take several minutes because the application installs machine-learning dependencies.

### 2. Run the Docker Container

Create a `.env` file containing your Groq API key, then run:

```powershell
docker run -d `
  --name enterprise-agentic-rag `
  -p 8501:8501 `
  --env-file .env `
  -v enterprise-rag-data:/app/storage `
  enterprise-agentic-rag:1.0
```

This command:

- Starts the application in the background.
- Exposes Streamlit on port 8501.
- Loads environment variables from the local `.env` file.
- Mounts a named Docker volume for persistent application storage.

### 3. Access the Application

Open:

http://localhost:8501

### 4. View Container Logs

```powershell
docker logs enterprise-agentic-rag
```

### 5. Stop and Restart the Container

Stop:

```powershell
docker stop enterprise-agentic-rag
```

Restart:

```powershell
docker start enterprise-agentic-rag
```

### 6. Remove the Container

```powershell
docker stop enterprise-agentic-rag
docker rm enterprise-agentic-rag
```

The named volume `enterprise-rag-data` is retained when the container is removed.

Recreating the container with the same volume allows the application to access its previously persisted ChromaDB data.

### Persistence Verification

The following Docker behaviors were tested locally:

- Document upload and indexing
- Retrieval and question answering
- Duplicate document detection
- Document deletion
- Retrieval fallback after deletion
- Document re-upload after deletion
- Persistence across container restarts
- Persistence after container removal and recreation using the same named volume

These tests validate the local Docker workflow. Cloud deployment, multi-user operation, security hardening, and performance under production workloads have not yet been validated.

## RAG Evaluation and Testing

The project includes an automated evaluation pipeline to assess retrieval and answer-generation behavior.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Answer Correctness | Checks whether the generated answer contains the expected factual information |
| Source Matching | Verifies that the expected document is identified among the returned sources |
| Groundedness | Uses a Groq-powered LLM-as-judge to assess whether the answer is supported by retrieved context |
| Fallback Accuracy | Checks whether the system returns the expected fallback behavior when relevant context is unavailable |

### Evaluation Test Cases

The current evaluation dataset includes three questions:

| Test ID | Test Scenario | Expected Information |
|---|---|---|
| EVAL_001 | Employee learning allowance | INR 15,000 |
| EVAL_002 | Annual leave request process | HR portal |
| EVAL_003 | Maternity leave entitlement | 26 weeks |

### Latest Verified Evaluation Result

**3 out of 3 evaluation test cases passed** during local testing.

This result confirms that the implemented evaluation checks passed for the current small test dataset. It should not be interpreted as a general accuracy guarantee.

### Run the Evaluation

From the project root, with the virtual environment activated and required environment variables configured:

```powershell
python -m evaluation.evaluate_rag
```

The evaluation script produces results and saves timestamped JSON reports under `evaluation/reports/`.

Generated reports are excluded from Git version control.

### Automated Testing Framework

The project includes a persistent pytest-based automated testing
framework covering production components, application integration,
and security regression scenarios.

The default test suite is located under `tests/automated/`.
Live-marked tests are excluded from default execution through
the project's pytest configuration.

#### Verified Automated Testing Results

| Testing Category | Passed Tests |
|---|---:|
| Framework Smoke Tests | 10 |
| Production Unit Tests | 597 |
| LangGraph Integration Tests | 40 |
| FastAPI Integration Tests | 76 |
| Streamlit Integration Tests | 49 |
| LangGraph Security Regression Tests | 12 |
| FastAPI Security Regression Tests | 6 |
| Streamlit Security Regression Tests | 6 |
| **Total Passed** | **796** |

The final verified local execution completed with 796 passing
tests, zero failures, and one intentionally deselected live-marker
example.

Execution time with coverage instrumentation: 69.13 seconds.

#### Production Code Coverage

Coverage was measured across eight production Python packages:
`app`, `agents`, `graph`, `guardrails`, `ingestion`, `retrieval`,
`evaluation`, and `tools`.

| Coverage Metric | Verified Result |
|---|---:|
| Total Executable Statements | 1,300 |
| Covered Statements | 1,012 |
| Uncovered Statements | 288 |
| Statement Coverage | 77.85% |
| Total Branch Destinations | 388 |
| Covered Branch Destinations | 273 |
| Uncovered Branch Destinations | 115 |
| Branch Coverage | 70.36% |
| **Combined Coverage** | **76.13%** |

#### Key Component Coverage

| Production Component | Combined Coverage |
|---|---:|
| Multi-LLM Factory | 100% |
| Intent Router | 100% |
| General Knowledge Agent | 100% |
| RAG Answer Agent | 90% |
| FastAPI | 100% |
| Authentication | 100% |
| Rate Limiting | 100% |
| Security Guardrail Modules | 100% |
| LangGraph Orchestration | 99% |
| Streamlit Application | 87% |

Component-level percentages are rounded as reported by coverage.py.

#### Security Regression Testing

The automated framework includes 24 dedicated security regression
tests across LangGraph, FastAPI, and Streamlit.

The tested scenarios include:

- Fail-closed security behavior.
- Input and output screening failures.
- Sensitive information and error sanitization.
- Unsafe document exclusion.
- Malformed response handling.
- Conversation history preservation.
- Security component failure and recovery.

#### Run the Automated Test Suite

From the project root, with the virtual environment activated:

```powershell
python -m pytest tests/automated -q
```

Run the dedicated security regression suite:

```powershell
python -m pytest tests/automated/regression -v
```

#### Generate Production Coverage Reports

Execute the complete automated suite with statement and branch
coverage enabled:

```powershell
python -m pytest tests/automated -q --cov=app --cov=agents --cov=graph --cov=guardrails --cov=ingestion --cov=retrieval --cov=evaluation --cov=tools --cov-branch --cov-report=term-missing
```

Generate a machine-readable JSON coverage report:

```powershell
python -m coverage json -o coverage.json
```

Generate an interactive HTML coverage report:

```powershell
python -m coverage html -d htmlcov
```

Open the HTML report on Windows:

```powershell
Start-Process "htmlcov/index.html"
```

#### Testing Strategy and Limitations

The permanent automated testing framework uses mocked dependencies
to validate application behavior while minimizing reliance on live
LLM services.

Earlier development tests separately verified document ingestion,
duplicate detection, document deletion, embedding caching,
retrieval relevance, and RAG evaluation.

These historical tests are not all included in the default permanent
automated testing suite.

Additional automated coverage for ingestion, retrieval, evaluation,
legacy components, and remaining browser-level workflows is deferred
to future enhancements.

Code coverage measures execution of production code and does not
guarantee factual accuracy, complete security, or the absence of defects.

## Future Improvements

The following capabilities are planned but are not part of the currently verified implementation:

- Input validation and prompt-injection defenses
- Sensitive-information protection and access controls
- Authentication and role-based authorization
- FastAPI endpoints for external application integration
- Observability, logging, and monitoring
- CI/CD automation using GitHub Actions
- Expanded evaluation datasets and regression testing
- Cloud deployment and production configuration
- Multi-user support and performance testing

## Project Scope

This project demonstrates an enterprise-oriented RAG workflow, including document management, semantic retrieval, LLM integration, automated evaluation, and Docker containerization.

It is currently a portfolio and local demonstration project, not a production-certified enterprise system.

## Project Structure

```text
enterprise-agentic-rag/
├── agents/                  # Reserved for future agent components
├── app/                     # Streamlit application and configuration
├── data/
│   └── sample_documents/    # Sample documents for testing
├── evaluation/              # RAG evaluation and groundedness checks
├── graph/                   # LangGraph RAG workflow
├── ingestion/               # Document loading, chunking, and uploads
├── retrieval/               # ChromaDB vector storage and retrieval
├── storage/                 # Local persistent data (Git-ignored)
├── tests/                   # Component and workflow tests
├── .dockerignore
├── .env.example   
├── .gitignore
├── Dockerfile
├── requirements-deploy.txt
├── requirements.txt
└── README.md
```

## Development Status

The current version supports local document ingestion, semantic retrieval, LLM-powered question answering, source identification, document management, automated evaluation, and Docker execution.

The project is under active development. Planned work includes stronger security controls, broader evaluation coverage, API integration, CI/CD, and cloud deployment.

## Disclaimer

This project is intended for learning, demonstration, and portfolio purposes. Sample employee policies and benefits are illustrative and should not be interpreted as official organizational policies.
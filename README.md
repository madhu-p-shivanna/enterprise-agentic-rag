# Enterprise Agentic RAG & AI Knowledge Automation Platform

An enterprise-focused Retrieval-Augmented Generation (RAG) application that enables users to upload internal knowledge documents and ask natural-language questions, with answers generated from retrieved document context.

The platform combines document ingestion, semantic search, LangGraph-based workflow orchestration, LLM-powered answer generation, and automated evaluation. It includes a Streamlit interface, a protected FastAPI service, automated CI testing, and a private AWS Lightsail deployment.

**Verified milestones:** 796 automated tests passed, 76.13% combined code coverage, and a 70.2% reduction in Docker image disk usage. Cloud smoke tests verified the core application workflows.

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
| Default LLM | OpenAI GPT-OSS 120B via Groq |
| Vector Database | ChromaDB |
| Embedding Model | Sentence Transformers (all-MiniLM-L6-v2) |
| Deep Learning Framework | CPU-only PyTorch in deployment image |
| Document Processing | PyPDF, python-docx, LangChain Text Splitters |
| REST API | FastAPI and Uvicorn |
| API Security | API key authentication, rate limiting, concurrency controls |
| AI Guardrails | Input, document, prompt, and output validation |
| Evaluation | Automated test cases and LLM-as-judge |
| Automated Testing | pytest and pytest-cov |
| Continuous Integration | GitHub Actions |
| Containerization | Docker |
| Cloud Infrastructure | AWS Lightsail (Ubuntu 24.04 LTS) |
| Secure Remote Access | SSH local port forwarding |
| Version Control | Git and GitHub |

## Current Implementation Status

The Stage 1 implementation has been developed, tested locally, containerized
using Docker, and deployed on AWS Lightsail.

Implemented capabilities include:

- Document ingestion for PDF, DOCX, and TXT files
- Semantic retrieval using Sentence Transformers and ChromaDB
- LangGraph-based agentic question routing and execution
- Document-grounded question answering with source attribution
- Calculator tool integration and general knowledge answering
- Duplicate document detection and document deletion
- Persistent vector storage and embedding model caching
- Input, document, prompt, and output guardrails
- FastAPI REST API with API key authentication
- API rate limiting and concurrency controls
- Automated RAG evaluation with groundedness assessment
- Automated regression testing and branch coverage reporting
- GitHub Actions continuous integration
- Optimized Docker deployment using CPU-only PyTorch
- AWS Lightsail deployment with restricted SSH access

The latest local automated test execution completed with 796 passing tests,
one deselected test, and 76.13% combined statement and branch coverage.

Core application workflows have also been verified on AWS Lightsail through
a private SSH tunnel. Production-scale performance, multi-user isolation,
and comprehensive security validation remain future improvements.

## System Architecture

The application follows a Retrieval-Augmented Generation (RAG) architecture, separating document ingestion, retrieval, answer generation, and evaluation.

### High-Level Architecture

The following diagram is a conceptual view of the workflow. It shows the
three question-routing paths rather than every internal LangGraph node.

```mermaid
flowchart TD
    UI[Streamlit UI] --> UP[Document upload]
    UP --> LOAD[Load and validate documents]
    LOAD --> CHUNK[Split into chunks]
    CHUNK --> EMB[Local embeddings]
    EMB --> DB[(ChromaDB)]

    UI --> Q[Question]
    API[FastAPI REST API] --> AUTH[API key and resource controls]
    AUTH --> Q
    Q --> ROUTE[LangGraph intent routing]
    ROUTE --> RET[Semantic retrieval]
    DB --> RET
    RET --> REL{Relevant context?}
    REL -->|Yes| RAG[Document-grounded answer]
    REL -->|No| FALL[Insufficient-information response]
    ROUTE --> CALC[Calculator workflow]
    ROUTE --> GEN[General knowledge agent]
    RAG --> LLM[Groq-hosted LLM]
    GEN --> LLM
    LLM --> OUT[Answer and validation]
    CALC --> OUT
    FALL --> OUT
```

Input, document, prompt, and output safeguards are applied at the
appropriate stages. Streamlit and FastAPI invoke the application
workflow independently; Streamlit is not a client of the REST API.
The AWS containers have separate ChromaDB volumes, as shown in the
cloud deployment section.

### Document Ingestion Pipeline

1. Users upload supported documents through the Streamlit interface.
2. The document loader extracts text and metadata.
3. Text is divided into smaller chunks for semantic retrieval.
4. The Sentence Transformers model generates vector embeddings.
5. Chunks and their metadata are stored in ChromaDB.
6. SHA-256 file hashes help detect duplicate uploads.

### Question-Answering Pipeline

1. The user submits a question through Streamlit or the authenticated REST API.
2. The LangGraph workflow routes the question to the document retrieval,
   calculator, or general knowledge path.
3. For document questions, ChromaDB retrieves semantically similar chunks.
4. Retrieved results are filtered using a relevance threshold.
5. Relevant context is provided to the Groq-hosted LLM to generate a
   document-grounded answer with source information.
6. If sufficient context is unavailable, the document workflow returns
   an insufficient-information response.
7. Calculation and general knowledge questions use their respective
   workflow paths instead of requiring a retrieved document.
8. Guardrails and validation checks help constrain unsafe inputs and outputs.

The REST API also enforces application API key authentication and
process-local resource limits.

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

Create the environment configuration file if one does not already exist:

```powershell
if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
}
```

Open the `.env` file and configure your Groq API key.

```dotenv
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
GROQ_TIMEOUT=30
GROQ_MAX_RETRIES=2
```

The default model is accessed through Groq and does not require an
OpenAI API key. Optional provider settings are documented in
`.env.example`.

For REST API authentication, generate a separate application API key.
Run this command only for a new configuration or when intentionally
rotating an existing application key:

```powershell
python -c "import secrets; from dotenv import set_key; set_key('.env', 'APP_API_KEY', secrets.token_urlsafe(32), quote_mode='never'); print('Application API key configured successfully.')"
```

The default API resource protection settings are:

```dotenv
API_RATE_LIMIT_REQUESTS=10
API_RATE_LIMIT_WINDOW_SECONDS=60
API_MAX_CONCURRENT_REQUESTS=3
```

Keep credentials private. Never commit the `.env` file, actual API keys,
or private SSH keys to GitHub. Use unquoted environment values when
passing the file to Docker with `--env-file`.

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

### 7. Start the REST API (Optional)

With the virtual environment active and the application API key
configured, start the API from the project root:

```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for interactive API documentation.

| Method | Endpoint | Authentication |
|---|---|---|
| GET | /health | Not required |
| POST | /ask | Application API key in the `X-API-Key` header |

Example request body for `POST /ask`:

```json
{
  "question": "Calculate (25 + 15) * 3"
}
```

Example verified response:

```json
{
  "question": "Calculate (25 + 15) * 3",
  "intent": "calculator",
  "answer": "120.0",
  "sources": [],
  "validation_status": "passed_calculator"
}
```

Do not publish actual API keys in screenshots, example requests, or
logs. For simultaneous service deployment, use the separate Docker
volumes described below rather than assuming a shared embedded database.

## Configuration Notes

The application uses local Sentence Transformers embeddings and a
Groq-hosted large language model.

The default LLM is `openai/gpt-oss-120b`, accessed through the Groq API.
An OpenAI API key is not required when using the default Groq provider.

The embedding model runs locally after its initial download, while
LLM-powered processing requires access to the configured provider.

ChromaDB provides persistent vector storage. Docker deployments use named
volumes to preserve indexed documents across container recreation.

Environment variables and API credentials are managed through a `.env`
file that is excluded from version control. The `.env.example` file
provides a configuration template without actual credentials.

The FastAPI service requires a valid application API key for protected
endpoints and implements request rate limiting and concurrency controls.

The AWS deployment uses private SSH tunneling rather than unrestricted
public access to the application services.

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
  -p 127.0.0.1:8501:8501 `
  --env-file .env `
  -v enterprise-rag-data:/app/storage `
  enterprise-agentic-rag:1.0
```

This command:

- Starts the application in the background.
- Publishes Streamlit on local loopback port 8501 for local access.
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

These tests validate document lifecycle management and persistent storage
in the local Docker environment.

The application has subsequently been deployed on AWS Lightsail, where
core Streamlit and FastAPI workflows have been verified through private
SSH tunneling. The cloud deployment uses separate named Docker volumes
for each service; the local persistence tests do not constitute a cloud
backup or disaster recovery test.

Production-scale workloads, multi-user isolation, comprehensive
security validation, and disaster recovery remain future improvements.

## AWS Lightsail Cloud Deployment

The Enterprise Agentic RAG platform has been deployed and functionally
validated on AWS Lightsail using Docker containers and restricted
SSH-based access.

### Cloud Infrastructure

| Component | Configuration |
|---|---|
| Cloud Provider | Amazon Web Services (AWS) |
| Cloud Service | Amazon Lightsail |
| Region | Mumbai (ap-south-1) |
| Operating System | Ubuntu 24.04 LTS |
| CPU | 2 vCPUs, x86_64 |
| Memory | 4 GB RAM |
| Storage | 80 GB SSD |
| Containerization | Docker |
| Web UI service | Streamlit |
| REST API service | FastAPI and Uvicorn |
| LLM Provider | Groq |
| LLM Model | openai/gpt-oss-120b |
| Embeddings | CPU-based Sentence Transformers |
| Vector Database | ChromaDB |
| Remote Access | SSH local port forwarding |

### Cloud Deployment Architecture

```mermaid
flowchart TD
    U[Local browser or API client] --> T[SSH tunnel - TCP 22]
    T --> F[AWS Lightsail restricted firewall]
    F --> SSH[SSH server and local port forwarding]
    SSH --> S[Streamlit container - host loopback 8501]
    SSH --> A[FastAPI container - host loopback 8000]
    S --> G1[LangGraph Workflow]
    A --> G2[LangGraph Workflow]
    G1 --> V1[(Streamlit ChromaDB Volume)]
    G2 --> V2[(API ChromaDB Volume)]
    G1 --> L[Groq LLM Service]
    G2 --> L
```

The application ports are bound to the server's loopback interface
and are not exposed directly to the public internet.

### Prepare the AWS Instance

Connect to an Ubuntu-based Lightsail instance using SSH.

```bash
sudo apt update
sudo apt upgrade -y
sudo apt install -y docker.io docker-buildx git
sudo systemctl enable --now docker
```

Clone the repository and build the Docker image:

```bash
git clone https://github.com/madhu-p-shivanna/enterprise-agentic-rag.git
cd enterprise-agentic-rag

sudo docker build -t enterprise-agentic-rag:stage1 .
```

For a fresh deployment, create a private `.env` file from
`.env.example`. Configure a valid Groq API key, the application API
key and the selected model. Use unquoted values for Docker env-file
compatibility.

Generate the application API key using a cryptographically secure
URL-safe random token with 32 bytes of randomness. Never commit or
publicly display actual credentials.

```bash
chmod 600 .env
```

### Deploy the Streamlit Container

```bash
sudo docker run -d \
  --name enterprise-agentic-rag-ui \
  --restart unless-stopped \
  --env-file .env \
  -p 127.0.0.1:8501:8501 \
  -v enterprise-rag-ui-storage:/app/storage \
  enterprise-agentic-rag:stage1
```

### Deploy the FastAPI Container

```bash
sudo docker run -d \
  --name enterprise-agentic-rag-api \
  --restart unless-stopped \
  --env-file .env \
  -p 127.0.0.1:8000:8000 \
  -v enterprise-rag-api-storage:/app/storage \
  enterprise-agentic-rag:stage1 \
  python -m uvicorn app.api:app --host 0.0.0.0 --port 8000
```

The containers use separate persistent Docker volumes. Documents
indexed through Streamlit are not automatically shared with the API
container.

### Verify Container Health

On the server, check that both containers are running:

```bash
sudo docker ps
curl -fsS http://127.0.0.1:8501/_stcore/health
curl -fsS http://127.0.0.1:8000/health
```

The verified Streamlit response was `ok`; the FastAPI response
reported a healthy service.

### Secure Remote Access

Configure the Lightsail firewall to allow TCP port 22 only from the
administrator's current public IP address, together with the Lightsail
browser SSH recovery option.

Do not expose ports 8000 or 8501 directly to the public internet.

Store the SSH private key securely outside the repository and restrict
its file permissions. Verify the server host-key fingerprint through
the trusted Lightsail browser SSH session before accepting the first
connection.

On the local computer, establish SSH port forwarding:

```bash
ssh -4 -i PATH_TO_PRIVATE_KEY -o IdentitiesOnly=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -N -L 127.0.0.1:8503:127.0.0.1:8501 -L 127.0.0.1:8002:127.0.0.1:8000 ubuntu@SERVER_PUBLIC_IP
```

Replace the placeholders with the actual private-key path and server
IP address. Keep the SSH tunnel running while accessing the services.

| Service | Local Access URL |
|---|---|
| Streamlit UI | http://127.0.0.1:8503 |
| FastAPI Swagger UI | http://127.0.0.1:8002/docs |
| FastAPI Health Check | http://127.0.0.1:8002/health |

If the administrator's public IP address changes, update the
restricted SSH firewall rule.

### Docker Image Optimization

The deployment image uses CPU-only PyTorch, cached dependency
installation layers and a reduced Docker build context.

| Metric | Original Image | Optimized Image | Reduction |
|---|---:|---:|---:|
| Disk Usage | 10.6 GB | 3.16 GB | 70.2% |
| Content Size | 3.46 GB | 666 MB | 80.8% |

The optimized image was successfully built on Windows and AWS Linux.
CPU-only PyTorch operation was verified on AWS.
The smoke-tested AWS image was built from source commit `9009f47`;
the updated Groq model was configured explicitly in the server's
environment file. The repository's default model was subsequently
updated and regression-tested locally.

### Cloud Smoke Test Results

Verified on 22 December 2026.

| Test | Result |
|---|---|
| Streamlit and FastAPI health checks | Passed |
| Secure SSH port forwarding | Passed |
| Document ingestion and embedding generation | Passed |
| Document retrieval and source attribution | Passed |
| Document-based question answering | Passed |
| Calculator question answering | Passed |
| General knowledge question answering | Passed |
| Insufficient information handling | Passed with observation |
| Swagger UI accessibility | Passed |
| Unauthorized API request rejection (HTTP 401) | Passed |
| Authenticated API request execution | Passed |

The unsupported-question test correctly avoided inventing a bonus
amount. However, its description of the retrieved document was
overly broad. Improving the precision of fallback responses remains
a future enhancement.

### Cloud Resource Utilization

The following measurements were collected after the functional
smoke tests using `docker stats`, `free -h` and `df -h /`.

| Component | Observed Usage |
|---|---:|
| Streamlit Container Memory | 543.5 MiB |
| FastAPI Container Memory | 427.7 MiB |
| Combined Container Memory | 971.2 MiB |
| Combined Container CPU | 0.59% |
| Available Server Memory | 2.3 GiB |
| Disk Utilization | 11% |

These measurements represent a post-workload snapshot and are not
peak-load, concurrency or production performance benchmarks.

### Deployment Scope and Limitations

- Private cloud deployment intended for controlled portfolio demonstrations.
- REST API protected through application API key authentication.
- API rate limiting and concurrency protection operate within a single process.
- Streamlit and FastAPI maintain independent document storage.
- Local Docker volumes are not external backups.
- Public HTTPS deployment, multi-user authentication, shared document
  storage and distributed rate limiting remain future improvements.
- Monitor AWS credits and resource usage. Stopping a Lightsail instance
  does not eliminate its instance charges.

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

### Latest Verified RAG Evaluation Result

**3 out of 3 evaluation test cases passed** during earlier local testing
with the previously configured LLM.

The evaluation checked answer correctness, source matching, groundedness,
and fallback behavior on the small evaluation dataset.

After migrating to `openai/gpt-oss-120b`, automated regression testing
and cloud functional smoke tests passed, with the fallback wording
observation documented in the cloud results above.

The historical three-case live RAG evaluation has not been repeated
with the newly configured model. These results do not establish a
general accuracy guarantee.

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

The latest verified local execution on 22 December 2026 completed with 796 passing
tests, zero failures, and one intentionally deselected live-marker
example.

Execution time with coverage instrumentation: 94.09 seconds.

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

#### Continuous Integration

GitHub Actions runs the automated tests using the workflow in
`.github/workflows/ci.yml`, checks dependency consistency, and generates
statement and branch coverage reports and JUnit test results. The
pipeline uploads test and coverage artifacts. Continuous deployment
to AWS is not configured; the cloud deployment was performed manually.

#### Run the Automated Test Suite

From the project root, with the virtual environment activated, install the
test dependencies and run the automated suite:

```powershell
python -m pip install -r requirements-dev.txt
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

The following enhancements are planned for subsequent development stages:

- Expanded automated test coverage for ingestion, retrieval, and evaluation
- Larger and more diverse RAG evaluation datasets
- Advanced retrieval techniques, including hybrid search and reranking
- More comprehensive prompt-injection and adversarial security testing
- Multi-user authentication and role-based access control (RBAC)
- Tenant-level document isolation
- Centralized logging, monitoring, and application observability
- Distributed rate limiting and concurrency management
- Continuous deployment automation
- HTTPS configuration and secure public deployment
- Automated backups and disaster recovery
- Load testing, scalability, and performance benchmarking

## Project Scope

This project demonstrates an end-to-end, enterprise-oriented Agentic AI
and Retrieval-Augmented Generation platform covering:

- Document ingestion and lifecycle management
- Semantic search and vector database integration
- Agentic workflow orchestration using LangGraph
- LLM integration and tool-based question answering
- Guardrails and API security controls
- Automated evaluation and regression testing
- REST API development
- Continuous integration using GitHub Actions
- Docker containerization and AWS cloud deployment

The project demonstrates practical AI engineering, software testing,
API development, and cloud deployment skills.

It is a cloud-deployed portfolio and demonstration application,
not a production-certified enterprise system.

## Project Structure

```text
enterprise-agentic-rag/
├── .github/
│   └── workflows/           # GitHub Actions CI pipeline
├── agents/                  # Intent routing and answer generation
├── app/                     # Streamlit, FastAPI, configuration and security
├── data/
│   └── sample_documents/    # Sample enterprise documents
├── evaluation/              # RAG evaluation and groundedness checks
├── graph/                   # LangGraph workflow orchestration
├── guardrails/              # Input, document, prompt and output safeguards
├── ingestion/               # Document loading, chunking and processing
├── retrieval/               # ChromaDB vector storage and semantic retrieval
├── storage/                 # Local persistent data (Git-ignored)
├── tests/
│   └── automated/           # Automated regression test suite
├── tools/                   # Calculator and expression extraction
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── requirements-deploy.txt
├── requirements-dev.txt
├── requirements.txt
└── README.md
```

This is a summary of the main implementation components, not an
exhaustive listing of every file.

## Development Status

### Stage 1 - Core Implementation and Cloud Deployment

- [x] Document ingestion and semantic retrieval
- [x] Persistent ChromaDB vector storage
- [x] LangGraph agentic workflow orchestration
- [x] Document-grounded question answering
- [x] Calculator and general knowledge capabilities
- [x] Document lifecycle management
- [x] Automated RAG evaluation
- [x] Application guardrails
- [x] FastAPI REST API
- [x] API key authentication and resource protection
- [x] Automated testing and coverage reporting
- [x] GitHub Actions continuous integration
- [x] Optimized Docker containerization
- [x] AWS Lightsail cloud deployment
- [x] Private access through SSH tunneling
- [x] Cloud functional verification

### Stage 2 - Advanced Enterprise Enhancements

Planned enhancements include broader evaluation coverage, advanced
retrieval, multi-user security, production observability, continuous
deployment, and scalability improvements.

## Disclaimer

This project is intended for learning, demonstration, and portfolio purposes. Sample employee policies and benefits are illustrative and should not be interpreted as official organizational policies.

# AskMyDocs — Chat With Your Documents

AskMyDocs is a local Retrieval-Augmented Generation (RAG) application that lets users upload multiple documents and ask questions grounded in their content. It combines local sentence-transformer embeddings, a FAISS vector index, Groq-hosted language models, LangChain, and an interactive Streamlit interface.

The application retrieves the most relevant passages for each question, asks the selected Groq model to answer only from that context, and displays the response with source references.

## Features

- Upload and process multiple documents in one session
- Ask conversational questions through a polished chat interface
- Generate local embeddings with `all-MiniLM-L6-v2`
- Retrieve relevant document chunks with FAISS
- Choose between fast and detailed Groq models
- Receive formatted Markdown answers with source citations
- Inspect the exact passages retrieved for each answer
- Keep the Groq API key in session memory instead of writing it to disk
- Store uploaded files and session indexes in an isolated temporary directory
- Clear uploaded documents, the vector index, and chat history from the UI

## Supported file formats

| Format | Extensions | Loader |
| --- | --- | --- |
| PDF | `.pdf` | PyPDFLoader |
| Plain text | `.txt` | TextLoader |
| Markdown | `.md` | Built-in text reader |
| CSV | `.csv` | CSVLoader |
| Microsoft Word | `.docx` | Docx2txtLoader |
| Microsoft Excel | `.xlsx` | UnstructuredExcelLoader |
| JSON | `.json` | Built-in JSON reader |

> Scanned or image-only PDFs require an OCR step before upload. The current loader extracts embedded PDF text but does not perform OCR.

## How the pipeline works

```mermaid
flowchart LR
    A[Upload documents] --> B[Load and normalize text]
    B --> C[Split text into overlapping chunks]
    C --> D[Create local embeddings]
    D --> E[(FAISS vector index)]
    F[User question] --> G[Embed question]
    G --> E
    E --> H[Retrieve relevant passages]
    H --> I[Groq language model]
    F --> I
    I --> J[Grounded answer with sources]
```

1. Uploaded files are saved to a temporary, session-specific workspace.
2. LangChain loaders convert each supported file into document objects.
3. `RecursiveCharacterTextSplitter` creates overlapping chunks.
4. Sentence Transformers generates a 384-dimensional embedding for each chunk.
5. FAISS stores the embeddings and performs similarity search.
6. The retrieved passages, source labels, and user question are sent to Groq.
7. The model produces a Markdown response using only the retrieved context.

## Technology stack

- [Streamlit](https://streamlit.io/) — web interface and session state
- [LangChain](https://www.langchain.com/) — document abstractions, loaders, splitting, and model integration
- [Groq](https://groq.com/) — hosted LLM inference
- [FAISS](https://github.com/facebookresearch/faiss) — local vector similarity search
- [Sentence Transformers](https://www.sbert.net/) — local embedding generation
- [uv](https://docs.astral.sh/uv/) — Python dependency and environment management

## Project structure

```text
RAG/
├── streamlit_app.py       # Main AskMyDocs web application
├── app.py                 # Original command-line pipeline example
├── src/
│   ├── data_loader.py     # Load PDF, TXT, CSV, DOCX, XLSX, and JSON files
│   ├── embedding.py       # Chunk documents and generate embeddings
│   ├── vectorstore.py     # Build, save, load, and query a FAISS index
│   └── search.py          # Original Groq RAG search helper
├── data/                  # Local documents used by the CLI example
├── faiss_store/           # Local persisted index used by the CLI example
├── pyproject.toml         # Project metadata and dependencies
├── requirements.txt       # pip-compatible dependency list
├── uv.lock                # Reproducible uv dependency lockfile
└── README.md
```

The Streamlit application creates a separate temporary FAISS index for uploaded files. It does not use or overwrite the CLI example's `faiss_store/` directory. Both `data/` and `faiss_store/` are ignored by Git because they may contain private source text.

## Prerequisites

- Python 3.13 or newer
- A [Groq API key](https://console.groq.com/keys)
- Internet access during initial setup and for Groq inference

The embedding model is downloaded from Hugging Face the first time it is used. After it is cached locally, document embedding can run without downloading the model again.

## Installation

### Option 1: uv (recommended)

Clone the repository and enter the project directory:

```bash
git clone <your-repository-url>
cd RAG
```

Create the environment and install the locked dependencies:

```bash
uv sync
```

Start the application:

```bash
uv run streamlit run streamlit_app.py
```

### Option 2: pip

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies and start Streamlit:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Streamlit will display the local application URL in the terminal, typically `http://localhost:8501`.

## Usage

1. Open the Streamlit application in your browser.
2. Enter your Groq API key in the sidebar.
3. Select an answer model and the number of context passages to retrieve.
4. Upload one or more supported documents.
5. Select **Process documents** and wait for the knowledge base to finish building.
6. Ask questions in the chat input.
7. Expand **View retrieved passages** beneath an answer to inspect its supporting context.
8. Select **Clear documents & chat** when you want to remove the current session data.

## Available Groq models

| UI option | Model ID | Best for |
| --- | --- | --- |
| Llama 3.1 8B · Fast | `llama-3.1-8b-instant` | Low-latency questions and shorter documents |
| Llama 3.3 70B · Detailed | `llama-3.3-70b-versatile` | More detailed synthesis and complex questions |

Model availability is controlled by Groq and may change over time. Update `MODEL_OPTIONS` in `streamlit_app.py` if a model is renamed or retired.

## Configuration

The default retrieval settings are defined in the source code:

| Setting | Default |
| --- | --- |
| Embedding model | `all-MiniLM-L6-v2` |
| Chunk size | 1,000 characters |
| Chunk overlap | 200 characters |
| Retrieved passages | 4, configurable from 2–8 in the UI |
| LLM temperature | 0.15 |

The Groq API key is entered through the sidebar. The Streamlit application does not require a `.env` file and does not persist the submitted key.

## Privacy and security

- Uploaded files are written to an isolated operating-system temporary directory.
- Each Streamlit session receives its own FAISS index.
- Selecting **Clear documents & chat** removes the session's temporary workspace.
- The Groq API key remains in Streamlit session memory and is not saved by the application.
- Retrieved document context is sent to Groq to generate each answer. Do not upload sensitive documents unless this matches your data-handling requirements.
- Local `.env` files are excluded through `.gitignore`. Never commit API keys to GitHub.

For a public deployment, add authentication, file-size limits, rate limiting, monitoring, and a formal data-retention policy.

## Troubleshooting

### The first document-processing run is slow

The sentence-transformer model must be downloaded and loaded on its first use. Later runs use the local cache.

### Groq rejects the API key

Confirm that the key is active, begins with `gsk_`, and was pasted without spaces. Generate a replacement from the Groq console if necessary.

### A document produces no searchable text

Check that the file is not empty, corrupted, password-protected, or image-only. Run OCR on scanned PDFs before uploading them.

### Answers do not contain the expected detail

- Ask a more specific question.
- Increase **Context passages** in the sidebar.
- Try the detailed model.
- Confirm that the expected text appears in the retrieved-passages section.

## Future improvements

- OCR support for scanned PDFs and images
- Hybrid keyword and vector retrieval
- Reranking retrieved passages
- Streaming model responses
- Downloadable conversation history
- Persistent authenticated user workspaces
- Automated evaluation for retrieval and answer quality

## Contributing

Issues and pull requests are welcome. When contributing, keep API keys and private documents out of commits, and test the Streamlit interface before opening a pull request.

## License

No license has been added yet. Add a `LICENSE` file before distributing or accepting external contributions so the permitted uses are explicit.

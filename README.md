# PDF-RAG: Agentic Multimodal RAG System

A FastAPI-based backend system for agentic multimodal Retrieval-Augmented Generation (RAG) with PDF document processing capabilities.

## Project Structure

```
PDF-RAG/
├── app/                    # Main application package
│   ├── main.py            # FastAPI application entry point
│   ├── api/               # API routes and endpoints
│   ├── services/          # Business logic and service layer
│   ├── rag/               # RAG pipeline components
│   ├── db/                # Database models and connections
│   ├── models/            # Data models and schemas
│   └── utils/             # Utility functions and helpers
├── data/                  # Data storage
│   ├── raw_pdfs/          # Input PDF files
│   └── processed/         # Processed and indexed documents
├── scripts/               # Utility scripts for setup, processing, etc.
└── README.md              # This file
```

## Pipeline Overview

The system follows an agentic multimodal RAG pipeline with the following stages:

### 1. Document Ingestion
- **Input**: PDF files placed in `data/raw_pdfs/`
- **Processing**: Extract text, images, and metadata from PDFs
- **Output**: Structured document chunks stored in `data/processed/`

### 2. Multimodal Processing
- **Text Extraction**: Extract and clean text content from PDFs
- **Image Extraction**: Extract images, charts, and diagrams
- **Metadata Extraction**: Extract document metadata (title, author, dates, etc.)
- **Chunking**: Split documents into semantically meaningful chunks

### 3. Embedding Generation
- **Text Embeddings**: Generate vector embeddings for text chunks
- **Image Embeddings**: Generate vector embeddings for extracted images
- **Multimodal Fusion**: Combine text and image embeddings for unified search

### 4. Vector Storage
- **Indexing**: Store embeddings in a vector database
- **Metadata Storage**: Store document metadata and chunk relationships
- **Index Management**: Maintain and update vector indices

### 5. Query Processing
- **Query Understanding**: Parse and understand user queries
- **Query Expansion**: Enhance queries with context and synonyms
- **Multimodal Retrieval**: Retrieve relevant text and image chunks

### 6. RAG Generation
- **Context Assembly**: Combine retrieved chunks with query context
- **LLM Integration**: Generate responses using retrieved context
- **Response Formatting**: Format and structure final responses

### 7. Agentic Orchestration
- **Task Planning**: Break down complex queries into subtasks
- **Tool Selection**: Choose appropriate tools and retrieval strategies
- **Iterative Refinement**: Refine queries and retrieval based on intermediate results
- **Response Synthesis**: Combine multiple retrieval results into coherent answers

## Technology Stack

- **Framework**: FastAPI
- **Python**: 3.10+
- **Package Management**: Poetry
- **Vector Database**: (To be determined)
- **LLM Integration**: (To be determined)
- **PDF Processing**: (To be determined)
- **Embedding Models**: (To be determined)

## Setup

### Prerequisites
- Python 3.10 or higher
- Poetry (install from [poetry.pypa.io](https://python-poetry.org/docs/#installation))
- **Poppler** (required for PDF parsing) - see installation instructions below

### Installing Poppler

Poppler is a PDF rendering library required by the `unstructured` library for PDF processing.

#### Windows
1. Download poppler from: [poppler-windows releases](https://github.com/oschwartz10612/poppler-windows/releases/)
2. Extract the zip file to a location (e.g., `C:\poppler`)
3. Add the `bin` folder to your system PATH:
   - Open System Properties > Environment Variables
   - Edit the `Path` variable
   - Add: `C:\poppler\Library\bin` (or your extraction path\bin)
4. Restart your terminal/IDE
5. Verify installation by running: `pdfinfo -v`

**Alternative (using conda):**
```bash
conda install -c conda-forge poppler
```

#### macOS
```bash
brew install poppler
```

**Or using conda:**
```bash
conda install -c conda-forge poppler
```

#### Linux
**Ubuntu/Debian:**
```bash
sudo apt-get install poppler-utils
```

**Fedora/RHEL:**
```bash
sudo dnf install poppler-utils
```

**Arch:**
```bash
sudo pacman -S poppler
```

**Or using conda:**
```bash
conda install -c conda-forge poppler
```

### Installation

1. Clone the repository
2. Install Poppler (see instructions above)
3. Install Python dependencies:
   ```bash
   poetry install
   ```
   Or if using pip:
   ```bash
   pip install -r requirements.txt
   ```

4. Activate the virtual environment:
   ```bash
   poetry shell
   ```

5. Run the development server:
   ```bash
   uvicorn app.main:app --reload
   ```

## Development

### Adding Dependencies
```bash
poetry add <package-name>
```

### Adding Dev Dependencies
```bash
poetry add --group dev <package-name>
```

## API Endpoints

(To be implemented)

## Future Enhancements

- [ ] WebSocket support for streaming responses
- [ ] Authentication and authorization
- [ ] Multi-tenant support
- [ ] Advanced caching strategies
- [ ] Monitoring and logging
- [ ] Docker containerization
- [ ] CI/CD pipeline

## License

(To be determined)


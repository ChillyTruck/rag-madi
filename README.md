# MADI-RAG: A 100% Local, Privacy-First Knowledge Assistant

![RAG](https://img.shields.io/badge/Architecture-RAG-blue) ![Local](https://img.shields.io/badge/Execution-100%25%20Local-success) ![Cost](https://img.shields.io/badge/Cost-Zero-brightgreen)

Welcome to the **MADI-RAG** project. 

If you've ever finished a Master's degree or worked on a massive project and thought, *"I know I have a slide or a piece of code about this somewhere, but I can't find it,"* this repository is for you.

I built this Retrieval-Augmented Generation (RAG) system to act as a personal, intelligent copilot for all the knowledge, datasets, presentations, and code I accumulated during my Master's in Data Analysis and AI (MADI). 

More importantly, I built it to prove a point: **we can build powerful, context-aware AI tools without compromising privacy or paying API subscriptions.**

## 🎯 The Core Philosophy (Why build this?)

When designing this system, I established a few non-negotiable rules. These principles mimic the constraints we often face in enterprise environments when dealing with proprietary or highly confidential data:

1. **Absolute Privacy:** Our data is ours. None of the academic materials, personal notes, or proprietary code ever leaves the local machine. There are no calls to OpenAI, Anthropic, or any external cloud provider. 
2. **Zero Cost (€0):** By running everything locally, there are no API tokens to track, no unexpected billing surprises, and no subscription fees. Whether you make 5 or 5,000 queries, the cost remains zero.
3. **Future-Proofing:** Cloud services come and go. APIs change their pricing models. Because this RAG relies entirely on open-source libraries, local weights, and local databases, it will continue to work perfectly even if the original providers disappear tomorrow.
4. **Enterprise Applicability:** This project serves as a robust proof-of-concept for corporate environments. The exact same architecture can be safely deployed on on-premise servers where strict data governance rules make public LLMs an unacceptable security risk.

## 🏗️ Architectural Decisions & Tech Stack

While it's tempting to grab a high-level framework like LangChain or LlamaIndex to get something running in 10 lines of code, I deliberately chose a **"No-Framework"** approach. 

Building the pipeline directly with foundational libraries provided maximum control, a deeper understanding of the inner workings, and allowed me to tailor optimizations specifically for a local, CPU-bound environment. Here is how I approached the architecture:

### 1. Vector Store: ChromaDB
We needed a vector database that offered zero-configuration local persistence and robust metadata filtering. While FAISS is incredibly fast, it lacks built-in document and metadata storage—requiring extra scaffolding. ChromaDB perfectly handles our scale (tens of thousands of chunks) and seamlessly saves the index to an SQLite file acting as the system's persistent memory.

### 2. Embeddings Model: `BAAI/bge-m3`
The knowledge base is inherently bilingual—Spanish texts, English slides, mixed annotations, and Python/R code. Lightweight English-only models (like `all-MiniLM-L6-v2`) were immediately discarded. `bge-m3` is the state-of-the-art for multilingual retrieval. It generates 1024-dimensional vectors and, while slightly heavier (~2.2 GB), its retrieval accuracy across languages is unmatched and completely worth the disk space.

### 3. Large Language Model (LLM): Gemma 3 4B (via Ollama)
The challenge here was finding a model that is smart enough to synthesize complex AI concepts but light enough to run efficiently on standard hardware (16GB RAM) without a dedicated NVIDIA GPU. `gemma3:4b` was the sweet spot. It offers an exceptional quality-to-resource ratio, excellent reasoning, native Spanish support, and a massive 128K context window. Operations are served locally via Ollama.

### 4. Custom Data Loaders
Real-world data is messy. The source directory contained everything from PDFs to Jupyter Notebooks. Standard, one-size-fits-all loaders often fail or extract dirty text. Instead, I built a custom modular Loader Map supporting various formats:
* `.pdf` (using PyMuPDF for reliable text extraction)
* `.ipynb` (parsing nbformat to cleanly separate Markdown and Code cells)
* `.pptx`, `.docx` (standard python-pptx/docx libraries)
* `.py`, `.R` (Custom code extractors)
* `.txt`, `.tex`, `.html`

### 5. Resumable Batch Indexing & Unique Identifiers
Generating embeddings for >50,000 chunks on a standard CPU is a long-running, memory-intensive marathon. Trying to process a single massive batch is a recipe for silent crashes and Out-Of-Memory (OOM) errors. To make the pipeline rock-solid, I implemented:
* **Batch-based saving:** Embedding and saving to ChromaDB in discrete chunks of 1,000.
* **Checkpointing:** Before embedding a batch, the pipeline queries ChromaDB to see which chunks already exist. If the process is interrupted, it safely resumes exactly where it left off, saving hours of redundant computation.
* **UUID Tagging:** Files often share similarities in naming conventions. To prevent ID collisions, every chunk is tagged with its source file, page/cell number, and a unique UUID suffix. This guarantees database integrity and ensures precise traceability when the LLM cites its sources.

## 📁 Project Structure

```text
madi-rag/
├── config/
│   └── settings.yaml          # Centralized configuration (chunk overlap, temp, etc.)
├── artifacts/                 # Ignored in git (Your private data stays here)
│   ├── index/                 # ChromaDB persistent SQLite database
│   ├── extracted/             # Raw text extractions per file
│   └── chunks/                # Processed jsonl chunks with metadata
├── scripts/                   # CLI Entry points
│   ├── scan.py                # Audits your data folder for supported files
│   ├── ingest.py              # Extractor pipeline
│   ├── build_index.py         # Resumable embedder and indexer
│   ├── query.py               # Interactive terminal UI for chatting
│   └── rebuild.py             # Wipes artifacts and restarts the pipeline
└── src/                       # Core Logic
    ├── loaders/               # Document type specific extractors
    ├── processing/            # Cleaners, RecursiveCharacterChunker, Metadata
    ├── retrieval/             # BGE-m3 Embedder + ChromaDB Wrapper
    ├── generation/            # Ollama Client + Prompt Builder
    ├── pipeline.py            # Main Orchestrator
    └── utils/                 # Hashing, Logging, and Path management
```

## 🚀 Getting Started

If you want to try this out on your own data, the setup is straightforward.

### Prerequisites
1. Python 3.11+
2. [Ollama](https://ollama.com/) installed and running (`ollama serve`).
3. Download the LLM to your machine: `ollama pull gemma3:4b`

### Installation
```bash
# 1. Clone the repository
git clone https://github.com/yourusername/madi-rag.git
cd madi-rag

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy settings template
cp .env.example .env
```

### Usage
1. Open `config/settings.yaml` and point `data_root` to the folder containing your documents.
2. **Build the Index.** (This might take a while on a CPU, but don't worry—it saves progress in batches, so feel free to stop and resume it):
  ```bash
  python scripts/build_index.py
  ```
3. **Query the System.** Once indexed, start chatting with your data:
  ```bash
  python scripts/query.py
  
  # Or adjust the creativity (0.0 for factual, 0.7 for creative)
  python scripts/query.py --temperature 0.4
  ```

## 🤝 Contributing
Feel free to open issues or submit pull requests. Whether it's adding a new loader type or optimizing the retrieval threshold, contributions are always welcome.

## 📜 License
This architecture is completely open-source. However, please note that no proprietary academic data from my Master's is included in this repository. Ensure you respect the copyright and confidentiality of the documents you choose to index!

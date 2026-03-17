"""
pipeline.py — Central orchestrator of the RAG pipeline.

This module coordinates ALL phases of the pipeline sequentially:

    INGESTION PHASE (prepare knowledge):
        1. Scan files in MADI/
        2. Load text with appropriate loaders
        3. Clean extracted text
        4. Split into chunks
        5. Enrich metadata
        6. Generate embeddings
        7. Store in ChromaDB

    QUERY PHASE (query knowledge):
        1. Receive user question
        2. Retrieve relevant chunks
        3. Build prompt with context
        4. Generate response with the LLM

Why an orchestrator?
    Individual scripts (ingest.py, build_index.py, query.py) are
    good for manual use. But sometimes you want to run everything at once,
    or you need a programmatic entry point. Pipeline does that.
"""

import json
from pathlib import Path
from typing import Any

from .loaders import get_loader, LoadedDocument
from .processing.cleaner import clean_text
from .processing.chunker import chunk_documents
from .processing.metadata import enrich_chunk_metadata
from .retrieval.embedder import Embedder
from .retrieval.vector_store import VectorStore
from .retrieval.retriever import Retriever, RetrievalResult
from .generation.llm_client import LLMClient
from .generation.prompt_builder import PromptBuilder
from .utils import get_logger, get_config, get_data_root
from .utils.paths import get_extracted_dir, get_chunks_dir
from .utils.hashing import (
    file_hash,
    load_hash_registry,
    save_hash_registry,
)

logger = get_logger(__name__)


class RAGPipeline:
    """
    Orchestrator for the complete RAG pipeline.

    Usage example:
        pipeline = RAGPipeline()

        # Ingest documents
        pipeline.ingest()

        # Build index
        pipeline.build_index()

        # Ask a question
        answer = pipeline.query("What is Random Forest?")
        print(answer)
    """

    def __init__(self):
        """Initializes the pipeline by loading the configuration."""
        self.config = get_config()
        self.data_root = get_data_root()

    def scan(self) -> dict[str, list[Path]]:
        """
        Scans the MADI/ folder and classifies found files.

        Returns:
            Dictionary with:
                - "supported": files that can be processed
                - "ignored": recognized but not supported files
                - "unknown": files with unrecognized extension
        """
        supported_ext = set(self.config.get("supported_extensions", []))
        ignored_ext = set(self.config.get("ignored_extensions", []))

        result: dict[str, list[Path]] = {
            "supported": [],
            "ignored": [],
            "unknown": [],
        }

        for file_path in self.data_root.rglob("*"):
            if file_path.is_dir():
                continue

            ext = file_path.suffix.lower()

            if ext in supported_ext:
                result["supported"].append(file_path)
            elif ext in ignored_ext:
                result["ignored"].append(file_path)
            else:
                result["unknown"].append(file_path)

        logger.info(
            "Scan completed: %d supported, %d ignored, %d unknown",
            len(result["supported"]),
            len(result["ignored"]),
            len(result["unknown"]),
        )

        return result

    def ingest(self, force: bool = False) -> list[LoadedDocument]:
        """
        Extracts text from all supported documents in MADI/.

        Only processes files that have changed since the last run
        (based on MD5 hash), unless force=True.

        Saves results in artifacts/extracted/ as JSON.

        Args:
            force: If True, reprocesses all files.

        Returns:
            List of all extracted LoadedDocument.
        """
        scan_result = self.scan()
        supported_files = scan_result["supported"]

        # Load hash registry for incremental detection
        hash_registry_path = get_extracted_dir().parent / "hash_registry.json"
        hash_registry = {} if force else load_hash_registry(hash_registry_path)

        all_documents: list[LoadedDocument] = []
        processed_count = 0
        skipped_count = 0

        for file_path in supported_files:
            # Check if file has changed
            current_hash = file_hash(file_path)
            file_key = str(file_path.relative_to(self.data_root))

            if not force and hash_registry.get(file_key) == current_hash:
                # Load documents from cache
                cached_docs = self._load_cached_extraction(file_path)
                if cached_docs:
                    all_documents.extend(cached_docs)
                    skipped_count += 1
                    continue

            # Get appropriate loader
            ext = file_path.suffix.lower()
            LoaderClass = get_loader(ext)

            if LoaderClass is None:
                logger.warning(
                    "No loader for extension '%s': %s", ext, file_path.name
                )
                continue

            # Extract text
            loader = LoaderClass()
            docs = loader.load(file_path, data_root=self.data_root)

            if docs:
                # Clean text
                for doc in docs:
                    doc.text = clean_text(doc.text)

                all_documents.extend(docs)
                processed_count += 1

                # Save extraction to cache
                self._save_extraction(file_path, docs)

                # Update hash registry
                hash_registry[file_key] = current_hash

        # Save updated hash registry
        save_hash_registry(hash_registry, hash_registry_path)

        logger.info(
            "Ingestion completed: %d processed, %d skipped, %d total documents",
            processed_count,
            skipped_count,
            len(all_documents),
        )

        return all_documents

    def build_index(
        self,
        documents: list[LoadedDocument] | None = None,
    ) -> None:
        """
        Builds the vector index from extracted documents.

        1. Chunks the documents
        2. Enriches metadata
        3. Generates embeddings
        4. Stores in ChromaDB

        Args:
            documents: List of documents to index. If None, loaded
                       from extraction cache.
    """
        # If no documents provided, run ingestion
        if documents is None:
            documents = self.ingest()

        if not documents:
            logger.warning("No documents to index")
            return

        # 1. Chunking
        logger.info("Phase 1/4: Chunking documents...")
        chunks = chunk_documents(documents)

        # 2. Enrich metadata
        logger.info("Phase 2/4: Enriching metadata...")
        chunks = enrich_chunk_metadata(chunks)

        # Save chunks to disk for inspection
        self._save_chunks(chunks)

        # 3 & 4. Generate embeddings and store in batches (prevents memory crash)
        logger.info("Phase 3/4 and 4/4: Generating embeddings and indexing in batches...")
        embedder = Embedder()
        vector_store = VectorStore()
        
        # Get already indexed IDs to resume if it failed halfway
        logger.info("Checking for existing chunks in ChromaDB to resume...")
        try:
            existing_data = vector_store._collection.get(include=[])
            existing_ids = set(existing_data["ids"])
            logger.info("Found %d already indexed chunks.", len(existing_ids))
        except Exception as e:
            logger.warning("Could not obtain existing IDs: %s. Assuming empty index.", e)
            existing_ids = set()

        batch_size = self.config.get("indexing_batch_size", 1000)
        total_chunks = len(chunks)
        
        for i in range(0, total_chunks, batch_size):
            batch_chunks = chunks[i : i + batch_size]
            current_batch = (i // batch_size) + 1
            total_batches = (total_chunks + batch_size - 1) // batch_size
            
            # Filter chunks that already exist in the index
            chunks_to_process = [
                c for c in batch_chunks 
                if c.metadata["chunk_id"] not in existing_ids
            ]
            
            if not chunks_to_process:
                logger.info(
                    "Batch %d/%d skipped (all %d chunks were already indexed).",
                    current_batch, total_batches, len(batch_chunks)
                )
                continue
                
            logger.info(
                "Processing batch %d/%d (%d new chunks, %d skipped)...",
                current_batch,
                total_batches,
                len(chunks_to_process),
                len(batch_chunks) - len(chunks_to_process)
            )
            
            batch_texts = [c.text for c in chunks_to_process]
            batch_embeddings = embedder.embed_texts(batch_texts)
            
            batch_ids = [c.metadata["chunk_id"] for c in chunks_to_process]
            batch_metadatas = [c.metadata for c in chunks_to_process]
            
            # Save current batch (natural checkpointing)
            vector_store.add_documents(
                ids=batch_ids,
                documents=batch_texts,
                embeddings=batch_embeddings,
                metadatas=batch_metadatas,
            )

        logger.info(
            "Index built/updated: %d total chunks in collection.", 
            vector_store.count()
        )

    def query(
        self,
        question: str,
        top_k: int | None = None,
        filter_subject: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """
        Answers a question using the full RAG pipeline.

        Args:
            question: Question in natural language.
            top_k: Number of chunks to retrieve.
            filter_subject: Filter by subject.
            temperature: Generation temperature (optional).

        Returns:
            Response generated by the LLM.
        """
        # 1. Retrieve relevant chunks
        retriever = Retriever()
        results = retriever.search(
            query=question,
            top_k=top_k,
            filter_subject=filter_subject,
        )

        # 2. Build prompt
        builder = PromptBuilder()
        prompt = builder.build(query=question, results=results)

        # 3. Generate response
        llm = LLMClient(temperature=temperature)
        answer = llm.generate(prompt)

        return answer

    # --- Cache auxiliary methods ---

    def _save_extraction(
        self, file_path: Path, docs: list[LoadedDocument]
    ) -> None:
        """Saves extraction from a file as JSON."""
        rel_path = file_path.relative_to(self.data_root)
        output_path = get_extracted_dir() / rel_path.with_suffix(".json")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = [
            {"text": doc.text, "metadata": doc.metadata}
            for doc in docs
        ]

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _load_cached_extraction(
        self, file_path: Path
    ) -> list[LoadedDocument] | None:
        """Loads a previously saved extraction."""
        rel_path = file_path.relative_to(self.data_root)
        cache_path = get_extracted_dir() / rel_path.with_suffix(".json")

        if not cache_path.exists():
            return None

        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            return [
                LoadedDocument(text=item["text"], metadata=item["metadata"])
                for item in data
            ]
        except Exception:
            return None

    def _save_chunks(self, chunks: list[LoadedDocument]) -> None:
        """Saves chunks grouped by source file (JSONL)."""
        from collections import defaultdict

        # Group by source file
        by_source: dict[str, list[dict]] = defaultdict(list)

        for chunk in chunks:
            source = chunk.metadata.get("source", "unknown")
            by_source[source].append({
                "chunk_id": chunk.metadata.get("chunk_id", ""),
                "text": chunk.text,
                "metadata": chunk.metadata,
            })

        # Save each group as JSONL
        chunks_dir = get_chunks_dir()
        for source, chunk_list in by_source.items():
            output_path = chunks_dir / Path(source).with_suffix(".jsonl")
            output_path.parent.mkdir(parents=True, exist_ok=True)

            with open(output_path, "w", encoding="utf-8") as f:
                for chunk_data in chunk_list:
                    f.write(json.dumps(chunk_data, ensure_ascii=False) + "\n")

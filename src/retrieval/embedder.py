"""
embedder.py — Generation of vector embeddings.

Uses sentence-transformers to convert text into high-dimensional
numerical vectors that capture semantic meaning.

What is an embedding?
    An embedding is a vector (list of numbers) that represents the
    "meaning" of a text. Texts with similar meaning have
    close vectors in the vector space. This allows searching for
    relevant documents by semantic similarity, not just by exact
    words.

Example:
    "Random Forest" → [0.12, -0.45, 0.78, ...]  (1024 dimensions)
    "Bosque Aleatorio" → [0.11, -0.44, 0.79, ...] (close vectors!)
    "Deep Learning" → [0.85, 0.22, -0.33, ...]  (different vector)

Selected model: BGE-M3 (BAAI/bge-m3)
    - 1024 dimensions
    - Multilingual (Spanish + English)
    - State of the art in retrieval
    - ~2.2 GB on disk
    - Downloaded automatically the first time

The first execution will take several minutes to download the model.
Subsequent executions will use the HuggingFace cache.
"""

from pathlib import Path
from typing import Any

from ..utils import get_logger, get_config

logger = get_logger(__name__)


class Embedder:
    """
    Generates vector embeddings from text.

    Wraps sentence-transformers to simplify its use in the pipeline.
    The model is lazy-loaded the first time an embedding is generated,
    not when instantiating the class.

    Attributes:
        model_name (str): Model name in HuggingFace.
        device (str): Compute device ("cpu" or "cuda").
        batch_size (int): Batch size for encoding in batches.
        _model: Reference to the loaded model (None until first use).

    Example:
        embedder = Embedder()
        vector = embedder.embed_text("What is Random Forest?")
        vectors = embedder.embed_texts(["text 1", "text 2", "text 3"])
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int | None = None,
    ):
        """
        Initializes the Embedder.

        Parameters can be passed explicitly or read from
        config/settings.yaml.

        Args:
            model_name: Embedding model name (e.g. "BAAI/bge-m3").
            device: Device ("cpu" or "cuda").
            batch_size: Batch size for batch encoding.
        """
        try:
            config = get_config()
        except FileNotFoundError:
            config = {}

        self.model_name = model_name or config.get("embedding_model", "BAAI/bge-m3")
        self.device = device or config.get("embedding_device", "cpu")
        self.batch_size = batch_size or config.get("embedding_batch_size", 32)
        self._model = None  # Lazy loading

    def _load_model(self) -> None:
        """
        Loads the embeddings model into memory.

        Executed automatically the first time an embedding is generated.
        The first execution will download the model if it's not cached.
        """
        if self._model is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Run: pip install sentence-transformers"
            )

        logger.info(
            "Loading embeddings model: %s (device: %s)",
            self.model_name,
            self.device,
        )
        logger.info(
            "First time may take several minutes (downloading ~2 GB)..."
        )

        self._model = SentenceTransformer(
            self.model_name,
            device=self.device,
        )

        logger.info("Embeddings model loaded successfully")

    def embed_text(self, text: str) -> list[float]:
        """
        Generates the embedding for a single text.

        Args:
            text: Text to convert to a vector.

        Returns:
            List of floats representing the embedding vector.
        """
        self._load_model()
        embedding = self._model.encode(
            text,
            normalize_embeddings=True,  # L2 normalize for cosine similarity
            show_progress_bar=False,
        )
        return embedding.tolist()

    def embed_texts(
        self,
        texts: list[str],
        show_progress: bool = True,
    ) -> list[list[float]]:
        """
        Generates embeddings for multiple texts in a batch.

        Processing in batches is much more efficient than one by one because
        the model can parallelize internally.

        Args:
            texts: List of texts to convert.
            show_progress: Show progress bar.

        Returns:
            List of embedding vectors (same order as texts).
        """
        if not texts:
            return []

        self._load_model()

        logger.info(
            "Generating embeddings for %d texts (batch_size=%d)...",
            len(texts),
            self.batch_size,
        )

        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
        )

        logger.info("Generated embeddings: %d vectors", len(embeddings))

        return embeddings.tolist()

    @property
    def dimension(self) -> int:
        """
        Returns the dimension of the embeddings model.
        Loads the model if necessary.
        """
        self._load_model()
        return self._model.get_sentence_embedding_dimension()

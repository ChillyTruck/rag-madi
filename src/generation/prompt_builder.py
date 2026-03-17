"""
prompt_builder.py — Building prompts for the LLM with RAG context.

This module assembles the final prompt that is sent to the LLM, combining:
    1. System instructions (how it should respond)
    2. Retrieved context (relevant chunks)
    3. User question

Why a separate module for this?
    The prompt is the most critical part of a RAG. A good prompt:
    - Tells the LLM to use ONLY the provided information
    - Asks it to cite sources
    - Instructs it to say "I don't know" if the info is not in the context
    - Structures the context clearly for the model

    Separating it allows iterating on the prompt without touching other
    parts of the system (retrieval, embeddings, etc.).
"""

from ..retrieval.retriever import RetrievalResult
from ..utils import get_logger

logger = get_logger(__name__)

# System prompt defining the LLM behavior
SYSTEM_PROMPT = """You are an expert academic assistant who answers questions based EXCLUSIVELY on the material from the Master's in Data Analysis and Artificial Intelligence (MADI).

STRICT RULES:
1. Answer ONLY with information present in the provided context.
2. If the context does not contain enough information to answer, say exactly: "I did not find enough information in the master's material to answer this question."
3. ALWAYS cite sources at the end of your response, indicating the subject and file where the information comes from.
4. Answer in the same language as the question.
5. If the context contains code, you can include it in your response properly formatted.
6. Be precise and concise. Do not invent information that is not in the context.

CITATION FORMAT:
At the end of your response, include a "📚 Sources:" section with the used references.
"""


class PromptBuilder:
    """
    Builds the final prompt by assembling instructions, context, and question.

    The resulting prompt has this structure:
        ┌─────────────────────────────────────┐
        │  System instructions                │
        ├─────────────────────────────────────┤
        │  Retrieved context (chunks)         │
        │  [Chunk 1] Source: ML/topic1.pdf p12|
        │  [Chunk 2] Source: DL/cnn.pptx s5   │
        │  ...                                │
        ├─────────────────────────────────────┤
        │  User question                      │
        └─────────────────────────────────────┘

    Example:
        builder = PromptBuilder()
        prompt = builder.build(
            query="What is Random Forest?",
            results=[RetrievalResult(...), ...]
        )
    """

    def __init__(self, system_prompt: str | None = None):
        """
        Args:
            system_prompt: Custom system prompt.
                           If None, uses default prompt.
        """
        self.system_prompt = system_prompt or SYSTEM_PROMPT

    def build(
        self,
        query: str,
        results: list[RetrievalResult],
    ) -> str:
        """
        Builds the complete prompt for the LLM.

        Args:
            query: User's question.
            results: Chunks retrieved from the vector store.

        Returns:
            Complete prompt ready to send to the LLM.
        """
        # Format the context with the retrieved chunks
        context = self._format_context(results)

        # Assemble the final prompt
        prompt = f"""{self.system_prompt}

---

ACADEMIC MATERIAL CONTEXT:

{context}

---

USER QUESTION: {query}

ANSWER:"""

        logger.debug(
            "Built prompt: %d characters, %d context chunks",
            len(prompt),
            len(results),
        )

        return prompt

    def _format_context(self, results: list[RetrievalResult]) -> str:
        """
        Formats retrieved chunks as structured context.

        Each chunk is presented with its source so the LLM can cite it.

        Output example:
            [Fragment 1] (Source: MachineLearning/topic1.pdf, page 12)
            The Random Forest algorithm combines multiple trees...

            [Fragment 2] (Source: MachineLearning/practice_rf.ipynb, cell 5)
            ```python
            rf = RandomForestClassifier(n_estimators=100)
            ```
        """
        if not results:
            return "(No relevant fragments found in the master's material)"

        context_parts: list[str] = []

        for i, result in enumerate(results, 1):
            # Build the source label
            source = result.metadata.get("source", "unknown")
            subject = result.metadata.get("subject", "")
            location = self._format_location(result.metadata)

            source_label = f"{subject}/{source}" if subject else source
            if location:
                source_label += f", {location}"

            # Format the chunk
            chunk_text = (
                f"[Fragment {i}] (Source: {source_label} | "
                f"Relevance: {result.score:.0%})\n"
                f"{result.text}"
            )
            context_parts.append(chunk_text)

        return "\n\n".join(context_parts)

    @staticmethod
    def _format_location(metadata: dict) -> str:
        """
        Formats chunk location within the document.

        Returns:
            String like "page 12", "slide 5", "cell 8", etc.
        """
        if "page" in metadata:
            return f"page {metadata['page']}"
        elif "slide" in metadata:
            return f"slide {metadata['slide']}"
        elif "cell_index" in metadata:
            cell_type = metadata.get("cell_type", "")
            return f"cell {metadata['cell_index']} ({cell_type})"
        elif "section" in metadata:
            return f"section: {metadata['section']}"
        return ""

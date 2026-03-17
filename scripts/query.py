"""
query.py — Terminal query interface.

Allows asking natural language questions about the master's material.
Uses the vector index to retrieve relevant chunks and Gemma 3 4B
(via Ollama) to generate the response.

Requires:
    - Having run scripts/build_index.py previously
    - Having Ollama running with Gemma 3 4B:
        ollama serve
        ollama pull gemma3:4b

Usage:
    # Interactive mode (question loop)
    python scripts/query.py

    # Single question
    python scripts/query.py --question "What is Random Forest?"

    # Filter by subject
    python scripts/query.py --subject "MachineLearning"

Special commands in interactive mode:
    exit / quit   → Terminate
    /subjects     → List available subjects
    /stats        → Show index statistics
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import RAGPipeline
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore
from src.utils import get_logger

logger = get_logger(__name__)


def print_header():
    """Displays interactive mode header."""
    try:
        from rich.console import Console
        from rich.panel import Panel

        console = Console()
        console.print()
        console.print(
            Panel.fit(
                "[bold]MADI-RAG Query System[/bold]\n"
                "[dim]Ask questions about your master's material[/dim]\n\n"
                "Commands: [cyan]exit[/cyan] | [cyan]/subjects[/cyan] | [cyan]/stats[/cyan]",
                border_style="cyan",
            )
        )
    except ImportError:
        print("\n" + "=" * 50)
        print("  MADI-RAG Query System")
        print("  Ask questions about your master's material")
        print("  Commands: exit | /subjects | /stats")
        print("=" * 50)


def print_answer(answer: str):
    """Displays formatted response."""
    try:
        from rich.console import Console
        from rich.markdown import Markdown
        from rich.panel import Panel

        console = Console()
        console.print()
        console.print(Panel(Markdown(answer), title="Answer", border_style="green"))
        console.print()
    except ImportError:
        print(f"\n{'─'*50}")
        print(answer)
        print(f"{'─'*50}\n")


def handle_command(command: str, pipeline: RAGPipeline):
    """Handles special commands."""
    if command == "/subjects":
        print("\n📚 Subjects found in MADI:")
        scan = pipeline.scan()
        subjects = set()
        data_root = pipeline.data_root
        for f in scan["supported"]:
            try:
                rel = f.relative_to(data_root)
                if len(rel.parts) > 1:
                    subjects.add(rel.parts[0])
            except ValueError:
                pass
        for subject in sorted(subjects):
            print(f"   - {subject}")
        print()

    elif command == "/stats":
        try:
            store = VectorStore()
            stats = store.get_stats()
            print(f"\n📊 Index statistics:")
            print(f"   Collection: {stats['collection_name']}")
            print(f"   Indexed chunks: {stats['total_documents']}")
            print()
        except Exception as e:
            print(f"\n⚠️  Could not obtain statistics: {e}\n")


def main():
    """Entry point for the query system."""
    parser = argparse.ArgumentParser(
        description="Query MADI material in natural language"
    )
    parser.add_argument(
        "--question", "-q",
        type=str,
        help="Direct question (without entering interactive mode)",
    )
    parser.add_argument(
        "--subject", "-s",
        type=str,
        help="Filter by subject (e.g. MachineLearning)",
    )
    parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=None,
        help="Generation temperature (default: 0.1 or defined in config)",
    )
    args = parser.parse_args()

    pipeline = RAGPipeline()

    # Single question mode
    if args.question:
        print(f"\n🔍 Question: {args.question}")
        if args.subject:
            print(f"📚 Filter: {args.subject}")
        answer = pipeline.query(
            question=args.question,
            top_k=args.top_k,
            filter_subject=args.subject,
            temperature=args.temperature,
        )
        print_answer(answer)
        return

    # Interactive mode
    print_header()

    while True:
        try:
            question = input("\n🎓 Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Goodbye!\n")
            break

        if not question:
            continue

        if question.lower() in ("exit", "quit"):
            print("\n👋 Goodbye!\n")
            break

        if question.startswith("/"):
            handle_command(question.lower(), pipeline)
            continue

        # Process question
        try:
            answer = pipeline.query(
                question=question,
                top_k=args.top_k,
                filter_subject=args.subject,
                temperature=args.temperature,
            )
            print_answer(answer)
        except ConnectionError:
            print("\n⚠️  Ollama is not running. Run: ollama serve\n")
        except ValueError as e:
            print(f"\n⚠️  {e}\n")
        except Exception as e:
            logger.error("Error processing question: %s", e)
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()

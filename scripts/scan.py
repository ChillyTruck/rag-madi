"""
scan.py — Scans the MADI folder and displays a file report.

This is the FIRST script you should run. It doesn't modify anything,
only analyzes what files you have and which ones the system can process.

Usage:
    python scripts/scan.py

Expected output:
    ┌──────────────────────────────────────────────┐
    │  MADI-RAG Scanner                            │
    ├──────────────────────────────────────────────┤
    │  📁 MADI Folder: C:/.../MADI                 │
    │                                              │
    │  ✅ Supported files: 85                      │
    │     .pdf: 40  .ipynb: 35  .pptx: 15  ...    │
    │                                              │
    │  ⚠️  Ignored files: 30                        │
    │     .zip: 10  .h5: 5  .pkl: 8  ...           │
    │                                              │
    │  ❓ Unknown files: 5                          │
    │     .dbc: 3  .odp: 2                         │
    └──────────────────────────────────────────────┘
"""

import sys
from collections import Counter
from pathlib import Path

# Add the project root directory to the path
# to be able to import src/ from scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import RAGPipeline
from src.utils import get_data_root


def main():
    """Executes the scan of the MADI folder."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel

        console = Console()
        use_rich = True
    except ImportError:
        use_rich = False

    # Scan
    pipeline = RAGPipeline()
    data_root = get_data_root()
    results = pipeline.scan()

    # Count extensions
    supported_ext = Counter(f.suffix.lower() for f in results["supported"])
    ignored_ext = Counter(f.suffix.lower() for f in results["ignored"])
    unknown_ext = Counter(f.suffix.lower() for f in results["unknown"])

    # Count by subject
    subjects = Counter()
    for f in results["supported"]:
        try:
            rel = f.relative_to(data_root)
            subject = rel.parts[0] if len(rel.parts) > 1 else "Root"
            subjects[subject] += 1
        except ValueError:
            subjects["Unknown"] += 1

    if use_rich:
        # --- Output with Rich (formatted) ---
        console.print()
        console.print(
            Panel.fit(
                f"[bold]📁 MADI Folder:[/bold] {data_root}",
                title="MADI-RAG Scanner",
                border_style="cyan",
            )
        )

        # Supported files table
        if results["supported"]:
            table = Table(title="✅ Supported Files", show_lines=True)
            table.add_column("Extension", style="green", justify="center")
            table.add_column("Count", justify="center")

            for ext, count in supported_ext.most_common():
                table.add_row(ext, str(count))

            table.add_row("[bold]TOTAL[/bold]", f"[bold]{len(results['supported'])}[/bold]")
            console.print(table)

        # Table by subject
        if subjects:
            table = Table(title="📚 Files by Subject", show_lines=True)
            table.add_column("Subject", style="blue")
            table.add_column("Files", justify="center")

            for subject, count in subjects.most_common():
                table.add_row(subject, str(count))

            console.print(table)

        # Ignored files
        if results["ignored"]:
            table = Table(title="⚠️  Ignored Files", show_lines=True)
            table.add_column("Extension", style="yellow", justify="center")
            table.add_column("Count", justify="center")

            for ext, count in ignored_ext.most_common():
                table.add_row(ext, str(count))

            console.print(table)

        # Unknown files
        if results["unknown"]:
            table = Table(title="❓ Unknown Extensions", show_lines=True)
            table.add_column("Extension", style="red", justify="center")
            table.add_column("Count", justify="center")

            for ext, count in unknown_ext.most_common():
                table.add_row(ext, str(count))

            console.print(table)

        console.print()

    else:
        # --- Plain text output (no Rich) ---
        print(f"\n📁 MADI Folder: {data_root}")
        print(f"\n✅ Supported files: {len(results['supported'])}")
        for ext, count in supported_ext.most_common():
            print(f"   {ext}: {count}")

        print(f"\n📚 By subject:")
        for subject, count in subjects.most_common():
            print(f"   {subject}: {count}")

        if results["ignored"]:
            print(f"\n⚠️  Ignored files: {len(results['ignored'])}")
            for ext, count in ignored_ext.most_common():
                print(f"   {ext}: {count}")

        if results["unknown"]:
            print(f"\n❓ Unknown extensions: {len(results['unknown'])}")
            for ext, count in unknown_ext.most_common():
                print(f"   {ext}: {count}")

        print()


if __name__ == "__main__":
    main()

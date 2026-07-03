"""
Main entry point for the IBM Granite Shopping Agent.

Provides:
  - CLI query mode
  - FastAPI server mode
  - Streamlit dashboard mode

Run from the project root:
  python shopping_agent/main.py query --query "headphones under $300"
  python shopping_agent/main.py api
  python shopping_agent/main.py dashboard

Or via the top-level convenience wrapper:
  python main.py query --query "..."
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# ── Ensure project root is on sys.path regardless of how this file is invoked
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# ── Optional rich formatting (plain fallback if not installed) ─────────────
try:
    from rich.console import Console
    from rich.logging import RichHandler
    _RICH = True
    _console = Console()
except ImportError:
    _RICH = False
    _console = None  # type: ignore


def _print(msg: str) -> None:
    """Print using rich console when available, plain print otherwise."""
    import re
    # Normalise non-standard whitespace characters that confuse Windows cp1252
    msg = msg.replace("\u202f", " ").replace("\u00a0", " ")
    if _RICH and _console is not None:
        try:
            _console.print(msg)
            return
        except (UnicodeEncodeError, Exception):
            pass
    # Plain fallback: strip rich markup tags
    plain = re.sub(r"\[/?[^\]]+\]", "", msg)
    try:
        print(plain)
    except UnicodeEncodeError:
        print(plain.encode("ascii", errors="replace").decode("ascii"))


# ── Logging setup ──────────────────────────────────────────────────────────

from shopping_agent.config import settings  # noqa: E402 (after sys.path fix)

if _RICH and _console is not None:
    logging.basicConfig(
        level=settings.log_level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, console=_console)],
    )
else:
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(message)s",
    )

logger = logging.getLogger(__name__)


# ── CLI mode ───────────────────────────────────────────────────────────────

async def cli_query(query: str, user_id: str = "cli_user") -> None:
    """Run a single shopping query in CLI mode and print results."""
    from shopping_agent.agent.shopping_agent import ShoppingAgent
    from shopping_agent.models import AgentInput, InputModality, UserPreferences

    _print(f"\n[bold cyan]Query:[/bold cyan] {query}\n")

    agent = ShoppingAgent()
    prefs = UserPreferences(user_id=user_id)
    agent_input = AgentInput(
        user_id=user_id,
        query=query,
        modality=InputModality.TEXT,
        preferences=prefs,
    )

    output = await agent.run(agent_input)

    _print(f"\n[bold green]Answer:[/bold green]\n{output.answer}\n")

    if output.recommendations and output.recommendations.products:
        _print("[bold yellow]Recommendations:[/bold yellow]")
        for i, product in enumerate(output.recommendations.products):
            reasoning = (
                output.recommendations.reasoning[i]
                if i < len(output.recommendations.reasoning)
                else ""
            )
            confidence = (
                output.recommendations.confidence_scores[i]
                if i < len(output.recommendations.confidence_scores)
                else 0.0
            )
            _print(f"  {i + 1}. {product.title} (${product.price}) — {product.source}")
            _print(f"     [dim]{reasoning}[/dim]")
            _print(f"     [bold]Confidence:[/bold] {confidence * 100:.0f}%\n")

    _print(f"[dim]Processing time: {output.processing_time_ms} ms[/dim]")


# ── API server mode ────────────────────────────────────────────────────────

def run_api_server() -> None:
    """Launch the FastAPI REST server."""
    import uvicorn
    from shopping_agent.api import app  # noqa: F401

    display_host = "localhost" if settings.app_host in ("0.0.0.0", "127.0.0.1") else settings.app_host
    _print(f"[bold green]Starting Shopping Agent API server...[/bold green]")
    _print(f"  Listening : {settings.app_host}:{settings.app_port}")
    _print(f"  Open in browser -> http://{display_host}:{settings.app_port}/docs\n")

    uvicorn.run(
        "shopping_agent.api:app",
        host=settings.app_host,
        port=settings.app_port,
        log_level=settings.log_level.lower(),
    )


# ── Dashboard mode ─────────────────────────────────────────────────────────

def run_dashboard() -> None:
    """Launch the Streamlit personalised dashboard."""
    import subprocess

    dashboard_py = str(Path(__file__).parent / "dashboard.py")
    _print("[bold green]Launching Streamlit Dashboard...[/bold green]\n")
    subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run",
            dashboard_py,
            "--server.port", "8501",
            "--server.headless", "true",
        ],
        check=False,
    )


# ── Argument parser ────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="IBM Granite Shopping Agent — AI-powered shopping assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python shopping_agent/main.py query --query 'noise-cancelling headphones'\n"
            "  python shopping_agent/main.py api\n"
            "  python shopping_agent/main.py dashboard\n"
        ),
    )
    parser.add_argument(
        "mode",
        choices=["query", "api", "dashboard"],
        help="query = single CLI query | api = REST server | dashboard = Streamlit UI",
    )
    parser.add_argument("--query", type=str, help="Query string (required for 'query' mode)")
    parser.add_argument("--user-id", type=str, default="cli_user", help="User ID (default: cli_user)")

    args = parser.parse_args()

    if args.mode == "query":
        if not args.query:
            _print("[red]Error:[/red] --query is required in query mode")
            sys.exit(1)
        asyncio.run(cli_query(args.query, args.user_id))

    elif args.mode == "api":
        run_api_server()

    elif args.mode == "dashboard":
        run_dashboard()


if __name__ == "__main__":
    main()

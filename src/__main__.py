"""Entry point for the RAG command-line interface."""

import fire

from src.cli.commands import Commands
from src.errors.application_errors import ApplicationError


def main() -> None:
    """Expose the RAG commands through Python Fire."""

    # Let Fire translate terminal arguments into calls to Commands.
    try:
        fire.Fire(Commands)

    # Handle known application errors in one place instead of
    # displaying unnecessary tracebacks to the user.
    except ApplicationError as error:
        print(f"Error: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Find and load eligible source files from a corpus."""

from pathlib import Path

from src.indexing.index_models import LoadedSourceFile
from src.errors.application_errors import (
    InvalidCorpusRootError,
    SourceFileReadError
)


class CorpusLoader:
    """Load eligible files into LoadedSourceFile objects."""

    def __init__(self, allowed_extensions: list[str]) -> None:
        """Store the file extensions supported by the application."""
        self.allowed_extensions = allowed_extensions

    def load(self, corpus_root: Path) -> list[LoadedSourceFile]:
        """Load eligible source files from the corpus."""

        # Make sure the corpus exists and points to a directory.
        if not corpus_root.exists() or not corpus_root.is_dir():
            raise InvalidCorpusRootError(corpus_root)

        loaded_files = []

        # Search recursively through the corpus and its subdirectories.
        for path in corpus_root.rglob("*"):
            if not path.is_file():
                continue

            # Ignore file formats that our chunkers do not support.
            if path.suffix not in self.allowed_extensions:
                continue

            # Report unreadable files rather than silently losing
            # potentially useful source material.
            try:
                file_text = path.read_text(encoding="utf-8")

            except (OSError, UnicodeDecodeError):
                raise SourceFileReadError(path)

            # Keep the original text, path and file type together
            # so the indexer can select the appropriate chunker.
            source = LoadedSourceFile(
                path=path,
                text=file_text,
                file_type=path.suffix,
            )
            loaded_files.append(source)

        return loaded_files

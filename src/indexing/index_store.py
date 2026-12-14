"""Persist and load finalized chunks for retrieval."""

import json
from pathlib import Path

from src.models.chunk import Chunk


class IndexStore:
    """Persist finalized chunks, and load them again later."""

    def save(self, chunks: list[Chunk], path: Path) -> None:
        """Save finalized chunks as JSON at the provided path."""

        # Create the output directory if it does not already exist.
        path.parent.mkdir(parents=True, exist_ok=True)

        # Convert the Pydantic objects into dictionaries that can
        # be written to a JSON file.
        serialized_chunks = [
            chunk.model_dump()
            for chunk in chunks
        ]

        # Use a context manager to close the file automatically.
        # Preserve non-ASCII characters in their original form.
        with path.open("w", encoding="utf-8") as file:
            json.dump(
                serialized_chunks,
                file,
                indent=2,
                ensure_ascii=False,
            )

    def load(self, path: Path) -> list[Chunk]:
        """Load finalized JSON chunks and return validated Chunk objects."""

        with path.open("r", encoding="utf-8") as file:
            loaded_data = json.load(file)

        chunks: list[Chunk] = []

        # Reconstruct and validate each Chunk from the saved data
        # so retrieval receives the same structure as indexing.
        for chunk_data in loaded_data:
            chunk = Chunk.model_validate(chunk_data)
            chunks.append(chunk)

        return chunks

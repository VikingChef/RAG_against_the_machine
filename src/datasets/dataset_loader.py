"""Load and validate RAG dataset files."""

import json
from pathlib import Path

from pydantic import ValidationError

from src.errors.application_errors import (
    FileMissingError,
    InvalidDatasetError,
    InvalidJsonError,
)
from src.models.evaluation_models import (
    RagDataset,
    StudentSearchResults,
)


class DatasetLoader:
    """Load dataset files into validated application models."""

    def load(self, path: Path) -> RagDataset:
        """Load a question dataset and return a validated RagDataset."""

        parsed_data = self._read_json(path)

        # Check that the loaded data follows the expected question
        # dataset structure before passing it to the application.
        try:
            validated_dataset = RagDataset.model_validate(parsed_data)
        except ValidationError:
            raise InvalidDatasetError(path)

        return validated_dataset

    def load_search_results(
        self,
        path: Path,
    ) -> StudentSearchResults:
        """Load and validate previously generated student search results."""

        parsed_data = self._read_json(path)

        # Recover previous retrieval results so answers can be
        # generated without repeating the search process.
        try:
            search_results = StudentSearchResults.model_validate(
                parsed_data
            )
        except ValidationError:
            raise InvalidDatasetError(path)

        return search_results

    def _read_json(self, path: Path) -> object:
        """Read and parse JSON data from a file."""

        # Share the file-reading logic between both loading methods.
        # The context manager closes the file automatically.
        try:
            with path.open("r", encoding="utf-8") as file:
                parsed_data: object = json.load(file)

        # Translate file and JSON errors into application-specific
        # exceptions that can be handled by the calling code.
        except FileNotFoundError:
            raise FileMissingError(path)

        except json.JSONDecodeError:
            raise InvalidJsonError(path)

        return parsed_data

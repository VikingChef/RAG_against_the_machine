"""Write validated dataset results to JSON files."""

import json
from pathlib import Path

from src.models.evaluation_models import (
    StudentSearchResults,
    StudentSearchResultsAndAnswer
)
from src.errors.application_errors import DatasetWriteError


class DataSetWriter:
    """Write validated dataset results to JSON files."""

    def write(
        self,
        data: StudentSearchResults | StudentSearchResultsAndAnswer,
        path: Path,
    ) -> None:
        """Save search or answer results to the specified file."""

        # Convert the Pydantic model into a JSON-compatible dictionary.
        output_data = data.model_dump()

        # Use a context manager to ensure the file is closed
        # even if an error occurs while writing.
        try:
            with open(path, "w", encoding="utf-8") as file:
                json.dump(output_data, file, indent=4)

        # Report writing failures through our own exception system.
        except OSError:
            raise DatasetWriteError(path)

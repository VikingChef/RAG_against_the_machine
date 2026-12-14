"""Define application-specific exceptions for the RAG system."""

from pathlib import Path


# Give all custom exceptions a common parent so they can be
# handled centrally without catching unrelated Python errors.
class ApplicationError(Exception):
    """Base exception for application-specific errors."""


class FileMissingError(ApplicationError):
    """Raised when a required file is missing."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"No file present at {path}")


class InvalidJsonError(ApplicationError):
    """Raised when a file contains invalid JSON syntax."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"Invalid JSON syntax in {path}")


class InvalidDatasetError(ApplicationError):
    """Raised when a dataset does not match the expected structure."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"Invalid RAG dataset structure in {path}")


class DatasetWriteError(ApplicationError):
    """Raised when dataset output cannot be written."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"Could not write the dataset output to {path}")


class InvalidCorpusRootError(ApplicationError):
    """Raised when the corpus directory is invalid."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"Invalid corpus root: {path}")


class SourceFileReadError(ApplicationError):
    """Raised when an eligible source file cannot be read."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(f"Could not read source file: {path}")


class MissingAstPositionError(ApplicationError):
    """Raised when an AST node lacks end_lineno or end_col_offset."""

    def __init__(self, node_type: str) -> None:
        self.node_type = node_type
        super().__init__(f"Missing AST position for node type: {node_type}")


class SourceChunkNotFoundError(ApplicationError):
    """Raised when a saved source cannot be matched to an indexed chunk."""

    def __init__(
        self,
        file_path: str,
        first_character_index: int,
        last_character_index: int,
    ) -> None:
        self.file_path = file_path
        self.first_character_index = first_character_index
        self.last_character_index = last_character_index

        # Include the exact source location to help identify
        # which saved reference could not be resolved.
        super().__init__(
            "Could not resolve indexed source chunk: "
            f"{file_path} "
            f"[{first_character_index}:{last_character_index}]"
        )

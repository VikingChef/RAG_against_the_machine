"""Define the models used internally by the indexing subsystem."""

from pathlib import Path
from pydantic import BaseModel


class LoadedSourceFile(BaseModel):
    """Represent a source file loaded from the corpus before chunking."""

    # Keep the original file information together so the indexer
    # can select the appropriate chunker and preserve the source.
    path: Path
    text: str
    file_type: str

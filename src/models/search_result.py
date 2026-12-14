"""Define the model for an individual retrieval result."""

from pydantic import BaseModel, Field

from src.models.chunk import Chunk


class SearchResult(BaseModel):
    """Represent one retrieved chunk, its match score, and its rank."""

    chunk: Chunk

    # Keep the relevance score separate from the original chunk,
    # as the score depends on the question being asked.
    score: float

    # Ranking starts at 1, with the most relevant result first.
    rank: int = Field(ge=1)

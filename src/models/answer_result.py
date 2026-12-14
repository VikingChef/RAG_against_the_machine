"""Define the result of a single answer-generation request."""

from pydantic import BaseModel

from src.models.search_result import SearchResult


class AnswerResult(BaseModel):
    """Represent a generated answer and its supporting search results."""

    answer: str

    # Retain the supporting sources alongside the answer so the
    # original information can be identified and inspected.
    search_results: list[SearchResult]

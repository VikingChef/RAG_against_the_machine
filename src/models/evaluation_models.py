"""Define the evaluator-facing input and output models."""

import uuid

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """Describe where one retrieved source comes from."""

    # Store the exact location of the text in the original file
    # so we can identify and locate the source again.
    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Represent one question before an answer has been generated."""

    # Generate a unique ID if the dataset does not provide one.
    question_id: str = Field(
        default_factory=lambda: str(uuid.uuid4())
    )
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Represent an answered question with its sources and answer."""

    # Inherit the question and ID instead of defining them again.
    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Represent a collection of answered and unanswered questions."""

    # Both dataset types can be loaded using the same model.
    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Represent the retrieval result for one question."""

    # Keep the original question ID so results can be matched
    # against the reference dataset during evaluation.
    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Represent a search result with its generated answer."""

    # Extend the existing search result rather than duplicating it.
    answer: str


class StudentSearchResults(BaseModel):
    """Represent the results of a complete search run."""

    # Collect the individual results and record the requested k.
    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Represent the results of a complete answer run."""

    # Same overall structure, but with answers included.
    search_results: list[MinimalAnswer]
    k: int

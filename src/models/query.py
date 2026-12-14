"""Define and validate a query for a single search or answer request."""

from pydantic import BaseModel, Field, field_validator


class Query(BaseModel):
    """Represent a single search or answer request."""

    text: str

    # We need at least one source for a meaningful retrieval request.
    k: int = Field(gt=0)

    @field_validator("text")
    @classmethod
    def validate_text(
        cls: type["Query"],
        value: str,
    ) -> str:
        """Validate that the query is not empty or whitespace-only."""

        # Check for empty input without modifying the original query.
        if value.strip() == "":
            raise ValueError(
                "Query must not be empty"
            )
        return value

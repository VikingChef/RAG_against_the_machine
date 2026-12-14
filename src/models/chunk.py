"""Define and validate the core Chunk model."""

from pydantic import BaseModel, Field, model_validator


class Chunk(BaseModel):
    """Represent a piece of indexed source material."""

    file_path: str
    text: str

    # Preserve the location of the chunk within the original file.
    first_character_index: int = Field(ge=0)
    last_character_index: int = Field(ge=0)

    file_type: str
    chunk_type: str

    # Keep the heading separately to provide additional context
    # during retrieval without altering the original source text.
    # Not every chunk belongs to a named section.
    section_heading: str | None = None

    @model_validator(mode="after")
    def validate_indexes(self) -> "Chunk":
        """Ensure the source positions form a valid range."""

        # Both indexes must be non-negative, but we also need
        # to ensure that the end does not precede the beginning.
        if self.last_character_index < self.first_character_index:
            raise ValueError(
                "last_character_index must be >= first_character_index"
            )
        return self

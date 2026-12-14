"""Build the semantic prompt from a Query and a ContextResult."""

from src.models.query import Query
from src.models.context_result import ContextResult


class PromptBuilder:
    """Build the model-facing prompt from a query and formatted context."""

    def build(
        self,
        query: Query,
        context: ContextResult,
    ) -> str:
        """Combine the question, context and instructions into a prompt."""

        # Instruct the model to rely on retrieved information rather
        # than inventing an answer when information is missing.
        # Clearly separate the question from its supporting material.
        prompt = (
            "Answer the question using only the provided context.\n"
            "If the context does not contain enough information, say so.\n\n"
            f"Question:\n{query.text}\n\n"
            f"Context:\n{context.context_text}\n\n"
            "Answer:"
        )

        return prompt

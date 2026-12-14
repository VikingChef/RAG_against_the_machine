"""Coordinate retrieval, context building, prompting, and answer generation."""

from tqdm import tqdm

from src.context.context_builder import ContextBuilder
from src.context.token_budget import TokenBudget
from src.generation.generator import Generator
from src.generation.model_manager import ModelManager
from src.models.answer_result import AnswerResult
from src.models.chunk import Chunk
from src.models.context_result import ContextResult
from src.models.query import Query
from src.models.search_result import SearchResult
from src.prompting.prompt_builder import PromptBuilder
from src.retrieval.retriever import Retriever
from src.context.context_utils import resolve_sources
from src.output.output_builder import OutputBuilder
from src.models.evaluation_models import MinimalAnswer
from src.models.evaluation_models import StudentSearchResults
from src.models.evaluation_models import StudentSearchResultsAndAnswer


class AnswerPipeline:
    """Run the complete answer-generation pipeline for a query."""

    def __init__(
        self,
        retriever: Retriever,
        context_builder: ContextBuilder,
        prompt_builder: PromptBuilder,
        model_manager: ModelManager,
        token_budget: TokenBudget,
        generator: Generator,
        output_builder: OutputBuilder,
    ) -> None:
        """Initialize the pipeline with its shared services."""

        self.retriever = retriever
        self.context_builder = context_builder
        self.prompt_builder = prompt_builder
        self.model_manager = model_manager
        self.token_budget = token_budget
        self.generator = generator
        self.output_builder = output_builder

    def answer(self, query: Query) -> AnswerResult:
        """Retrieve sources and generate an answer for a query."""

        # Find relevant information before attempting to answer.
        search_results = self.retriever.search(query)

        return self.answer_from_results(
            query,
            search_results,
        )

    def answer_from_results(
        self,
        query: Query,
        search_results: list[SearchResult],
    ) -> AnswerResult:
        """Generate an answer from already retrieved search results."""

        # Generation needs the source material rather than its scores.
        chunks = [
            result.chunk
            for result in search_results
        ]

        answer_text, selected_count = self._generate_from_chunks(
            query,
            chunks,
        )

        # Only report the sources that fitted into the final prompt.
        return AnswerResult(
            answer=answer_text,
            search_results=search_results[:selected_count],
        )

    def _generate_from_chunks(
        self,
        query: Query,
        chunks: list[Chunk],
    ) -> tuple[str, int]:
        """Generate an answer from ordered chunks within the token budget."""

        fitted_prompt = self._build_fitting_prompt(
            query,
            chunks,
        )

        # Even without source material, the question and instructions
        # may be too large for the model to process.
        if fitted_prompt is None:
            return (
                "The query is too large to fit within the model "
                "context window.",
                0,
            )

        # Generate the answer only after confirming that the prompt fits.
        context, formatted_prompt = fitted_prompt
        answer_text = self.generator.generate(formatted_prompt)

        return answer_text, len(context.selected_chunks)

    def _build_fitting_prompt(
        self,
        query: Query,
        chunks: list[Chunk],
    ) -> tuple[ContextResult, str] | None:
        """Build the largest model prompt that fits the token budget."""

        # Work with a separate list so removing chunks does not
        # modify the original collection of retrieved sources.
        selected_chunks = chunks[:]

        while True:
            # Combine the source material with the question and
            # instructions, then format it for the language model.
            context = self.context_builder.build(selected_chunks)
            prompt_string = self.prompt_builder.build(
                query,
                context,
            )
            formatted_prompt = self.model_manager.format_prompt(
                prompt_string,
            )

            # Check the complete formatted prompt, not just the
            # retrieved text, against the available token budget.
            if self.token_budget.fits(formatted_prompt):
                return context, formatted_prompt

            if not selected_chunks:
                return None

            # Remove the lowest-ranked remaining chunk and try again.
            selected_chunks = selected_chunks[:-1]

    def answer_dataset(
        self,
        search_results: StudentSearchResults,
    ) -> StudentSearchResultsAndAnswer:
        """Create answers for a dataset using its already-retrieved sources."""

        answers: list[MinimalAnswer] = []

        for search_result in tqdm(
            search_results.search_results, desc="Generating answers"
        ):
            # Recover the original chunks from the saved source
            # references instead of performing retrieval again.
            resolved_chunks = resolve_sources(
                search_result.retrieved_sources,
                self.retriever.chunks,
            )

            query = Query(
                text=search_result.question,
                k=search_results.k,
            )

            answer_text, _ = self._generate_from_chunks(
                query,
                resolved_chunks,
            )

            # Attach the generated answer to the existing search result.
            answer = self.output_builder.build_answer(
                search_result=search_result,
                answer=answer_text,
            )

            answers.append(answer)

        # Assemble all individual answers into one dataset result.
        return self.output_builder.build_answers(
            answers=answers,
            k=search_results.k,
        )

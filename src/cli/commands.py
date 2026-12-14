"""Expose indexing, retrieval, answering, and evaluation as CLI commands."""

from pathlib import Path

from pydantic import ValidationError

from src.app.app_builder import AppBuilder
from src.config.config import Config
from src.datasets.dataset_loader import DatasetLoader
from src.datasets.dataset_writer import DataSetWriter
from src.models.evaluation_models import (
    AnsweredQuestion,
    MinimalSource,
    StudentSearchResults,
)
from src.models.query import Query
from src.output.output_builder import OutputBuilder


def source_spans_overlap(
    expected_source: MinimalSource,
    retrieved_source: MinimalSource,
    minimum_iou: float = 0.05,
) -> bool:
    """Check whether two sources in the same file overlap sufficiently."""

    # Character positions are only comparable within the same file.
    if expected_source.file_path != retrieved_source.file_path:
        return False

    # Find the character range shared by both sources.
    overlap_start = max(
        expected_source.first_character_index,
        retrieved_source.first_character_index,
    )
    overlap_end = min(
        expected_source.last_character_index,
        retrieved_source.last_character_index,
    )

    # Source character indexes are inclusive.
    intersection_length = max(0, overlap_end - overlap_start + 1)

    if intersection_length == 0:
        return False

    expected_length = (
        expected_source.last_character_index
        - expected_source.first_character_index
        + 1
    )
    retrieved_length = (
        retrieved_source.last_character_index
        - retrieved_source.first_character_index
        + 1
    )

    # Count the combined range without counting shared characters twice.
    union_length = (
        expected_length + retrieved_length - intersection_length
    )

    # Measure the shared portion relative to the combined source range.
    intersection_over_union = intersection_length / union_length

    return intersection_over_union >= minimum_iou


class Commands:
    """Provide the commands exposed through Python Fire."""

    def __init__(self) -> None:
        """Initialize the CLI with conventional project paths."""

        self.corpus_root = Path("data/raw")
        self.index_path = Path("data/processed/chunks.json")

    def index(self, max_chunk_size: int = 2000) -> None:
        """Index the raw corpus using the requested maximum chunk size."""

        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be positive")

        # Assemble the indexing pipeline using the requested chunk size.
        builder = AppBuilder(Config(max_chunk_size=max_chunk_size))
        chunks = builder.build_index_pipeline().run(
            self.corpus_root, self.index_path
        )

        print(f"Indexed {len(chunks)} chunks into {self.index_path}")

    def search(self, query: str, k: int = 10) -> None:
        """Print ranked source locations for a single query."""

        # Validate the request before loading the saved index.
        try:
            validated_query = Query(text=query, k=k)
        except ValidationError as error:
            print(f"Invalid query: {error.errors()[0]['msg']}")
            return

        pipeline = AppBuilder(Config()).build_search_pipeline(self.index_path)
        results = pipeline.search(validated_query)

        if not results:
            print("No matching results found.")
            return

        output_builder = OutputBuilder()

        # Print the original source locations in retrieval order.
        for result in results:
            source = output_builder.build_source(result)
            print(source.model_dump_json())

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = "outputs",
    ) -> None:
        """Retrieve sources for a dataset and save evaluator-facing JSON."""

        dataset = DatasetLoader().load(Path(dataset_path))

        # Build the search pipeline once and reuse it for every question.
        pipeline = AppBuilder(Config()).build_search_pipeline(self.index_path)
        results = pipeline.search_dataset(dataset, k)

        # Create the destination directory before writing the results.
        destination = Path(save_directory)
        destination.mkdir(parents=True, exist_ok=True)
        output_path = destination / "student_search_results.json"
        DataSetWriter().write(results, output_path)
        print(f"Saved search results to {output_path}")

    def answer(self, query: str, k: int = 10) -> None:
        """Retrieve sources and print a generated answer."""

        # Reject invalid requests before preparing model resources.
        try:
            validated_query = Query(text=query, k=k)
        except ValidationError as error:
            print(f"Invalid query: {error.errors()[0]['msg']}")
            return

        pipeline = AppBuilder(Config()).build_answer_pipeline(self.index_path)
        result = pipeline.answer(validated_query)
        print(result.answer)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "outputs",
    ) -> None:
        """Answer using earlier retrieved sources, without searching again."""

        # Reuse previously saved retrieval results rather than
        # performing a new search for every question.
        search_results = DatasetLoader().load_search_results(
            Path(student_search_results_path)
        )

        pipeline = AppBuilder(Config()).build_answer_pipeline(self.index_path)
        answers = pipeline.answer_dataset(search_results)

        destination = Path(save_directory)
        destination.mkdir(parents=True, exist_ok=True)
        output_path = destination / "student_search_results_and_answer.json"
        DataSetWriter().write(answers, output_path)
        print(f"Saved answers to {output_path}")

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Report source-level recall at k using overlapping source spans."""

        # Load our retrieval results and the reference question dataset.
        predictions: StudentSearchResults = (
            DatasetLoader().load_search_results(
                Path(student_search_results_path)
            )
        )
        dataset = DatasetLoader().load(Path(dataset_path))

        # Match questions by their IDs rather than relying on
        # both datasets having the same question order.
        gold_by_id = {
            question.question_id: question
            for question in dataset.rag_questions
            if isinstance(question, AnsweredQuestion)
        }

        scores: list[float] = []

        for prediction in predictions.search_results:
            gold = gold_by_id.get(prediction.question_id)

            # Recall cannot be calculated without reference sources.
            if gold is None or not gold.sources:
                continue

            retrieved_sources = prediction.retrieved_sources[:predictions.k]

            # Count how many expected sources are matched by at least
            # one of the retrieved sources within the requested top k.
            matched_sources = sum(
                1
                for expected_source in gold.sources
                if any(
                    source_spans_overlap(expected_source, retrieved_source)
                    for retrieved_source in retrieved_sources
                )
            )

            # Calculate recall independently for each question.
            question_recall = matched_sources / len(gold.sources)
            scores.append(question_recall)

        if not scores:
            print("No comparable questions with reference sources found.")
            return

        # Give every evaluated question equal weight in the final score.
        recall = sum(scores) / len(scores)

        print(
            f"Source recall@{predictions.k}: {recall:.2%} "
            f"({len(scores)} evaluated questions)"
        )

"""Retrieve and rank chunks using BM25."""

from pathlib import Path

from rank_bm25 import BM25Okapi

from src.models.chunk import Chunk
from src.models.query import Query
from src.models.search_result import SearchResult
from src.retrieval.retrieval_utils import RetrievalTokenizer


class Retriever:
    """Search a prepared BM25 index and return ranked chunk results."""

    def __init__(
        self,
        bm25_index: BM25Okapi,
        chunks: list[Chunk],
        tokenizer: RetrievalTokenizer,
    ) -> None:
        """Initialize retriever with its BM25 index, chunks, and tokenizer."""

        self.bm25_index = bm25_index
        self.chunks = chunks
        self.tokenizer = tokenizer

    def search(self, query: Query) -> list[SearchResult]:
        """Search and lightly rerank the strongest BM25 candidates."""

        query_tokens = self.tokenizer.tokenize(query.text)

        # Remove common words that contribute little to the meaning
        # of a typical natural-language search query.
        common_words = {
            "a", "an", "are", "does", "how", "is",
            "its", "of", "the", "to", "what",
        }

        filtered_tokens = [
            token
            for token in query_tokens
            if token not in common_words
        ]

        # Keep the original tokens if filtering removes everything.
        if filtered_tokens:
            query_tokens = filtered_tokens

        # Return no results when the index contains no query terms.
        if not any(token in self.bm25_index.idf for token in query_tokens):
            return []

        # Calculate an initial relevance score for every indexed chunk.
        bm25_scores = self.bm25_index.get_scores(query_tokens)

        # Scores follow the same order as the original chunk list.
        # Pair each chunk with its score and rank the strongest first.
        scored_chunks = list(zip(self.chunks, bm25_scores))
        scored_chunks.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        # Consider more candidates than requested so that reranking
        # can promote relevant chunks from outside the initial top k.
        candidate_count = max(query.k, 30)
        candidates = scored_chunks[:candidate_count]

        # Count each distinct query term only once during reranking.
        distinct_query_tokens = set(query_tokens)

        # Use positive IDF values to measure query token importance.
        # Rare terms generally contribute more than common terms.
        token_weights = {
            token: max(self.bm25_index.idf.get(token, 0.0), 0.0)
            for token in distinct_query_tokens
        }

        total_weight = sum(token_weights.values())

        # Use the strongest initial score to scale the coverage bonus
        # relative to the BM25 scores for this particular query.
        if candidates:
            highest_score = max(
                float(score)
                for _, score in candidates
            )
        else:
            highest_score = 0.0

        reranked_chunks: list[tuple[Chunk, float]] = []

        for chunk, score in candidates:
            # Use the same searchable content as the index builder
            # so both ranking stages consider the same information.
            # Include directory context alongside the filename.
            file_path = Path(chunk.file_path).with_suffix("")
            path_context = " ".join(file_path.parts)

            heading = chunk.section_heading or ""
            searchable_text = f"{path_context}\n{heading}\n{chunk.text}"
            chunk_tokens = set(self.tokenizer.tokenize(searchable_text))

            # Find which distinct query terms occur in this chunk.
            # Distinguish actual content matches from metadata matches.
            content_tokens = set(self.tokenizer.tokenize(chunk.text))

            matching_tokens = distinct_query_tokens & chunk_tokens
            content_matches = distinct_query_tokens & content_tokens

            if total_weight > 0.0:
                enriched_coverage = (
                    sum(token_weights[token] for token in matching_tokens)
                    / total_weight
                )

                content_coverage = (
                    sum(token_weights[token] for token in content_matches)
                    / total_weight
                )

                coverage = (
                    0.5 * enriched_coverage
                    + 0.5 * content_coverage
                )
            else:
                coverage = 0.0

            # Adjust the original BM25 score using weighted coverage.
            # The coverage bonus is scaled by 25% of the best score.
            bonus = highest_score * 0.25 * coverage
            adjusted_score = float(score) + bonus

            reranked_chunks.append((chunk, adjusted_score))

        # Sort again because the coverage adjustment may change
        # the original order of the BM25 candidates.
        reranked_chunks.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        results: list[SearchResult] = []

        # Return only the requested number of results and assign
        # their final ranks after reranking has been completed.
        for rank, (chunk, score) in enumerate(
            reranked_chunks[:query.k],
            start=1,
        ):
            results.append(
                SearchResult(
                    chunk=chunk,
                    score=score,
                    rank=rank,
                )
            )

        return results

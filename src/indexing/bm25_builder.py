"""Build BM25 indexes from finalized chunks."""

from pathlib import Path

from rank_bm25 import BM25Okapi

from src.models.chunk import Chunk
from src.retrieval.retrieval_utils import RetrievalTokenizer


class BM25Builder:
    """Build BM25 indexes from finalized chunks."""

    def __init__(
        self,
        tokenizer: RetrievalTokenizer,
    ) -> None:
        """Initialize the builder with a retrieval tokenizer."""

        self.tokenizer = tokenizer

    def build(
        self,
        chunks: list[Chunk],
    ) -> BM25Okapi:
        """Build a BM25 index from finalized chunks."""

        # An empty corpus provides no information to build an index from.
        if not chunks:
            raise ValueError("Can't build BM25 index from an empty chunk list")

        tokenized_corpus: list[list[str]] = []

        for chunk in chunks:
            # Include filename and section context to make chunks easier
            # to find without modifying their original source text.
            # Include directory context alongside the filename.
            file_path = Path(chunk.file_path).with_suffix("")
            path_context = " ".join(file_path.parts)

            heading = chunk.section_heading or ""
            searchable_text = f"{path_context}\n{heading}\n{chunk.text}"

            # Use the shared tokenizer to prepare each chunk for BM25.
            chunk_tokens = self.tokenizer.tokenize(searchable_text)
            tokenized_corpus.append(chunk_tokens)

        # Build the index once all chunks have been tokenized.
        bm25_index = BM25Okapi(tokenized_corpus)

        return bm25_index

"""Use Python's AST to split source code into structured chunks."""

import ast

from src.indexing.index_models import LoadedSourceFile
from src.indexing.indexing_utils import get_node_character_indexes
from src.models.chunk import Chunk


class PythonChunker:
    """Split loaded Python source files into structure-aware chunks."""

    def __init__(self, max_chunk_size: int) -> None:
        """Store the maximum permitted chunk size."""
        self.max_chunk_size = max_chunk_size

    def chunk(self, source_file: LoadedSourceFile) -> list[Chunk]:
        """Split one loaded Python source file into structured chunks."""

        # Try to preserve Python's structure. If parsing fails,
        # we can still index the file using a simpler approach.
        try:
            syntax_tree = ast.parse(source_file.text)
        except SyntaxError:
            return self._chunk_unparseable_file(source_file)

        chunks: list[Chunk] = []
        module_nodes: list[ast.stmt] = []

        for node in syntax_tree.body:
            # Collect consecutive module-level statements separately
            # from functions and classes.
            if not isinstance(
                node,
                (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                ),
            ):
                module_nodes.append(node)
                continue

            # Store the preceding module statements before processing
            # the next function or class.
            if module_nodes:
                chunks.extend(
                    self._chunk_module_nodes(
                        source_file,
                        module_nodes,
                    ),
                )
                module_nodes = []

            # Extract the original source rather than reconstructing
            # the code from the syntax tree.
            node_text = ast.get_source_segment(
                source_file.text,
                node,
            )

            if node_text is None:
                continue

            # Keep complete functions and classes whenever possible.
            # Only split their contents if they exceed the size limit.
            if len(node_text) <= self.max_chunk_size:
                chunks.append(
                    self._build_ast_chunk(
                        source_file,
                        node,
                        node_text,
                        self._node_chunk_type(node),
                    ),
                )
            else:
                chunks.extend(
                    self._chunk_oversized_node(
                        source_file,
                        node,
                    ),
                )

        # A file may end with module-level statements rather than
        # a function or class. These still need to be processed.
        if module_nodes:
            chunks.extend(
                self._chunk_module_nodes(
                    source_file,
                    module_nodes,
                ),
            )

        return chunks

    def _chunk_unparseable_file(
        self,
        source_file: LoadedSourceFile,
    ) -> list[Chunk]:
        """Split unparseable Python into line-based chunks."""

        chunks: list[Chunk] = []
        current_text = ""
        current_start = 0

        # Track the position in the original file as we read each line.
        position = 0

        # Preserve line endings so the character positions remain
        # consistent with the original source.
        for line in source_file.text.splitlines(keepends=True):
            if len(current_text) + len(line) > self.max_chunk_size:
                # Store the accumulated text before exceeding the limit.
                if current_text:
                    chunks.append(
                        self._build_chunk(
                            source_file,
                            current_text,
                            current_start,
                            position - 1,
                            "syntax_fallback",
                        )
                    )
                    current_text = ""

                current_start = position

            # A single line may itself exceed the maximum chunk size.
            # In that case, splitting by characters is our last resort.
            if len(line) > self.max_chunk_size:
                chunks.extend(
                    self._split_raw_line(
                        source_file,
                        line,
                        position,
                    )
                )
                position += len(line)
                current_start = position
                continue

            current_text += line
            position += len(line)

        # Store any remaining text that has not yet been added.
        if current_text:
            chunks.append(
                self._build_chunk(
                    source_file,
                    current_text,
                    current_start,
                    position - 1,
                    "syntax_fallback",
                )
            )

        return chunks

    def _chunk_module_nodes(
        self,
        source_file: LoadedSourceFile,
        module_nodes: list[ast.stmt],
    ) -> list[Chunk]:
        """Chunk a consecutive group of module-level statements."""

        # Use the first and last nodes to establish the boundaries
        # of the entire group of statements.
        first_node = module_nodes[0]
        first_char_index, _ = get_node_character_indexes(
            source_file.text,
            first_node,
        )

        last_node = module_nodes[-1]
        _, last_char_index = get_node_character_indexes(
            source_file.text,
            last_node,
        )

        # Our end index is inclusive, whereas Python slicing excludes
        # the end position. Add one to include the final character.
        module_text = source_file.text[
            first_char_index:last_char_index + 1
        ]

        # Keep related module statements together if they fit.
        if len(module_text) <= self.max_chunk_size:
            return [
                self._build_chunk(
                    source_file,
                    module_text,
                    first_char_index,
                    last_char_index,
                    "module",
                ),
            ]

        chunks: list[Chunk] = []

        # If the group is too large, process its statements separately.
        for node in module_nodes:
            node_text = ast.get_source_segment(
                source_file.text,
                node,
            )

            if node_text is None:
                continue

            if len(node_text) <= self.max_chunk_size:
                chunks.append(
                    self._build_ast_chunk(
                        source_file,
                        node,
                        node_text,
                        "module",
                    ),
                )
            else:
                chunks.extend(
                    self._split_oversized_child(
                        source_file,
                        node,
                        node_text,
                    ),
                )

        return chunks

    def _chunk_oversized_node(
        self,
        source_file: LoadedSourceFile,
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    ) -> list[Chunk]:
        """Split an oversized structural node by its child statements."""

        chunks: list[Chunk] = []

        # Rather than cutting a large function or class arbitrarily,
        # try to preserve the individual statements within its body.
        for child in node.body:
            child_text = ast.get_source_segment(
                source_file.text,
                child,
            )
            if child_text is None:
                continue

            if len(child_text) <= self.max_chunk_size:
                chunks.append(
                    self._build_ast_chunk(
                        source_file,
                        child,
                        child_text,
                        type(child).__name__,
                    ),
                )
            else:
                # The child is still too large to keep intact,
                # so we fall back to splitting it by lines.
                chunks.extend(
                    self._split_oversized_child(
                        source_file,
                        child,
                        child_text,
                    ),
                )

        return chunks

    def _split_oversized_child(
        self,
        source_file: LoadedSourceFile,
        child: ast.stmt,
        child_text: str,
    ) -> list[Chunk]:
        """Split an oversized child by lines, then characters if needed."""

        chunks: list[Chunk] = []
        child_lines = child_text.splitlines(keepends=True)

        # Establish the original boundaries before splitting the child.
        (
            current_piece_start,
            child_end_index,
        ) = get_node_character_indexes(
            source_file.text,
            child,
        )
        current_piece = ""

        for line in child_lines:
            if len(line) > self.max_chunk_size:
                # Save any accumulated lines before handling a line
                # that is too large to fit into a chunk on its own.
                if current_piece:
                    current_piece_end = (
                        current_piece_start
                        + len(current_piece)
                        - 1
                    )
                    chunks.append(
                        self._build_chunk(
                            source_file,
                            current_piece,
                            current_piece_start,
                            current_piece_end,
                            "line_fallback",
                        ),
                    )
                    current_piece_start = current_piece_end + 1
                    current_piece = ""

                chunks.extend(
                    self._split_raw_line(
                        source_file,
                        line,
                        current_piece_start,
                    ),
                )

                # Move past the line that has already been processed.
                current_piece_start += len(line)

            elif (
                len(current_piece + line)
                > self.max_chunk_size
            ):
                # The next line would exceed the limit. Store the
                # current piece and start a new one with that line.
                current_piece_end = (
                    current_piece_start
                    + len(current_piece)
                    - 1
                )

                chunks.append(
                    self._build_chunk(
                        source_file,
                        current_piece,
                        current_piece_start,
                        current_piece_end,
                        "line_fallback",
                    ),
                )

                current_piece_start = current_piece_end + 1
                current_piece = line

            else:
                current_piece += line

        # The final piece ends at the original child's end position.
        if current_piece:
            chunks.append(
                self._build_chunk(
                    source_file,
                    current_piece,
                    current_piece_start,
                    child_end_index,
                    "line_fallback",
                ),
            )

        return chunks

    def _split_raw_line(
        self,
        source_file: LoadedSourceFile,
        line: str,
        line_start_index: int,
    ) -> list[Chunk]:
        """Split one oversized line into raw character chunks."""

        chunks: list[Chunk] = []
        line_start = 0

        # No smaller structure is available, so split the line into
        # pieces that respect the maximum permitted chunk size.
        while line_start < len(line):
            raw_piece = line[
                line_start:line_start + self.max_chunk_size
            ]

            # Convert the position within the line into a position
            # within the original source file.
            raw_piece_start = line_start_index + line_start
            raw_piece_end = (
                raw_piece_start
                + len(raw_piece)
                - 1
            )

            chunks.append(
                self._build_chunk(
                    source_file,
                    raw_piece,
                    raw_piece_start,
                    raw_piece_end,
                    "character_fallback",
                ),
            )
            line_start += len(raw_piece)

        return chunks

    def _build_ast_chunk(
        self,
        source_file: LoadedSourceFile,
        node: ast.stmt,
        text: str,
        chunk_type: str,
    ) -> Chunk:
        """Build a chunk using the exact indexes of an AST node."""

        # Convert AST position information into character indexes
        # before creating the chunk.
        first_char_index, last_char_index = (
            get_node_character_indexes(
                source_file.text,
                node,
            )
        )

        return self._build_chunk(
            source_file,
            text,
            first_char_index,
            last_char_index,
            chunk_type,
        )

    def _build_chunk(
        self,
        source_file: LoadedSourceFile,
        text: str,
        first_char_index: int,
        last_char_index: int,
        chunk_type: str,
    ) -> Chunk:
        """Build a chunk from text, indexes, and metadata."""

        # All splitting methods use the same chunk model, regardless
        # of how the original source was divided.
        return Chunk(
            text=text,
            file_path=str(source_file.path),
            first_character_index=first_char_index,
            last_character_index=last_char_index,
            file_type=source_file.file_type,
            chunk_type=chunk_type,
        )

    def _node_chunk_type(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    ) -> str:
        """Return the chunk type for a top-level structural node."""

        if isinstance(node, ast.FunctionDef):
            return "function"

        if isinstance(node, ast.AsyncFunctionDef):
            return "async_function"

        return "class"

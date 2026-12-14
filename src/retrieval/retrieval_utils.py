"""Provide shared retrieval utilities for BM25 tokenization."""

import re


class RetrievalTokenizer:
    """Turn text into tokens suitable for BM25 retrieval."""

    def tokenize(self, text: str) -> list[str]:
        """Take text and return normalized tokens suitable for retrieval."""

        if not text.strip():
            return []

        # Preserve letters, numbers and underscores so that complete
        # Python identifiers can be retained as searchable tokens.
        raw_tokens = re.findall(r"[A-Za-z0-9_]+", text)
        tokens: list[str] = []

        for raw_token in raw_tokens:
            # Normalize case so matching is not case-sensitive.
            normalized_token = raw_token.lower()
            tokens.append(normalized_token)

            # Keep both the complete identifier and its individual
            # components to support exact and partial identifier matches.
            identifier_components = self._split_identifier(raw_token)

            # Avoid adding the same token twice for ordinary words.
            if identifier_components != [normalized_token]:
                tokens.extend(identifier_components)

        return tokens

    def _split_identifier(self, identifier: str) -> list[str]:
        """Split one identifier into useful retrieval components."""

        # Separate snake_case identifiers at their underscores.
        snake_parts = identifier.split("_")
        components: list[str] = []

        for part in snake_parts:
            # Identify CamelCase components, acronyms and numbers.
            camel_parts = re.findall(
                r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|\d+",
                part,
            )
            components.extend(camel_parts)

        # Normalize the components after identifying case boundaries.
        normalized_components = [
            component.lower()
            for component in components
        ]

        return normalized_components

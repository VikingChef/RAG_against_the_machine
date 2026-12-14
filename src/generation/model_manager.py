"""Manage model loading, caching, and Qwen-specific formatting."""

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


class ModelManager:
    """Manage lazy model resources and model-specific prompt formatting."""

    def __init__(
        self,
        model_name: str,
    ) -> None:
        """Initialize the manager with unloaded model resources."""

        self.model_name = model_name

        # Delay loading until the tokenizer or model is actually needed.
        self._tokenizer: PreTrainedTokenizerBase | None = None
        self._model: PreTrainedModel | None = None

    @property
    def tokenizer(
        self,
    ) -> PreTrainedTokenizerBase:
        """Return the tokenizer, loading and caching it if needed."""

        # Load the tokenizer once and reuse it for subsequent requests.
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name
            )

        if not isinstance(
            self._tokenizer,
            PreTrainedTokenizerBase,
        ):
            raise TypeError(
                "Loaded tokenizer is not a valid pretrained tokenizer"
            )

        return self._tokenizer

    @property
    def model(
        self,
    ) -> PreTrainedModel:
        """Return the model, loading and caching it if needed."""

        # Avoid repeatedly loading the language model into memory.
        if self._model is None:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name
            )

        if not isinstance(self._model, PreTrainedModel):
            raise TypeError(
                "Loaded model is not a valid pretrained model"
            )

        return self._model

    def format_prompt(
        self,
        prompt: str,
    ) -> str:
        """Apply the model chat template to a semantic prompt."""

        # Present the prepared prompt as a user message.
        messages: list[dict[str, str]] = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        # Apply the model's expected conversation format and indicate
        # that it should generate the assistant's response.
        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        # Keep the prompt as text for token budgeting and generation.
        if not isinstance(formatted_prompt, str):
            raise TypeError(
                "Formatted prompt is not a string"
            )

        return formatted_prompt

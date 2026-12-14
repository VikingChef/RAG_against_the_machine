"""Generate answer text from model-formatted prompts."""

from typing import Any, cast

from src.generation.model_manager import ModelManager


class Generator:
    """Generate answer text from a formatted model prompt."""

    def __init__(
        self,
        model_manager: ModelManager,
        max_new_tokens: int,
    ) -> None:
        """Initialize the generator with shared model resources."""

        self.model_manager = model_manager
        self.max_new_tokens = max_new_tokens

    def generate(
        self,
        formatted_prompt: str,
    ) -> str:
        """Generate answer text from a formatted model prompt."""

        # Convert the prompt into numerical tokens stored in
        # PyTorch tensors, which the language model can process.
        model_inputs = self.model_manager.tokenizer(
            formatted_prompt,
            return_tensors="pt",
        )

        # Allow mypy to accept the model-specific generation method.
        model = cast(Any, self.model_manager.model)

        # Generate a continuation within the configured output limit.
        generated_tokens = model.generate(
            **model_inputs,
            max_new_tokens=self.max_new_tokens,
        )

        # The generated sequence includes the original prompt.
        # Remove those input tokens to retain only the new output.
        input_length = model_inputs["input_ids"].shape[1]
        answer_tokens = generated_tokens[0][input_length:]

        # Convert the generated tokens back into readable text
        # without the model's special formatting tokens.
        answer_text = self.model_manager.tokenizer.decode(
            answer_tokens,
            skip_special_tokens=True,
        )

        if not isinstance(answer_text, str):
            raise TypeError(
                "Answer text is not a string"
            )

        return answer_text

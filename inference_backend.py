"""
Inference backend abstraction for running LLM experiments.

Supports llama-cpp-python (Metal-accelerated on Apple Silicon) and
Aphrodite (CUDA, for cloud GPU use).
"""

from abc import ABC, abstractmethod
from typing import List, Optional


class InferenceBackend(ABC):
    """Abstract base class for inference backends."""

    @abstractmethod
    def load_model(self, model_path: str, **kwargs) -> None:
        """Load a model from the given path."""
        pass

    @abstractmethod
    def generate(self, prompts: List[str], max_tokens: int = 100) -> List[str]:
        """Generate completions for a list of prompts."""
        pass

    @abstractmethod
    def get_model_info(self) -> dict:
        """Return metadata about the loaded model (name, size, etc.)."""
        pass


class LlamaCppBackend(InferenceBackend):
    """Backend using llama-cpp-python with Metal acceleration."""

    def __init__(self):
        self.model = None
        self.model_path = None

    def load_model(
        self,
        model_path: str,
        n_gpu_layers: int = -1,
        n_ctx: int = 2048,
        verbose: bool = False,
        **kwargs,
    ) -> None:
        from llama_cpp import Llama

        self.model_path = model_path
        self.model = Llama(
            model_path=model_path,
            n_gpu_layers=n_gpu_layers,
            n_ctx=n_ctx,
            verbose=verbose,
        )
        print(f"Model loaded: {model_path} (n_gpu_layers={n_gpu_layers})")

    def generate(self, prompts: List[str], max_tokens: int = 100) -> List[str]:
        results = []
        for prompt in prompts:
            output = self.model(
                prompt,
                max_tokens=max_tokens,
                temperature=0.0,
                top_p=1.0,
                repeat_penalty=1.0,
                echo=False,
            )
            text = output["choices"][0]["text"].strip()
            results.append(text)
        return results

    def get_model_info(self) -> dict:
        info = {"backend": "llama-cpp-python", "model_path": self.model_path}
        if self.model is not None:
            info["n_ctx"] = self.model.n_ctx()
            info["n_params"] = getattr(self.model, "n_params", None)
        return info


class AphroditeBackend(InferenceBackend):
    """Backend using Aphrodite (CUDA) for cloud GPU use."""

    def __init__(self):
        self.llm = None
        self.sampling_params = None
        self.model_path = None

    def load_model(
        self,
        model_path: str,
        tokenizer: Optional[str] = None,
        max_model_len: int = 2048,
        gpu_memory_utilization: float = 0.9,
        **kwargs,
    ) -> None:
        from aphrodite import LLM, SamplingParams

        self.model_path = model_path
        self.llm = LLM(
            model=model_path,
            tokenizer=tokenizer,
            trust_remote_code=True,
            dtype="auto",
            tensor_parallel_size=1,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=True,
            kv_cache_dtype="auto",
            quantization="gguf",
        )
        self.sampling_params = SamplingParams(
            max_tokens=100,
            temperature=0.0,
            top_p=1.0,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            repetition_penalty=1.0,
            top_k=-1,
            min_p=0.0,
        )
        print(f"Aphrodite model loaded: {model_path}")

    def generate(self, prompts: List[str], max_tokens: int = 100) -> List[str]:
        if max_tokens != 100:
            from aphrodite import SamplingParams

            sp = SamplingParams(
                max_tokens=max_tokens,
                temperature=0.0,
                top_p=1.0,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                repetition_penalty=1.0,
                top_k=-1,
                min_p=0.0,
            )
        else:
            sp = self.sampling_params

        outputs = self.llm.generate(prompts, sp)
        return [item.outputs[0].text.strip() for item in outputs]

    def get_model_info(self) -> dict:
        return {"backend": "aphrodite", "model_path": self.model_path}


def create_backend(backend_type: str, **kwargs) -> InferenceBackend:
    """Factory function to create an inference backend.

    Args:
        backend_type: 'llamacpp' or 'aphrodite'
        **kwargs: Passed to load_model if model_path is provided

    Returns:
        InferenceBackend instance
    """
    if backend_type == "llamacpp":
        return LlamaCppBackend()
    elif backend_type == "aphrodite":
        return AphroditeBackend()
    else:
        raise ValueError(f"Unknown backend: {backend_type}. Use 'llamacpp' or 'aphrodite'.")

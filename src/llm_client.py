import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "PyTorch is required for local Transformers inference. Install it first, e.g. `pip install torch`."
    ) from e

try:
    import openai
except ImportError:
    openai = None  # Optional; only needed when using the OpenAI backend.

# Always load .env from the project root (parent of src/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")

LLM_BACKEND = os.getenv("LLM_BACKEND", "transformers").lower()

# Use a small, widely available model by default so that
# local inference on CPU is faster and less likely to feel "hung".
# You can override this via the TRANSFORMERS_MODEL_NAME environment variable.
# distilgpt2 is light-weight and usually downloads/loads quickly.
MODEL_NAME = os.getenv("TRANSFORMERS_MODEL_NAME", "distilgpt2")

# Load model and tokenizer once at import time (only for local transformers backend).
tokenizer: Optional[AutoTokenizer]
model: Optional[AutoModelForCausalLM]
_device: str

if LLM_BACKEND == "transformers":
    print(f"Initialising local Transformers backend with model '{MODEL_NAME}'...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    _device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(_device)
    model.eval()
    print(f"Transformers model loaded on device: {_device}")
else:
    tokenizer = None
    model = None
    _device = "cpu"


def _call_openai(prompt: str, max_new_tokens: int) -> Optional[str]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("LLM error: OPENAI_API_KEY is not set for OpenAI backend.")
        return None

    if openai is None:
        print("LLM error: openai package is not installed. Run `pip install openai`.")
        return None

    openai.api_key = api_key
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    try:
        resp = openai.ChatCompletion.create(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise scientific information extraction assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_new_tokens,
            temperature=0.0,
        )
        return resp.choices[0].message["content"].strip()
    except Exception as e:  # pragma: no cover - simple logging
        print(f"OpenAI LLM error: {e}")
        return None


def _call_transformers(
    prompt: str,
    model_name: Optional[str],
    max_new_tokens: int,
) -> Optional[str]:
    try:
        tok = tokenizer
        mdl = model

        if tok is None or mdl is None:
            print("LLM error: Transformers backend not initialised.")
            return None

        if model_name and model_name != MODEL_NAME:
            # Optionally load a different model on demand
            tok = AutoTokenizer.from_pretrained(model_name)
            mdl = AutoModelForCausalLM.from_pretrained(model_name)
            if tok.pad_token is None and tok.eos_token is not None:
                tok.pad_token = tok.eos_token
            mdl.to(_device)
            mdl.eval()

        # Prefer chat formatting only when the tokenizer actually has a chat template
        # (instruction/chat models). For base models like GPT-2, fall back to a plain prompt.
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            messages = [
                {
                    "role": "system",
                    "content": "You are a precise scientific information extraction assistant.",
                },
                {"role": "user", "content": prompt},
            ]
            formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok(formatted, return_tensors="pt")
        else:
            inputs = tok(prompt, return_tensors="pt")

        inputs = {k: v.to(_device) for k, v in inputs.items()}
        input_length = inputs["input_ids"].shape[1]
        outputs = mdl.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        # Decode only the newly generated tokens (exclude the prompt)
        generated = tok.decode(outputs[0][input_length:], skip_special_tokens=True)
        return generated.strip()
    except Exception as e:  # pragma: no cover - simple logging
        print(f"Transformers LLM error: {e}")
        return None


def call_llm(
    prompt: str,
    model_name: Optional[str] = None,
    max_new_tokens: int = 512,
) -> Optional[str]:
    """
    Call the configured LLM backend.

    - If LLM_BACKEND=openai, use the OpenAI ChatCompletion API.
    - Otherwise, use a local Hugging Face Transformers model.
    """
    if LLM_BACKEND == "openai":
        return _call_openai(prompt, max_new_tokens)

    return _call_transformers(prompt, model_name, max_new_tokens)


__all__ = ["call_llm"]


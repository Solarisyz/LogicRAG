import json
import os
import time
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from dotenv import load_dotenv

from config.config import LLM_PROVIDERS, ROOT


class InvalidModelResponse(RuntimeError):
    """The request succeeded but the model returned an unusable payload."""


@dataclass(frozen=True, slots=True)
class ChatClient:
    provider: str
    base_url: str
    model: str
    api_key: str = field(repr=False)

    @classmethod
    def from_environment(cls) -> "ChatClient":
        load_dotenv(ROOT / ".env", interpolate=False)
        provider = os.getenv("LOGICRAG_LLM_PROVIDER", "").strip().lower()
        if not provider:
            deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            qwen_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
            provider = "qwen" if qwen_key and not deepseek_key else "deepseek"
        if provider not in LLM_PROVIDERS:
            raise ValueError("LOGICRAG_LLM_PROVIDER must be deepseek or qwen.")
        key_name, default_url, default_model = LLM_PROVIDERS[provider]
        key = os.getenv(key_name, "").strip()
        if not key:
            raise ValueError(f"{key_name} is missing. Set it in the environment or the project .env.")
        base_url = (os.getenv("LOGICRAG_LLM_BASE_URL") or default_url).strip().rstrip("/")
        model = (os.getenv("LOGICRAG_LLM_MODEL") or default_model).strip()
        parsed = urlsplit(base_url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("LOGICRAG_LLM_BASE_URL must be a valid HTTPS API base URL.")
        if not model:
            raise ValueError("LOGICRAG_LLM_MODEL must be a nonempty model name.")
        return cls(provider, base_url, model, key)

    def complete(self, prompt: str, *, as_json: bool = False, max_tokens: int = 128) -> tuple[str | dict, str]:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if self.provider == "deepseek":
            body["thinking"] = {"type": "disabled"}
        else:
            body["enable_thinking"] = False
        if as_json:
            body["response_format"] = {"type": "json_object"}
        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        for attempt in range(3):
            try:
                with urlopen(request, timeout=60) as response:
                    payload = json.load(response)
                break
            except HTTPError as error:
                if attempt == 2 or error.code not in {429, 500, 502, 503, 504}:
                    raise RuntimeError(f"{self.provider} chat request failed with HTTP {error.code}.") from None
            except (URLError, TimeoutError) as error:
                if attempt == 2:
                    raise RuntimeError(f"Could not reach {self.provider}: {error}") from None
            except json.JSONDecodeError as error:
                raise InvalidModelResponse("API response is not valid JSON.") from error
            time.sleep(2 ** attempt)
        try:
            text = payload["choices"][0]["message"]["content"].strip()
        except (AttributeError, IndexError, KeyError, TypeError) as error:
            raise InvalidModelResponse("Model response has no message text.") from error
        if not text:
            raise InvalidModelResponse("Model returned an empty message.")
        model = payload.get("model") or self.model
        if not as_json:
            return text, model
        try:
            value = json.loads(text)
        except json.JSONDecodeError as error:
            raise InvalidModelResponse("Model did not return valid JSON.") from error
        if not isinstance(value, dict):
            raise InvalidModelResponse("Model JSON response must be an object.")
        return value, model


def smoke_api() -> dict:
    client = ChatClient.from_environment()
    answer, text_model = client.complete("What is the capital of France? Answer with the city only.")
    result, json_model = client.complete(
        'Return a JSON object with one field "answer" containing the capital of France.',
        as_json=True,
    )
    if answer.casefold().strip(".") != "paris" or str(result.get("answer", "")).casefold() != "paris":
        raise RuntimeError("Model did not pass the expected short-answer and JSON checks.")
    return {
        "provider": client.provider,
        "requested_model": client.model,
        "text_response_model": text_model,
        "json_response_model": json_model,
        "text_answer": answer,
        "json_answer": result,
    }

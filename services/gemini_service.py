from typing import Any, List, Optional

from google import genai
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr


class GeminiChatModel(BaseChatModel):
    """LangChain chat model backed by the Google GenAI Interactions API."""

    model: str
    api_key: str
    max_tokens: int = 700
    temperature: float = 0.2
    _client: Any = PrivateAttr(default=None)

    @property
    def _llm_type(self) -> str:
        return "google-genai-interactions"

    def _get_client(self):
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    @staticmethod
    def _split_messages(messages: List[BaseMessage]) -> tuple[str, str]:
        system_parts = []
        turns = []
        for msg in messages:
            content = str(msg.content or "").strip()
            if not content:
                continue
            if isinstance(msg, SystemMessage):
                system_parts.append(content)
            elif isinstance(msg, AIMessage):
                turns.append(f"Assistant: {content}")
            elif isinstance(msg, HumanMessage):
                turns.append(f"User: {content}")
            else:
                turns.append(content)

        system_instruction = "\n\n".join(system_parts)
        if len(turns) == 1 and turns[0].startswith("User: "):
            prompt_input = turns[0][6:]
        else:
            prompt_input = "\n".join(turns)
        return system_instruction, prompt_input

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        system_instruction, prompt_input = self._split_messages(messages)
        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "input": prompt_input,
            "generation_config": {
                "temperature": float(kwargs.get("temperature", self.temperature)),
                "max_output_tokens": int(kwargs.get("max_tokens", self.max_tokens)),
            },
        }
        if system_instruction:
            request_kwargs["system_instruction"] = system_instruction

        response = self._get_client().interactions.create(**request_kwargs)
        content = (getattr(response, "output_text", None) or "").strip()
        if not content:
            raise RuntimeError("Gemini API returned an empty response.")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


class GeminiService:
    provider_name = "Gemini (Google GenAI)"

    def __init__(self, model: str, api_key: str):
        self.model = (model or "gemini-3.5-flash-lite").strip()
        self.api_key = (api_key or "").strip()
        self.chat_model = None

    def initialize(self):
        if not self.api_key:
            raise RuntimeError("No GEMINI_API_KEY configured.")

        self.chat_model = GeminiChatModel(
            model=self.model,
            api_key=self.api_key,
            max_tokens=700,
            temperature=0.2,
        )
        self.chat_model.invoke("Reply with the word OK.", max_tokens=16)
        return self

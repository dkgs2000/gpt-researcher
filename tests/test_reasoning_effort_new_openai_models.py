"""GPT-6.2 Sol, GPT-6.2 Astra and GPT-6.3 Astra take a reasoning effort and refuse a temperature.

``create_chat_completion`` sends ``reasoning_effort`` only to the models in
``SUPPORT_REASONING_EFFORT_MODELS``, so without them these models ran at their default
effort whatever a research step asked for.
"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gpt_researcher.utils.llm import create_chat_completion


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.3-astra"])
async def test_new_openai_reasoning_models_get_an_effort_and_no_temperature(monkeypatch, model):
    monkeypatch.delenv("LLM_KWARGS", raising=False)
    provider = MagicMock()
    provider.get_chat_response = AsyncMock(return_value="ok")
    with patch("gpt_researcher.utils.llm.get_llm", return_value=provider) as mock_get_llm:
        await create_chat_completion(
            messages=[{"role": "user", "content": "Generate a report"}],
            model=model,
            llm_provider="openai",
            temperature=0.4,
            reasoning_effort="high",
        )

    sent = mock_get_llm.call_args.kwargs
    assert sent["reasoning_effort"] == "high"
    assert sent["temperature"] is None

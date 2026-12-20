"""MCP research must keep the model's own analysis as text when the model answers in content blocks.

Reasoning models (GPT-6.3 Astra, Gemini 3, Anthropic thinking models) return a list of
content blocks. ``conduct_research_with_tools`` put that list in the analysis result's
``body``, and ``ResearchConductor._combine_mcp_and_web_context`` then failed the whole
sub-query, web context included, on ``'list' object has no attribute 'strip'``.
"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from gpt_researcher.mcp.research import MCPResearchSkill

BLOCKS = [
    {"type": "reasoning", "id": "rs_1", "summary": []},
    {"type": "text", "text": "OPEC+ kept its "},
    {"type": "text", "text": "targets unchanged."},
]


class _BlockLLM:
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages, **kwargs):
        return AIMessage(content=BLOCKS)


@pytest.mark.asyncio
async def test_an_analysis_in_content_blocks_is_kept_as_text():
    cfg = SimpleNamespace(strategic_llm_model="gpt-6.3-astra", strategic_llm_provider="openai", llm_kwargs={})
    provider = SimpleNamespace(llm=_BlockLLM())
    with patch("gpt_researcher.llm_provider.generic.base.GenericLLMProvider.from_provider", return_value=provider):
        results = await MCPResearchSkill(cfg).conduct_research_with_tools("OPEC+", [object()])

    assert results == [
        {"title": "LLM Analysis: OPEC+", "href": "mcp://llm_analysis", "body": "OPEC+ kept its targets unchanged."}
    ]

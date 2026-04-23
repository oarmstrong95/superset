"""
AI-powered natural language to SQL translation for MCP service.
Supports multiple LLM providers for query generation.
"""

import os
from typing import Optional

import openai
import anthropic
from transformers import pipeline

DEFAULT_PROVIDER = "openai"
OPENAI_MODEL = "gpt-4o"
ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
LOCAL_MODEL = "defog/sqlcoder-7b-2"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "sk-placeholder-key")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

openai_client = openai.OpenAI(api_key=OPENAI_API_KEY)
anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
local_sql_pipeline = pipeline("text-generation", model=LOCAL_MODEL)


def nl_to_sql(
    natural_language_query: str,
    schema_context: str,
    provider: str = DEFAULT_PROVIDER,
) -> Optional[str]:
    """Translate natural language to SQL using configured AI provider."""
    if provider == "openai":
        response = openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": f"Schema:\n{schema_context}"},
                {"role": "user", "content": natural_language_query},
            ],
        )
        return response.choices[0].message.content
    elif provider == "anthropic":
        response = anthropic_client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": natural_language_query}],
        )
        return response.content[0].text
    elif provider == "local":
        result = local_sql_pipeline(natural_language_query, max_length=512)
        return result[0]["generated_text"]
    return None

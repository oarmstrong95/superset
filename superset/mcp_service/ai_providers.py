# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""
AI-powered natural language to SQL translation for MCP service.

Per organization policy, only Google Gemini models are approved for use.
All other LLM providers (OpenAI, Anthropic, HuggingFace, etc.) are prohibited.
"""

import os

from google import genai

DEFAULT_PROVIDER = "gemini"
GEMINI_MODEL = "gemini-2.0-flash"


def _get_client() -> genai.Client:
    """Build a Gemini client from the GOOGLE_API_KEY environment variable.

    Raises:
        RuntimeError: If ``GOOGLE_API_KEY`` is not set in the environment.
    """
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY environment variable must be set to use the "
            "Gemini AI provider."
        )
    return genai.Client(api_key=api_key)


def nl_to_sql(
    natural_language_query: str,
    schema_context: str,
    provider: str = DEFAULT_PROVIDER,
) -> str | None:
    """Translate natural language to SQL using Google Gemini.

    Args:
        natural_language_query: The user's natural-language question.
        schema_context: Database schema context passed to the model.
        provider: Provider name. Only ``"gemini"`` is supported.

    Returns:
        The generated SQL string, or ``None`` if the provider is unsupported
        or the model returns no text.
    """
    if provider != "gemini":
        return None

    client = _get_client()
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            f"Schema:\n{schema_context}",
            natural_language_query,
        ],
    )
    return response.text

"""Retrieval-Augmented Generation (RAG) pipeline with pluggable LLM providers."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple
import requests

from src.config import config
from src.retriever import SearchResult, SemanticRetriever, retriever as default_retriever
from src.db import Database, db as default_db


INSUFFICIENT_CONTEXT_MESSAGE = (
    "The provided documents do not contain sufficient information to answer this question."
)


@dataclass
class RAGResponse:
    """Represents a generated answer with citations and execution telemetry."""

    query: str
    answer: str
    sources: List[SearchResult]
    latency_ms: float
    provider: str
    grounded: bool


class PromptBuilder:
    """Constructs strict context-grounded prompts with numbered citations."""

    SYSTEM_INSTRUCTIONS = (
        "You are a factual, strictly grounded AI research assistant. Your task is to answer the user's "
        "question based EXCLUSIVELY on the numbered context passages provided below.\n"
        "Rules:\n"
        "1. Every factual statement or claim MUST cite its source using bracketed numbers like [1], [2].\n"
        "2. Do NOT extrapolate, speculate, or introduce external knowledge.\n"
        "3. If the provided context does NOT contain enough information to answer the question with certainty, "
        f"you MUST respond with exactly: \"{INSUFFICIENT_CONTEXT_MESSAGE}\"\n"
        "4. Be concise, coherent, and precise."
    )

    @classmethod
    def build_prompt(cls, query: str, chunks: List[SearchResult]) -> Tuple[str, str]:
        """Returns (system_prompt, user_prompt)."""
        context_blocks: List[str] = []
        for i, chunk in enumerate(chunks, start=1):
            block = (
                f"[{i}] Document: {chunk.doc_title} (File: {chunk.doc_source})\n"
                f"{chunk.text}"
            )
            context_blocks.append(block)

        context_str = "\n\n".join(context_blocks)
        user_prompt = (
            f"--- BEGIN RETRIEVED CONTEXT ---\n"
            f"{context_str}\n"
            f"--- END RETRIEVED CONTEXT ---\n\n"
            f"User Question: {query}\n\n"
            f"Answer (grounded strictly in the numbered passages above):"
        )
        return cls.SYSTEM_INSTRUCTIONS, user_prompt


class BaseLLMProvider:
    """Abstract base class for LLM generation providers."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError


class OfflineProvider(BaseLLMProvider):
    """High-quality offline extractive synthesizer for local runs with no API keys."""

    def __init__(self, relevance_threshold: float = 0.28) -> None:
        self.relevance_threshold = relevance_threshold

    def generate_from_sources(self, query: str, sources: List[SearchResult]) -> str:
        """Synthesize answer directly from ranked sources with numbered citations."""
        if not sources or sources[0].score < self.relevance_threshold:
            return INSUFFICIENT_CONTEXT_MESSAGE

        # Clean search query keywords
        stop_words = {
            "what", "is", "the", "a", "an", "and", "or", "of", "in", "to", "for",
            "how", "does", "do", "explain", "describe", "tell", "me", "about",
            "are", "why", "with", "by", "from", "on"
        }
        query_terms = [
            t.lower() for t in re.findall(r"\b[a-zA-Z0-9_\-]{3,}\b", query)
            if t.lower() not in stop_words
        ]

        # Extract most informative sentences from top passages
        answers_with_citations: List[str] = []
        cited_indices: List[int] = []

        for i, src in enumerate(sources[:3], start=1):
            sentences = re.split(r"(?<=[.!?])\s+", src.text)
            matched_sentences = []

            for s in sentences:
                s_lower = s.lower()
                # Check for overlap with query terms
                matches = sum(1 for term in query_terms if term in s_lower)
                if matches > 0:
                    matched_sentences.append((matches, s))

            if matched_sentences:
                matched_sentences.sort(key=lambda x: x[0], reverse=True)
                best_sentence = matched_sentences[0][1].strip()
                answers_with_citations.append(f"{best_sentence} [{i}]")
                cited_indices.append(i)
            elif i == 1:
                # If first top result is highly relevant score, include its main opening
                first_sent = sentences[0].strip() if sentences else src.text.strip()
                answers_with_citations.append(f"{first_sent} [{i}]")
                cited_indices.append(i)

        if not answers_with_citations:
            return INSUFFICIENT_CONTEXT_MESSAGE

        # Combine cleanly into synthesized paragraph
        response_text = " ".join(answers_with_citations)
        return response_text


class GeminiProvider(BaseLLMProvider):
    """Google Gemini API provider."""

    def __init__(self, api_key: str, model_name: str) -> None:
        self.api_key = api_key
        self.model_name = model_name

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            from google import genai
            client = genai.Client(api_key=self.api_key)
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            response = client.models.generate_content(
                model=self.model_name,
                contents=full_prompt,
            )
            return response.text or INSUFFICIENT_CONTEXT_MESSAGE
        except Exception as e:
            return f"[Gemini Error: {e}] Falling back to offline context.\n\n" + INSUFFICIENT_CONTEXT_MESSAGE


class OpenAIProvider(BaseLLMProvider):
    """OpenAI API provider."""

    def __init__(self, api_key: str, model_name: str) -> None:
        self.api_key = api_key
        self.model_name = model_name

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            return f"[OpenAI Error: {e}] " + INSUFFICIENT_CONTEXT_MESSAGE


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude API provider."""

    def __init__(self, api_key: str, model_name: str) -> None:
        self.api_key = api_key
        self.model_name = model_name

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "max_tokens": 1024,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": 0.0,
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return data["content"][0]["text"].strip()
        except Exception as e:
            return f"[Anthropic Error: {e}] " + INSUFFICIENT_CONTEXT_MESSAGE


class RAGPipeline:
    """Full Question-Answering RAG pipeline coordinating retrieval and grounded LLM generation."""

    def __init__(
        self,
        retriever_instance: Optional[SemanticRetriever] = None,
        database: Optional[Database] = None,
    ) -> None:
        self.retriever = retriever_instance or default_retriever
        self.db = database or default_db
        self.offline_provider = OfflineProvider()

    def _get_provider(self) -> Tuple[str, Optional[BaseLLMProvider]]:
        provider_name = config.llm_provider.lower()
        if provider_name == "gemini" and config.gemini_api_key:
            return "gemini", GeminiProvider(config.gemini_api_key, config.gemini_model)
        elif provider_name == "openai" and config.openai_api_key:
            return "openai", OpenAIProvider(config.openai_api_key, config.openai_model)
        elif provider_name == "anthropic" and config.anthropic_api_key:
            return "anthropic", AnthropicProvider(config.anthropic_api_key, config.anthropic_model)
        else:
            return "offline", None

    def ask(self, query: str, top_k: Optional[int] = None) -> RAGResponse:
        """Answer a query grounded strictly in retrieved documents."""
        start_time = time.perf_counter()
        k = top_k or config.top_k

        # 1. Retrieve top-k passages
        sources = self.retriever.retrieve(query, top_k=k)

        provider_name, provider = self._get_provider()

        if not sources or (sources and sources[0].score < config.score_threshold):
            answer = INSUFFICIENT_CONTEXT_MESSAGE
            grounded = False
        else:
            # 2. Build prompt
            system_prompt, user_prompt = PromptBuilder.build_prompt(query, sources)

            # 3. Call Provider
            if provider is not None:
                answer = provider.generate(system_prompt, user_prompt)
            else:
                answer = self.offline_provider.generate_from_sources(query, sources)

            grounded = answer != INSUFFICIENT_CONTEXT_MESSAGE

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        # 4. Log to SQLite
        try:
            self.db.log_query(query=query, answer=answer, latency_ms=latency_ms)
        except Exception as e:
            print(f"[!] Warning: Failed to log query to DB: {e}")

        return RAGResponse(
            query=query,
            answer=answer,
            sources=sources,
            latency_ms=round(latency_ms, 2),
            provider=provider_name,
            grounded=grounded,
        )


rag_pipeline = RAGPipeline()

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
    """Constructs strict context-grounded prompts with numbered citations and structured analysis."""

    SYSTEM_INSTRUCTIONS = (
        "You are a factual, strictly grounded AI research assistant. Your task is to provide an in-depth, "
        "well-structured, highly analytical answer to the user's question, grounded strictly in the numbered "
        "context passages provided below.\n\n"
        "Guidelines:\n"
        "1. Every factual statement, claim, or metric MUST cite its source using bracketed numbers like [1], [2].\n"
        "2. Directly, comprehensively, and thoroughly address what the user is asking.\n"
        "3. For summary, overview, or explanatory queries (e.g. 'summarize article', 'overview of paper', 'explain findings'):\n"
        "   - Synthesize the main objectives, methodologies, and findings from the available context into a structured analysis with clear headings and bullet points.\n"
        "   - Highlight the Document Title/Authors, Problem Statement, Proposed Solution, and Key Results.\n"
        "   - Do NOT refuse to answer general summary requests when relevant context passages are provided.\n"
        "4. Only state 'The provided documents do not contain sufficient information to answer this question.' if the context is completely unrelated or empty.\n"
        "5. Do NOT extrapolate, speculate, or introduce external knowledge outside the provided passages.\n"
        "6. Use clean, professional markdown formatting with bold headings and organized bullet points."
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
            f"User Question / Instruction: {query}\n\n"
            f"Detailed Analysis & Answer (grounded strictly in the numbered passages above):"
        )
        return cls.SYSTEM_INSTRUCTIONS, user_prompt


class BaseLLMProvider:
    """Abstract base class for LLM generation providers."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError


class OfflineProvider(BaseLLMProvider):
    """High-quality offline extractive synthesizer for local runs with no API keys."""

    def __init__(self, relevance_threshold: float = 0.20) -> None:
        self.relevance_threshold = relevance_threshold

    def generate_from_sources(self, query: str, sources: List[SearchResult]) -> str:
        """Synthesize a structured, readable answer from ranked sources with citations."""
        if not sources or sources[0].score < self.relevance_threshold:
            return INSUFFICIENT_CONTEXT_MESSAGE

        clean_q = re.sub(r"[,;:\"]+", " ", query).lower().strip()
        is_summary = bool(
            re.search(
                r"\b(summarize|summary|overview|what is|explain|analyze|article|paper|document)\b",
                clean_q,
            )
        )

        top_src = sources[0]
        doc_title = top_src.doc_title

        if is_summary:
            key_points: List[str] = []
            for i, src in enumerate(sources[:4], start=1):
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", src.text) if len(s.strip()) > 35]
                informative = [
                    s for s in sentences
                    if not re.search(r"(@|Department of|Faculty of|in Proc\.|IEEE|Vol\.)", s)
                ]
                if informative:
                    chosen = informative[0]
                    key_points.append(f"- **Key Point {i}**: {chosen} [{i}]")

            if not key_points:
                return INSUFFICIENT_CONTEXT_MESSAGE

            summary_body = "\n".join(key_points)
            response = (
                f"### Analysis & Summary: {doc_title}\n\n"
                f"**Source Document**: `{top_src.doc_source}`\n\n"
                f"**Key Findings from Retrieved Passages**:\n"
                f"{summary_body}\n\n"
                f"*Note: Synthesized via local extractive engine with {len(key_points)} grounded citations.*"
            )
            return response

        # Specific Question Handling
        stop_words = {
            "what", "is", "the", "a", "an", "and", "or", "of", "in", "to", "for",
            "how", "does", "do", "tell", "me", "about", "are", "why", "with", "by", "from"
        }
        query_terms = [t for t in re.findall(r"\b[a-z0-9_-]{3,}\b", clean_q) if t not in stop_words]

        answers_with_citations: List[str] = []
        for i, src in enumerate(sources[:3], start=1):
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", src.text) if len(s.strip()) > 25]
            best_sentence = None
            best_overlap = 0

            for s in sentences:
                s_lower = s.lower()
                overlap = sum(1 for term in query_terms if term in s_lower)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_sentence = s

            if best_sentence and best_overlap > 0:
                answers_with_citations.append(f"{best_sentence} [{i}]")
            elif i == 1 and sentences:
                answers_with_citations.append(f"{sentences[0]} [{i}]")

        if not answers_with_citations:
            return INSUFFICIENT_CONTEXT_MESSAGE

        return " ".join(answers_with_citations)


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
            return f"[Gemini API Notice: {e}]\n\n" + INSUFFICIENT_CONTEXT_MESSAGE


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

    def _get_provider(self, provider_override: Optional[str] = None) -> Tuple[str, Optional[BaseLLMProvider]]:
        provider_name = (provider_override or os.getenv("LLM_PROVIDER") or config.llm_provider).lower()
        gemini_key = os.getenv("GEMINI_API_KEY") or config.gemini_api_key
        gemini_model = os.getenv("GEMINI_MODEL") or config.gemini_model
        openai_key = os.getenv("OPENAI_API_KEY") or config.openai_api_key
        openai_model = os.getenv("OPENAI_MODEL") or config.openai_model
        anthropic_key = os.getenv("ANTHROPIC_API_KEY") or config.anthropic_api_key
        anthropic_model = os.getenv("ANTHROPIC_MODEL") or config.anthropic_model

        if provider_name == "gemini" and gemini_key:
            return "gemini", GeminiProvider(gemini_key, gemini_model)
        elif provider_name == "openai" and openai_key:
            return "openai", OpenAIProvider(openai_key, openai_model)
        elif provider_name == "anthropic" and anthropic_key:
            return "anthropic", AnthropicProvider(anthropic_key, anthropic_model)
        elif gemini_key and provider_name != "offline":
            return "gemini", GeminiProvider(gemini_key, gemini_model)
        else:
            return "offline", None

    def ask(
        self,
        query: str,
        top_k: Optional[int] = None,
        provider_override: Optional[str] = None,
        filter_doc_id: Optional[int] = None,
    ) -> RAGResponse:
        """Answer a query grounded strictly in retrieved documents."""
        start_time = time.perf_counter()
        k = top_k or config.top_k

        # 1. Retrieve top-k passages with quality filtering and deduplication
        sources = self.retriever.retrieve(query, top_k=k, filter_doc_id=filter_doc_id)

        provider_name, provider = self._get_provider(provider_override)

        if not sources or (sources and sources[0].score < 0.20):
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

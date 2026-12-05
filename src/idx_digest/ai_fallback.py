from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any, Callable

import httpx

from .cloudflare_summarizer import CLOUDFLARE_PROVIDER, CloudflareWorkersAISummarizer
from .config import Settings
from .gemini_summarizer import GeminiRateLimitError, GeminiSummarizer
from .observability import RunObserver
from .provider_gate import ProviderLease
from .summarizer import OpenRouterSummarizer
from .summary_schemas import SummaryError

_LOGGER = logging.getLogger(__name__)
_RETRYABLE_GEMINI_STATUS_RE = re.compile(r"Gemini request failed \((\d{3})\):")
_PRIMARY_TRANSIENT_RETRY_DELAY_SECONDS = 1.0


class RetryableAIProviderError(ValueError):
    """Typed primary-provider failure that is safe to route to a fallback."""

    retryable_provider_failure = True

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def is_retryable_provider_failure(error: BaseException) -> bool:
    if bool(getattr(error, "retryable_provider_failure", False)):
        return True
    status_code = getattr(error, "status_code", None)
    if status_code == 429 or status_code == 408:
        return True
    return isinstance(status_code, int) and status_code >= 500


class FallbackAwareGeminiSummarizer(GeminiSummarizer):
    """Gemini adapter that types transport/provider outages without reclassifying quality errors."""

    def _completion_once(
        self,
        user_prompt: str,
        *,
        schema_name: str,
        schema: dict[str, Any],
        max_tokens: int,
        stream: bool | None = None,
        audit_context: dict[str, Any] | None = None,
        attempt: int = 1,
    ) -> dict[str, Any]:
        """Release a primary Gemini slot before a typed fallback failure escapes.

        FallbackAwareGeminiSummarizer converts transport errors into
        RetryableAIProviderError so the outer sticky fallback can switch providers.
        That ValueError is raised after the base completion path acquired a provider
        lease, but it intentionally bypasses the generic structured-output retry
        handling. Release the slot here so multi-chunk documents cannot strand every
        Gemini slot while the outer fallback waits for all chunk futures to finish.
        """

        try:
            return super()._completion_once(
                user_prompt,
                schema_name=schema_name,
                schema=schema,
                max_tokens=max_tokens,
                stream=stream,
                audit_context=audit_context,
                attempt=attempt,
            )
        except RetryableAIProviderError as exc:
            metrics = self.provider_gate.metrics
            current_limit = int(
                metrics.get("current_limit")
                or metrics.get("configured_max")
                or self.settings.llm_concurrency
                or 1
            )
            self.provider_gate.record_failure(
                ProviderLease(
                    waited_seconds=0.0,
                    limit_at_acquire=max(1, current_limit),
                    request_class="priority",
                ),
                status_code=exc.status_code,
                transient=True,
                error=str(exc),
            )
            raise

    def _wait_before_transient_retry(self, error: BaseException) -> None:
        """Back off once while preserving the scheduled-run AI deadline."""

        remaining = self._remaining_run_seconds()
        delay = _PRIMARY_TRANSIENT_RETRY_DELAY_SECONDS
        if remaining is not None:
            delay = min(delay, max(0.0, remaining / 2.0))

        _LOGGER.warning(
            "Transient Gemini provider failure; retrying primary once before fallback (%s: %s)",
            type(error).__name__,
            str(error)[:500],
        )
        if self.observer:
            self.observer.event(
                "llm",
                "Gemini transient failure; retrying primary once before fallback",
                level="WARNING",
                always=True,
                provider="google-gemini",
                model=getattr(self, "api_model", None),
                error_type=type(error).__name__,
                error=str(error)[:500],
            )
        if delay > 0:
            time.sleep(delay)
        self._remaining_run_seconds()

    def _request_non_streaming(self, payload: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        for attempt in range(2):
            try:
                return super()._request_non_streaming(payload)
            except GeminiRateLimitError:
                # The base Gemini adapter already performs its provider-directed
                # cooldown retry. Do not add another request before falling back.
                raise
            except httpx.HTTPError as exc:
                if attempt == 0:
                    self._wait_before_transient_retry(exc)
                    continue
                raise RetryableAIProviderError(
                    f"Gemini network failure after one retry: {exc}"
                ) from exc
            except SummaryError as exc:
                match = _RETRYABLE_GEMINI_STATUS_RE.search(str(exc))
                if not match:
                    raise
                status_code = int(match.group(1))
                if status_code != 408 and status_code < 500:
                    raise
                if attempt == 0:
                    self._wait_before_transient_retry(exc)
                    continue
                raise RetryableAIProviderError(
                    str(exc), status_code=status_code
                ) from exc

        raise AssertionError("unreachable Gemini transient retry state")


SummarizerFactory = Callable[..., Any]


class GeminiCloudflareFallbackSummarizer:
    """Sticky Gemini-primary fallback to Cloudflare Workers AI.

    Only typed provider/network/rate-limit failures activate fallback. Structured
    output validation, malformed JSON, and other quality failures remain on the
    primary path and propagate normally instead of silently changing providers.
    Once activated, Workers AI remains active for the rest of this summarizer
    instance so a run does not repeatedly hammer a provider that is already down.
    """

    def __init__(
        self,
        settings: Settings,
        observer: RunObserver | None = None,
        *,
        primary_factory: SummarizerFactory = FallbackAwareGeminiSummarizer,
        fallback_factory: SummarizerFactory = CloudflareWorkersAISummarizer,
    ) -> None:
        # resolve_ai_provider supplies an isolated runtime copy. Updating the
        # legacy provenance fields on that copy is therefore safe and lets the
        # existing SourceIngestionRunner commit the provider/model that actually
        # produced the final validated analysis without mutating user settings.
        self.settings = settings
        self.observer = observer
        self.primary = primary_factory(settings, observer=observer)
        self.fallback = fallback_factory(settings, observer=observer)
        self._fallback_lock = threading.RLock()
        self._fallback_active = False
        self._fallback_count = 0
        self._fallback_reason: str | None = None

        for attribute in (
            "document_prompt_version",
            "public_expose_document_prompt_version",
            "announcement_prompt_version",
            "company_prompt_version",
        ):
            if hasattr(self.primary, attribute):
                setattr(self, attribute, getattr(self.primary, attribute))

    @property
    def fallback_used(self) -> bool:
        with self._fallback_lock:
            return self._fallback_active

    @property
    def fallback_count(self) -> int:
        with self._fallback_lock:
            return self._fallback_count

    @property
    def fallback_reason(self) -> str | None:
        with self._fallback_lock:
            return self._fallback_reason

    @property
    def effective_provider(self) -> str:
        return CLOUDFLARE_PROVIDER if self.fallback_used else "google-gemini"

    @property
    def effective_model(self) -> str:
        target = self.fallback if self.fallback_used else self.primary
        return str(getattr(target, "api_model", ""))

    @property
    def provider_metrics(self) -> dict[str, Any]:
        return {
            "fallback_used": self.fallback_used,
            "fallback_count": self.fallback_count,
            "fallback_reason": self.fallback_reason,
            "primary": getattr(self.primary, "provider_metrics", {}),
            "fallback": getattr(self.fallback, "provider_metrics", {}),
        }

    def _activate_fallback(self, error: BaseException) -> None:
        with self._fallback_lock:
            if self._fallback_active:
                return
            self._fallback_active = True
            self._fallback_count += 1
            self._fallback_reason = f"{type(error).__name__}: {error}"
            # The Settings object here is the runtime copy owned by
            # AIProviderRuntime. SourceIngestionRunner still reads these legacy
            # fields when building the commit request, so switch them atomically
            # together with the sticky provider state.
            self.settings.openrouter_provider = CLOUDFLARE_PROVIDER
            self.settings.openrouter_model = str(getattr(self.fallback, "api_model", ""))

        _LOGGER.warning(
            "AI provider fallback activated: google-gemini/%s -> %s/%s (%s: %s)",
            getattr(self.primary, "api_model", "unknown"),
            CLOUDFLARE_PROVIDER,
            getattr(self.fallback, "api_model", "unknown"),
            type(error).__name__,
            str(error)[:500],
        )
        if self.observer:
            self.observer.event(
                "llm",
                "AI provider fallback activated",
                level="WARNING",
                always=True,
                primary_provider="google-gemini",
                primary_model=getattr(self.primary, "api_model", None),
                fallback_provider=CLOUDFLARE_PROVIDER,
                fallback_model=getattr(self.fallback, "api_model", None),
                error_type=type(error).__name__,
                error=str(error)[:500],
            )

    def _call(self, method_name: str, /, *args: Any, **kwargs: Any) -> Any:
        with self._fallback_lock:
            use_fallback = self._fallback_active
        if use_fallback:
            return getattr(self.fallback, method_name)(*args, **kwargs)

        try:
            return getattr(self.primary, method_name)(*args, **kwargs)
        except Exception as exc:
            if not is_retryable_provider_failure(exc):
                raise
            self._activate_fallback(exc)
            return getattr(self.fallback, method_name)(*args, **kwargs)

    def summarize_document(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._call("summarize_document", *args, **kwargs)

    def summarize_announcement(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._call("summarize_announcement", *args, **kwargs)

    def summarize_routine_announcement(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._call("summarize_routine_announcement", *args, **kwargs)

    def summarize_company_window(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._call("summarize_company_window", *args, **kwargs)

    @staticmethod
    def is_valid_document_summary(payload: dict[str, Any] | None) -> bool:
        return GeminiSummarizer.is_valid_document_summary(payload)

    @staticmethod
    def is_valid_announcement_summary(payload: dict[str, Any] | None) -> bool:
        return GeminiSummarizer.is_valid_announcement_summary(payload)

    @staticmethod
    def is_valid_company_summary(payload: dict[str, Any] | None) -> bool:
        return GeminiSummarizer.is_valid_company_summary(payload)

    def close(self) -> None:
        primary_error: Exception | None = None
        try:
            self.primary.close()
        except Exception as exc:  # pragma: no cover - defensive cleanup
            primary_error = exc
        try:
            self.fallback.close()
        except Exception:
            if primary_error is None:
                raise
        if primary_error is not None:
            raise primary_error


APPSHEETROUTER_PROVIDER = "appsheetrouter"


def should_advance_chain(error: BaseException) -> bool:
    """Chain-specific gate: only transient failures advance.

    A 4xx other than 408/429 is fatal even when an error object sets the generic
    retryable flag, because a bad key or malformed payload does not heal by
    switching models. Quality failures (schema/malformed JSON) never advance.
    """
    status_code = getattr(error, "status_code", None)
    if isinstance(status_code, int):
        if status_code == 429 or status_code == 408:
            return True
        if 400 <= status_code < 500:
            return False
        if status_code >= 500:
            return True
    if isinstance(error, (SummaryError, json.JSONDecodeError)):
        return False
    if isinstance(error, (httpx.TimeoutException, httpx.TransportError, TimeoutError, ConnectionError)):
        return True
    return is_retryable_provider_failure(error)


class FallbackChainSummarizer:
    """Sticky primary + N-fallback model chain over one OpenAI-compatible host.

    Mirrors GeminiCloudflareFallbackSummarizer semantics for the appsheetrouter
    backend: only transient provider failures (429, 408, 5xx, timeout, connection
    error) advance the chain. Structured-output validation and malformed JSON stay
    on the active model because a quality failure is not healed by switching
    models. Once the chain advances it stays on that model for the rest of this
    summarizer instance so a run does not repeatedly hammer a dead upstream.
    """

    def __init__(
        self,
        settings: Settings,
        observer: RunObserver | None = None,
        *,
        models: list[str] | None = None,
        primary_factory: SummarizerFactory | None = None,
        fallback_factory: SummarizerFactory | None = None,
    ) -> None:
        chain_models = list(models) if models else _chain_models_from_settings(settings)
        if not chain_models:
            raise ValueError("FallbackChainSummarizer requires at least one model")
        factory = primary_factory or fallback_factory or OpenRouterSummarizer
        self.settings = settings
        self.observer = observer
        self.models = chain_models
        self._chain = [
            factory(_settings_for_model(settings, model), observer=observer)
            for model in self.models
        ]
        self._chain_lock = threading.RLock()
        self._chain_index = 0
        self._fallback_count = 0
        self._fallback_reason: str | None = None
        self._tried_models: list[str] = [self.models[0]]

        for attribute in (
            "document_prompt_version",
            "public_expose_document_prompt_version",
            "announcement_prompt_version",
            "company_prompt_version",
        ):
            if hasattr(self._chain[0], attribute):
                setattr(self, attribute, getattr(self._chain[0], attribute))

    @property
    def fallback_used(self) -> bool:
        with self._chain_lock:
            return self._chain_index > 0

    @property
    def fallback_count(self) -> int:
        with self._chain_lock:
            return self._fallback_count

    @property
    def fallback_reason(self) -> str | None:
        with self._chain_lock:
            return self._fallback_reason

    @property
    def effective_provider(self) -> str:
        return APPSHEETROUTER_PROVIDER

    @property
    def effective_model(self) -> str:
        return self.models[self._chain_index]

    @property
    def provider_metrics(self) -> dict[str, Any]:
        with self._chain_lock:
            return {
                "fallback_used": self.fallback_used,
                "fallback_count": self._fallback_count,
                "fallback_reason": self._fallback_reason,
                "chain_models": list(self.models),
                "chain_index": self._chain_index,
                "tried_models": list(self._tried_models),
                "active": getattr(self._chain[self._chain_index], "provider_metrics", {}),
            }

    def _advance_chain(self, error: BaseException) -> None:
        with self._chain_lock:
            if self._chain_index >= len(self._chain) - 1:
                return
            previous = self.models[self._chain_index]
            self._chain_index += 1
            self._fallback_count += 1
            self._fallback_reason = f"{type(error).__name__}: {error}"
            self._tried_models.append(self.models[self._chain_index])
            # The Settings object here is the runtime copy owned by
            # AIProviderRuntime. SourceIngestionRunner still reads these legacy
            # fields when building the commit request, so switch them atomically
            # together with the sticky chain state.
            self.settings.openrouter_model = self.models[self._chain_index]

        _LOGGER.warning(
            "AI fallback chain advanced: %s -> %s (%s: %s)",
            previous,
            self.models[self._chain_index],
            type(error).__name__,
            str(error)[:500],
        )
        if self.observer:
            self.observer.event(
                "llm",
                "AI fallback chain advanced",
                level="WARNING",
                always=True,
                previous_model=previous,
                active_model=self.models[self._chain_index],
                chain_index=self._chain_index,
                error_type=type(error).__name__,
                error=str(error)[:500],
            )

    def _call(self, method_name: str, /, *args: Any, **kwargs: Any) -> Any:
        while True:
            with self._chain_lock:
                index = self._chain_index
                exhausted = index >= len(self._chain) - 1
            try:
                return getattr(self._chain[index], method_name)(*args, **kwargs)
            except Exception as exc:
                if exhausted or not should_advance_chain(exc):
                    raise
                self._advance_chain(exc)

    def summarize_document(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._call("summarize_document", *args, **kwargs)

    def summarize_announcement(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._call("summarize_announcement", *args, **kwargs)

    def summarize_routine_announcement(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._call("summarize_routine_announcement", *args, **kwargs)

    def summarize_company_window(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._call("summarize_company_window", *args, **kwargs)

    @staticmethod
    def is_valid_document_summary(payload: dict[str, Any] | None) -> bool:
        return OpenRouterSummarizer.is_valid_document_summary(payload)

    @staticmethod
    def is_valid_announcement_summary(payload: dict[str, Any] | None) -> bool:
        return OpenRouterSummarizer.is_valid_announcement_summary(payload)

    @staticmethod
    def is_valid_company_summary(payload: dict[str, Any] | None) -> bool:
        return OpenRouterSummarizer.is_valid_company_summary(payload)

    def close(self) -> None:
        first_error: Exception | None = None
        for provider in self._chain:
            try:
                provider.close()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error


def _settings_for_model(settings: Settings, model: str) -> Settings:
    """Runtime settings copy pinning one chain model for a chain member."""
    return settings.model_copy(update={"openrouter_model": model})


def _chain_models_from_settings(settings: Settings) -> list[str]:
    """Primary plus configured fallbacks; the primary is never repeated."""
    primary = settings.openrouter_model.strip()
    return [primary] + [
        item for item in settings.ai_fallback_models_list if item and item != primary
    ]

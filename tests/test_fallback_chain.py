from __future__ import annotations

import pytest

from idx_digest.ai_fallback import (
    APPSHEETROUTER_PROVIDER,
    FallbackChainSummarizer,
    RetryableAIProviderError,
    should_advance_chain,
)
from idx_digest.ai_provider import ai_provider_issues, resolve_ai_provider
from idx_digest.config import Settings
from idx_digest.summarizer import OpenRouterSummarizer
from idx_digest.summary_schemas import SummaryError


def _settings(tmp_path=None, **overrides) -> Settings:
    data_dir = (tmp_path / "data") if tmp_path is not None else "./data-test-fallback-chain"
    base = {
        "_env_file": None,
        "data_dir": data_dir,
        "ai_provider": "openrouter",
        "openrouter_api_key": "router-test-key",
        "openrouter_base_url": "https://router.example/v1",
        "openrouter_model": "claude-opus-4-8",
        "openrouter_provider": "appsheetrouter",
        "ai_fallback_models": "gpt-6-luna,hy4-flash",
        "llm_concurrency": 1,
    }
    base.update(overrides)
    return Settings(**base)


class _StubProvider:
    def __init__(self, settings, observer=None, *, result=None, error=None, model="stub"):
        self.settings = settings
        self.observer = observer
        self.result = result
        self.error = error
        self.api_model = model
        self.model = f"{model}@appsheetrouter"
        self.calls: list[str] = []
        self.closed = False
        self.provider_metrics = {}

    def _run(self, method: str):
        self.calls.append(method)
        if self.error is not None:
            raise self.error
        return self.result

    def summarize_document(self, **_kwargs):
        return self._run("document")

    def summarize_announcement(self, **_kwargs):
        return self._run("announcement")

    def summarize_routine_announcement(self, **_kwargs):
        return self._run("routine")

    def summarize_company_window(self, **_kwargs):
        return self._run("company")

    def close(self):
        self.closed = True


class _FatalStatusError(RetryableAIProviderError):
    """Mistyped 4xx that must still be treated as fatal by the chain."""

    retryable_provider_failure = True


def _wrap_status(status: int) -> Exception:
    if status in (400, 401, 403, 404):
        return _FatalStatusError(f"http {status}", status_code=status)
    return RetryableAIProviderError(f"http {status}", status_code=status)


def _factory_holder():
    created: list[_StubProvider] = []

    def factory(runtime_settings, observer=None, **_kwargs):
        provider = _StubProvider(
            runtime_settings,
            observer,
            result={"ok": True, "model": runtime_settings.openrouter_model},
            model=runtime_settings.openrouter_model,
        )
        created.append(provider)
        return provider

    return factory, created


def test_chain_moves_on_429_and_succeeds_on_second_model(tmp_path) -> None:
    factory, created = _factory_holder()
    errors = {"claude-opus-4-8": RetryableAIProviderError("rate limited", status_code=429)}

    class Chain(_StubProvider):
        def _run(self, method):
            self.calls.append(method)
            error = errors.get(self.api_model)
            if error is not None:
                raise error
            return self.result

    def injecting_factory(runtime_settings, observer=None, **_kwargs):
        provider = Chain(
            runtime_settings, observer,
            result={"ok": True, "model": runtime_settings.openrouter_model},
            model=runtime_settings.openrouter_model,
        )
        created.append(provider)
        return provider

    summarizer = FallbackChainSummarizer(
        _settings(tmp_path), models=["claude-opus-4-8", "gpt-6-luna"],
        primary_factory=injecting_factory,
    )

    result = summarizer.summarize_document()

    assert result == {"ok": True, "model": "gpt-6-luna"}
    assert created[0].calls == ["document"]
    assert created[1].calls == ["document"]
    assert summarizer.fallback_used is True
    assert summarizer.fallback_count == 1
    assert summarizer.effective_provider == APPSHEETROUTER_PROVIDER
    assert summarizer.effective_model == "gpt-6-luna"
    summarizer.close()


def test_chain_does_not_move_on_4xx_fatal(tmp_path) -> None:
    created: list[_StubProvider] = []
    settings = _settings(tmp_path)

    class Primary(_StubProvider):
        def _run(self, method):
            self.calls.append(method)
            raise _wrap_status(400)

    def primary_factory(runtime_settings, observer=None, **_kwargs):
        provider = Primary(runtime_settings, observer, model="claude-opus-4-8")
        created.append(provider)
        return provider

    summarizer = FallbackChainSummarizer(
        settings, models=["claude-opus-4-8", "gpt-6-luna"], primary_factory=primary_factory,
    )

    with pytest.raises(_FatalStatusError, match="http 400"):
        summarizer.summarize_document()

    assert summarizer.fallback_used is False
    assert summarizer.fallback_count == 0
    assert summarizer.effective_model == "claude-opus-4-8"
    summarizer.close()


def test_chain_does_not_move_on_401(tmp_path) -> None:
    created: list[_StubProvider] = []
    settings = _settings(tmp_path)

    class Primary(_StubProvider):
        def _run(self, method):
            self.calls.append(method)
            raise _wrap_status(401)

    def primary_factory(runtime_settings, observer=None, **_kwargs):
        provider = Primary(runtime_settings, observer, model="claude-opus-4-8")
        created.append(provider)
        return provider

    summarizer = FallbackChainSummarizer(
        settings, models=["claude-opus-4-8", "gpt-6-luna"], primary_factory=primary_factory,
    )

    with pytest.raises(_FatalStatusError, match="http 401"):
        summarizer.summarize_announcement()

    assert summarizer.fallback_used is False
    summarizer.close()


def test_chain_raises_last_error_when_all_models_rate_limited(tmp_path) -> None:
    created: list[_StubProvider] = []
    settings = _settings(tmp_path)

    class Always429(_StubProvider):
        def _run(self, method):
            self.calls.append(method)
            raise RetryableAIProviderError("rate limited", status_code=429)

    def factory(runtime_settings, observer=None, **_kwargs):
        provider = Always429(runtime_settings, observer, model=runtime_settings.openrouter_model)
        created.append(provider)
        return provider

    summarizer = FallbackChainSummarizer(
        settings,
        models=["claude-opus-4-8", "gpt-6-luna", "hy4-flash"],
        primary_factory=factory,
    )

    with pytest.raises(RetryableAIProviderError, match="rate limited"):
        summarizer.summarize_document()

    assert len(created) == 3
    assert [provider.calls for provider in created] == [["document"], ["document"], ["document"]]
    assert summarizer.fallback_count == 2
    assert summarizer.effective_model == "hy4-flash"
    summarizer.close()


def test_chain_is_sticky_after_first_fallback(tmp_path) -> None:
    created: list[_StubProvider] = []
    settings = _settings(tmp_path)
    fail_first = {"count": 0}

    class FlakyPrimary(_StubProvider):
        def _run(self, method):
            self.calls.append(method)
            fail_first["count"] += 1
            if self.api_model == "claude-opus-4-8":
                raise RetryableAIProviderError("rate limited", status_code=429)
            return self.result

    def factory(runtime_settings, observer=None, **_kwargs):
        provider = FlakyPrimary(
            runtime_settings, observer,
            result={"ok": True, "model": runtime_settings.openrouter_model},
            model=runtime_settings.openrouter_model,
        )
        created.append(provider)
        return provider

    summarizer = FallbackChainSummarizer(
        settings, models=["claude-opus-4-8", "gpt-6-luna"], primary_factory=factory,
    )

    first = summarizer.summarize_document()
    second = summarizer.summarize_announcement()

    assert first["model"] == "gpt-6-luna"
    assert second["model"] == "gpt-6-luna"
    assert created[0].calls == ["document"]
    assert created[1].calls == ["document", "announcement"]
    assert summarizer.fallback_count == 1
    summarizer.close()


def test_quality_failure_does_not_advance_chain(tmp_path) -> None:
    created: list[_StubProvider] = []
    settings = _settings(tmp_path)

    class Quality(_StubProvider):
        def _run(self, method):
            self.calls.append(method)
            raise SummaryError("structured output failed local schema validation")

    def factory(runtime_settings, observer=None, **_kwargs):
        provider = Quality(runtime_settings, observer, model=runtime_settings.openrouter_model)
        created.append(provider)
        return provider

    summarizer = FallbackChainSummarizer(
        settings, models=["claude-opus-4-8", "gpt-6-luna"], primary_factory=factory,
    )

    with pytest.raises(SummaryError, match="schema validation"):
        summarizer.summarize_document()

    assert summarizer.fallback_used is False
    summarizer.close()


def test_provider_metrics_expose_chain_state(tmp_path) -> None:
    created: list[_StubProvider] = []
    settings = _settings(tmp_path)

    class FlakyPrimary(_StubProvider):
        def _run(self, method):
            self.calls.append(method)
            if self.api_model == "claude-opus-4-8":
                raise RetryableAIProviderError("timeout", status_code=408)
            return self.result

    def factory(runtime_settings, observer=None, **_kwargs):
        provider = FlakyPrimary(
            runtime_settings, observer,
            result={"ok": True, "model": runtime_settings.openrouter_model},
            model=runtime_settings.openrouter_model,
        )
        created.append(provider)
        return provider

    summarizer = FallbackChainSummarizer(
        settings,
        models=["claude-opus-4-8", "gpt-6-luna", "hy4-flash"],
        primary_factory=factory,
    )
    summarizer.summarize_document()

    metrics = summarizer.provider_metrics
    assert metrics["fallback_used"] is True
    assert metrics["fallback_count"] == 1
    assert "408" in metrics["fallback_reason"] or "timeout" in metrics["fallback_reason"]
    assert metrics["chain_models"] == ["claude-opus-4-8", "gpt-6-luna", "hy4-flash"]
    assert metrics["chain_index"] == 1
    assert metrics["tried_models"] == ["claude-opus-4-8", "gpt-6-luna"]
    summarizer.close()


def test_should_advance_chain_classification() -> None:
    assert should_advance_chain(RetryableAIProviderError("x", status_code=429))
    assert should_advance_chain(RetryableAIProviderError("x", status_code=408))
    assert should_advance_chain(RetryableAIProviderError("x", status_code=503))
    assert not should_advance_chain(RetryableAIProviderError("x", status_code=400))
    assert not should_advance_chain(RetryableAIProviderError("x", status_code=401))
    assert not should_advance_chain(RetryableAIProviderError("x", status_code=403))
    assert not should_advance_chain(RetryableAIProviderError("x", status_code=404))
    assert not should_advance_chain(SummaryError("quality"))
    # Non-status errors (timeouts, connection errors) advance the chain.
    assert should_advance_chain(TimeoutError("connection timed out"))


def test_config_rejects_primary_repeated_in_chain(tmp_path) -> None:
    settings = _settings(tmp_path, ai_fallback_models="claude-opus-4-8,gpt-6-luna")
    assert ai_provider_issues(settings, context="test") == [
        "AI_FALLBACK_MODELS must not repeat the primary model (claude-opus-4-8) for test"
    ]


def test_empty_chain_keeps_legacy_single_model_behavior(tmp_path) -> None:
    settings = _settings(tmp_path, ai_fallback_models="")
    assert ai_provider_issues(settings, context="test") == []
    runtime = resolve_ai_provider(settings)
    assert runtime.summarizer_factory is OpenRouterSummarizer
    assert runtime.fallback_models is None


def test_resolve_openrouter_returns_chain_factory_when_configured(tmp_path) -> None:
    settings = _settings(tmp_path)
    runtime = resolve_ai_provider(settings)
    assert runtime.summarizer_factory is FallbackChainSummarizer
    assert runtime.fallback_models == ["gpt-6-luna", "hy4-flash"]
    summarizer = runtime.summarizer_factory(runtime.settings)
    assert isinstance(summarizer, FallbackChainSummarizer)
    assert summarizer.models == ["claude-opus-4-8", "gpt-6-luna", "hy4-flash"]
    summarizer.close()


def test_each_chain_member_gets_isolated_settings_copy(tmp_path) -> None:
    settings = _settings(tmp_path)
    created_settings: list[Settings] = []

    def recording_factory(runtime_settings, observer=None, **_kwargs):
        created_settings.append(runtime_settings)
        return _StubProvider(
            runtime_settings, observer,
            result={"ok": True, "model": runtime_settings.openrouter_model},
            model=runtime_settings.openrouter_model,
        )

    summarizer = FallbackChainSummarizer(
        settings, models=["claude-opus-4-8", "gpt-6-luna"], primary_factory=recording_factory,
    )

    # Distinct objects, distinct primary model values.
    assert created_settings[0] is not created_settings[1]
    assert created_settings[0].openrouter_model == "claude-opus-4-8"
    assert created_settings[1].openrouter_model == "gpt-6-luna"

    # Mutating one member's copy must not leak into the other member's copy.
    created_settings[0].openrouter_model = "mutated"
    assert created_settings[1].openrouter_model == "gpt-6-luna"
    summarizer.close()

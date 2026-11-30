"""Provider wiring tests (offline; no real models or API credentials)."""
from unittest.mock import Mock

from scripts import ask


def test_groq_provider_selects_cloud_generator(monkeypatch):
    import guardrails.cloud_generation as cloud
    import retrieval.fast_pubmedbert as pubmedbert

    r = object()
    g = object()
    retriever = Mock(return_value=r)
    generator = Mock(return_value=g)
    bot = Mock(return_value=object())
    monkeypatch.setattr(pubmedbert, "FastPubMedBERTRetriever", retriever)
    monkeypatch.setattr(cloud, "GroqGenerator", generator)
    monkeypatch.setattr(ask.GuardedChatbot, "from_config", bot)

    result = ask.build_chatbot(provider="groq", timeout=80)
    assert result is bot.return_value
    retriever.assert_called_once_with()
    generator.assert_called_once_with(model="openai/gpt-oss-120b", timeout=80)
    bot.assert_called_once_with(retriever=r, generator=g)


def test_custom_cloud_model_can_be_selected(monkeypatch):
    import guardrails.cloud_generation as cloud
    import retrieval.fast_pubmedbert as pubmedbert

    generator = Mock(return_value=object())
    monkeypatch.setattr(pubmedbert, "FastPubMedBERTRetriever", Mock(return_value=object()))
    monkeypatch.setattr(cloud, "GroqGenerator", generator)
    monkeypatch.setattr(ask.GuardedChatbot, "from_config", Mock(return_value=object()))
    ask.build_chatbot(provider="groq", model="openai/gpt-oss-20b")
    generator.assert_called_once_with(model="openai/gpt-oss-20b", timeout=600.0)


def test_original_local_provider_still_available(monkeypatch):
    import guardrails.generation as generation
    import retrieval.fast_pubmedbert as pubmedbert

    generator = Mock(return_value=object())
    monkeypatch.setattr(pubmedbert, "FastPubMedBERTRetriever", Mock(return_value=object()))
    monkeypatch.setattr(generation, "OllamaGenerator", generator)
    monkeypatch.setattr(ask.GuardedChatbot, "from_config", Mock(return_value=object()))
    ask.build_chatbot(provider="ollama", model="qwen-test", timeout=123)
    generator.assert_called_once_with(model="qwen-test", timeout=123)


def test_baseline_still_uses_default_pipeline(monkeypatch):
    original = Mock(return_value=object())
    monkeypatch.setattr(ask.GuardedChatbot, "from_config", original)
    ask.build_chatbot(provider="groq", baseline=True)
    original.assert_called_once_with()

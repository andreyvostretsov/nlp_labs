# -*- coding: utf-8 -*-
"""Нешаблонный генератор: кандидаты, ранжирование, детерминизм, сохранение."""

from __future__ import annotations

from pathlib import Path

import pytest

from lab_6.src.generators import SOCIAL_INTENTS, SemanticResponder
from lab_6.src.knowledge import KnowledgeBase

DATA = Path(__file__).resolve().parents[1] / "data"


def test_response_is_grounded_in_corpus(chatbot):
    response = chatbot.responder.respond("что такое snr", intent="metric")
    assert "snr" in response.text.lower()
    assert response.mode in {"retrieval", "fusion", "lstm", "seq2seq"}
    assert response.sources
    assert 0.0 <= response.score <= 1.0


def test_generator_has_no_templates(chatbot):
    responder = chatbot.responder
    assert not hasattr(responder, "templates")
    for query, intent in [("как убрать шум", "denoising"), ("что такое nrms", "metric")]:
        response = responder.respond(query, intent=intent)
        assert response.mode != "template"
        assert "{" not in response.text and "}" not in response.text


def test_candidates_include_several_modes(chatbot):
    candidates = chatbot.responder.candidates("как убрать случайный шум", "denoising")
    modes = {candidate.mode for candidate in candidates}
    assert "retrieval" in modes
    assert len(candidates) >= 2


def test_lstm_generation_is_deterministic(chatbot):
    first = chatbot.responder.generate_lstm("f-x деконволюция", "denoising")
    second = chatbot.responder.generate_lstm("f-x деконволюция", "denoising")
    assert first == second
    assert first


def test_seq2seq_generation_is_deterministic(chatbot):
    first = chatbot.responder.generate_seq2seq("что такое snr")
    second = chatbot.responder.generate_seq2seq("что такое snr")
    assert first == second
    assert len(first.split()) >= 3


def test_social_intent_uses_retrieval_pool(chatbot):
    response = chatbot.responder.respond("привет", intent="greeting")
    assert response.mode == "retrieval"
    assert response.sources == ["social"]
    assert response.text


def test_perplexity_is_positive(chatbot):
    value = chatbot.responder.perplexity("Случайный шум распределён по всей записи.", "denoising")
    assert value > 0.0


def test_empty_corpus_is_rejected():
    with pytest.raises(ValueError):
        SemanticResponder(KnowledgeBase()).fit(lm_epochs=1, seq_epochs=1)


def test_save_load_roundtrip(tmp_path, kb):
    responder = SemanticResponder(kb, seed=7).fit(lm_epochs=3, seq_epochs=3)
    path = responder.save(tmp_path / "responder.pt")
    restored = SemanticResponder.load(path, kb)
    assert restored.generate_lstm("mssa", "interpolation") == responder.generate_lstm("mssa", "interpolation")
    assert restored.metrics["seed"] == 7


def test_social_intents_set_is_stable():
    assert "greeting" in SOCIAL_INTENTS
    assert "denoising" not in SOCIAL_INTENTS

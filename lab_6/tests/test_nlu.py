# -*- coding: utf-8 -*-
"""Классификация интентов, слоты и персистенция ансамбля."""

from __future__ import annotations

from pathlib import Path

import pytest

from lab_6.src.nlu import IntentEnsemble, SlotExtractor, load_dialogues

DATA = Path(__file__).resolve().parents[1] / "data"


def test_slot_extractor_reads_method_task_and_metric():
    extractor = SlotExtractor()
    slots = extractor.extract("Каким методом убрать шум и посчитать SNR?")
    assert slots["task"] == "denoising"
    assert slots["metric"] == "snr"
    slots = extractor.extract("POCS с Radon для узких пропусков")
    assert slots["method"] == "pocs"
    assert slots["gap"] == "narrow"


def test_slot_extractor_returns_empty_for_smalltalk():
    assert SlotExtractor().extract("спасибо, до свидания") == {}


def test_ensemble_accuracy_on_holdout(chatbot):
    texts, labels, _ = load_dialogues(DATA / "dialogues_test.jsonl")
    result = chatbot.nlu.evaluate(texts, labels)
    assert result["n"] == len(texts)
    assert result["accuracy"]["ensemble"] >= 0.78
    assert result["accuracy"]["nb"] >= 0.70


def test_prediction_has_intent_and_slots(chatbot):
    prediction = chatbot.nlu.predict("как восстановить пропущенные трассы")
    assert prediction.intent == "interpolation"
    assert prediction.slots.get("task") == "interpolation"
    assert 0.0 <= prediction.confidence <= 1.0
    assert len(prediction.scores) == 13


def test_social_intents_are_recognised(chatbot):
    assert chatbot.nlu.predict("здравствуйте").intent == "greeting"
    assert chatbot.nlu.predict("спасибо большое").intent == "thanks"
    assert chatbot.nlu.predict("пока").intent == "goodbye"


def test_single_analyzer_prediction(chatbot):
    prediction = chatbot.nlu.predict("что такое snr", analyzer="nb")
    assert prediction.analyzer == "nb"
    assert prediction.intent == "metric"


def test_unknown_analyzer_raises(chatbot):
    with pytest.raises(ValueError):
        chatbot.nlu.predict("привет", analyzer="missing")


def test_ensemble_save_and_load(tmp_path):
    texts, labels, _ = load_dialogues(DATA / "dialogues_test.jsonl")
    ensemble = IntentEnsemble(analyzers=("nb", "lsa")).fit(texts, labels)
    path = ensemble.save(tmp_path / "nlu.pt")
    restored = IntentEnsemble.load(path)
    for text in texts[:10]:
        assert restored.predict(text).intent == ensemble.predict(text).intent


def test_doc2vec_and_neural_are_deterministic(tmp_path):
    texts, labels, _ = load_dialogues(DATA / "dialogues_test.jsonl")
    first = IntentEnsemble(analyzers=("doc2vec", "cnn")).fit(texts, labels)
    second = IntentEnsemble(analyzers=("doc2vec", "cnn")).fit(texts, labels)
    for text in texts[:5]:
        assert first.predict(text).intent == second.predict(text).intent

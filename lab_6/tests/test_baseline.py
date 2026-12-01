# -*- coding: utf-8 -*-
"""Шаблонный baseline: подстановки, покрытие и отличие от нейросети."""

from __future__ import annotations

from lab_6.src.baseline import TemplateResponder
from lab_6.src.nlu import INTENTS


def test_templates_are_filled_without_placeholders(template):
    for intent in INTENTS:
        reply = template.reply("тестовый вопрос", intent)
        assert reply.text
        assert "{" not in reply.text and "}" not in reply.text
        assert reply.text.endswith((".", "!", "?"))


def test_template_uses_detected_method(template):
    reply = template.reply("что такое mssa", "interpolation", {"method": "mssa"})
    assert "MSSA" in reply.text


def test_template_uses_metric_slot(template):
    reply = template.reply("что такое snr", "metric", {"metric": "snr"})
    assert "SNR" in reply.text


def test_coverage_counts_intents(template):
    assert template.coverage(INTENTS) == 1.0
    assert 0.0 <= template.coverage(["greeting", "unknown_intent"]) <= 1.0


def test_extension_is_manual(template):
    before = list(template.templates["metric"])
    template.add_template("metric", "Метрика NRMS измеряет повторяемость базовой и мониторной съёмок.")
    assert len(template.templates["metric"]) == len(before) + 1
    assert "NRMS" in template.templates["metric"][-1]
    assert all("NRMS" not in item for item in before)


def test_template_word_count_grows_with_extension(template):
    before = template.word_count()
    template.add_template("custom", "Новый домен требует новых шаблонов.")
    assert template.word_count() > before


def test_template_reply_is_not_neural_output(chatbot, template):
    neural = chatbot.responder.respond("как подготовить данные", intent="data")
    baseline = template.reply("как подготовить данные", "data")
    assert neural.text != baseline.text
    assert baseline.intent == "data"

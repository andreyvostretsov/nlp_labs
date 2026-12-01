# -*- coding: utf-8 -*-
"""Фасад ассистента и оценка качества."""

from __future__ import annotations

import json
from pathlib import Path

from lab_6.src.baseline import TemplateResponder
from lab_6.src.evaluation import (compare_with_template, custom_comparison,
                                  evaluate_generation, evaluate_nlu,
                                  keyword_coverage, load_queries)

DATA = Path(__file__).resolve().parents[1] / "data"


def test_describe_and_classify(chatbot):
    info = chatbot.describe()
    assert info["kb"]["documents"] == 28
    assert "gru" in info["analyzers"]
    prediction = chatbot.classify("что такое snr")
    assert prediction["intent"] == "metric"
    assert "scores" in prediction


def test_reply_is_json_serialisable(chatbot):
    chatbot.reset()
    reply = chatbot.ask("что такое snr")
    payload = json.loads(json.dumps(reply.as_dict(), ensure_ascii=False))
    assert payload["text"] == reply.text
    assert payload["candidates"]


def test_custom_chatbot_has_more_documents(custom_chatbot, chatbot):
    assert custom_chatbot.kb.stats()["documents"] == chatbot.kb.stats()["documents"] + 6


def test_keyword_coverage():
    assert keyword_coverage("SNR измеряется в децибелах", ["snr", "децибел"]) == 1.0
    assert keyword_coverage("случайный шум", ["snr", "децибел"]) == 0.0


def test_evaluate_generation(chatbot, eval_queries):
    result = evaluate_generation(chatbot.responder, chatbot.nlu, eval_queries[:5])
    assert result["aggregate"]["n"] == 5
    assert 0.0 <= result["aggregate"]["score"] <= 1.0
    assert len(result["rows"]) == 5


def test_compare_with_template(chatbot, eval_queries):
    template = TemplateResponder(chatbot.kb)
    result = compare_with_template(chatbot.responder, template, chatbot.nlu, eval_queries[:6])
    assert result["neural"]["aggregate"]["n"] == 6
    assert result["template"]["aggregate"]["n"] == 6
    assert result["neural"]["aggregate"]["relevance"] >= result["template"]["aggregate"]["relevance"]
    assert result["neural"]["aggregate"]["keyword_coverage"] >= result["template"]["aggregate"]["keyword_coverage"]


def test_evaluate_nlu(chatbot):
    result = evaluate_nlu(chatbot)
    assert result["accuracy"]["ensemble"] >= 0.78
    assert result["n"] >= 40


def test_custom_comparison(chatbot, custom_chatbot):
    queries = load_queries(DATA / "custom" / "eval_queries.jsonl")[:4]
    base_template = TemplateResponder(chatbot.kb)
    extended = TemplateResponder(custom_chatbot.kb)
    extended.templates["metric"] = ["Метрика NRMS измеряет повторяемость съёмок."]
    result = custom_comparison(chatbot, custom_chatbot, base_template, extended, queries)
    assert result["base"]["n"] == 4
    assert result["adapted"]["keyword_coverage"] >= result["base"]["keyword_coverage"]
    assert result["template_extended"]["keyword_coverage"] >= result["template_base"]["keyword_coverage"]

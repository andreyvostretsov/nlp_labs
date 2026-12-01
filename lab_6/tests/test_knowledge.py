# -*- coding: utf-8 -*-
"""Поиск по корпусу знаний."""

from __future__ import annotations

from pathlib import Path

from lab_6.src.knowledge import KnowledgeBase

DATA = Path(__file__).resolve().parents[1] / "data"


def test_search_finds_expected_documents(kb: KnowledgeBase):
    cases = {
        "что такое snr": "gen_metric_defs",
        "как работает f-x деконволюция": "dn_fx",
        "pocs с radon": "in_pocs",
        "почему узкие пропуски не восстанавливаются": "in_narrow",
    }
    for query, expected in cases.items():
        found = kb.search(query, k=5)
        assert found, query
        assert expected in {item.document.id for item in found}, (query, [item.document.id for item in found])


def test_intent_bonus_changes_ranking(kb: KnowledgeBase):
    with_intent = kb.search("обработка пропусков", intent="interpolation", k=3)
    assert with_intent
    assert with_intent[0].document.task in {"interpolation", "general"}


def test_search_respects_slots(kb: KnowledgeBase):
    found = kb.search("метод восстановления", intent="interpolation",
                      slots={"method": "mssa"}, k=5)
    assert any("mssa" in item.document.id for item in found)


def test_empty_query_returns_a_list(kb: KnowledgeBase):
    assert isinstance(kb.search(""), list)


def test_custom_extension_is_searchable(kb: KnowledgeBase):
    extended = KnowledgeBase.load(custom_path=DATA / "custom" / "knowledge_extra.jsonl")
    before = kb.search("метрика nrms повторяемость", k=3)
    after = extended.search("метрика nrms повторяемость", k=3)
    assert after and after[0].document.source == "custom"
    assert not before or before[0].document.id != "c4d_nrms"


def test_stats_and_sentences(kb: KnowledgeBase):
    stats = kb.stats()
    assert stats["documents"] == 28
    assert stats["sentences"] > 100
    assert len(kb.sentences) == stats["sentences"]
    assert all(sentence.strip() for sentence in kb.sentences)


def test_social_responses_available(kb: KnowledgeBase):
    greetings = kb.social_responses("greeting")
    assert len(greetings) >= 3
    assert all(isinstance(text, str) and text.strip() for text in greetings)
    assert any("ассистент" in text.lower() for text in greetings)

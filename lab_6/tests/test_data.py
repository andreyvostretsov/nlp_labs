# -*- coding: utf-8 -*-
"""Проверки корпуса, текстовых утилит и целостности данных."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lab_6.src.knowledge import KnowledgeBase
from lab_6.src.text import detokenize, lemma_tokens, split_sentences, word_tokens

DATA = Path(__file__).resolve().parents[1] / "data"


def test_knowledge_jsonl_is_valid():
    records = [
        json.loads(line)
        for line in (DATA / "knowledge.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) >= 24
    assert all(record.get("text") for record in records)
    assert all(record.get("intents") for record in records)
    ids = [record["id"] for record in records]
    assert len(ids) == len(set(ids))


def test_dialogues_have_known_intents():
    from lab_6.src.nlu import INTENTS

    for name in ("dialogues_train.jsonl", "dialogues_test.jsonl"):
        for line in (DATA / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            assert record["intent"] in INTENTS
            assert record["text"].strip()


def test_pairs_cover_all_intents():
    pairs = [
        json.loads(line)
        for line in (DATA / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(pairs) >= 150
    assert len({pair["intent"] for pair in pairs}) >= 13
    assert all(pair["answer"].strip() for pair in pairs)


def test_custom_data_is_loaded(kb: KnowledgeBase):
    custom = KnowledgeBase.load(custom_path=DATA / "custom" / "knowledge_extra.jsonl")
    assert custom.stats()["documents"] == kb.stats()["documents"] + 6
    assert custom.stats()["sources"]["custom"] == 6
    found = custom.search("повторяемость съёмок nrms", k=3)
    assert any(item.document.id == "c4d_nrms" for item in found)


def test_word_tokens_and_lemmas():
    assert word_tokens("Случайный ШУМ, 2024!") == ["случайный", "шум"]
    assert "шум" in lemma_tokens("шумы и помехи")
    assert lemma_tokens("как добавить свои данные") == ["добавить", "дать"]


def test_split_sentences_keeps_punctuation():
    assert split_sentences("Первое. Второе! Третье?") == ["Первое.", "Второе!", "Третье?"]


def test_detokenize_builds_readable_sentence():
    assert detokenize(["случайный", "шум", "подавлен"]) == "Случайный шум подавлен."


def test_empty_inputs_do_not_crash():
    assert word_tokens(None) == []
    assert lemma_tokens("") == []
    assert split_sentences("") == []
    assert detokenize([]) == ""

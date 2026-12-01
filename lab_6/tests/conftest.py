# -*- coding: utf-8 -*-
"""Общие фикстуры тестов lab_6: корпус, обученный ассистент, шаблоны."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab_6.src.baseline import TemplateResponder  # noqa: E402
from lab_6.src.chatbot import SeismicChatbot  # noqa: E402
from lab_6.src.knowledge import KnowledgeBase  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="session")
def kb() -> KnowledgeBase:
    return KnowledgeBase.load()


@pytest.fixture(scope="session")
def chatbot() -> SeismicChatbot:
    return SeismicChatbot()


@pytest.fixture(scope="session")
def custom_chatbot() -> SeismicChatbot:
    return SeismicChatbot(custom_path=DATA / "custom" / "knowledge_extra.jsonl")


@pytest.fixture()
def template(kb: KnowledgeBase) -> TemplateResponder:
    return TemplateResponder(kb)


@pytest.fixture(scope="session")
def eval_queries():
    from lab_6.src.evaluation import load_queries

    return load_queries(DATA / "eval_queries.jsonl")

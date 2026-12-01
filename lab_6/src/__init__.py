# -*- coding: utf-8 -*-
"""Диалоговый ассистент по шумоподавлению и интерполяции сейсмических данных.

Публичный фасад — :class:`SeismicChatbot`; остальные модули доступны напрямую.
"""

from .baseline import TemplateResponder
from .chatbot import ChatReply, SeismicChatbot
from .dialogue import DialogueManager, Turn
from .generators import Response, ResponseCandidate, SemanticResponder
from .knowledge import Document, KnowledgeBase, Retrieved
from .nlu import INTENTS, IntentEnsemble, IntentPrediction, SlotExtractor
from .seismic import DemoResult, run_demo

__all__ = [
    "SeismicChatbot",
    "ChatReply",
    "DialogueManager",
    "Turn",
    "SemanticResponder",
    "Response",
    "ResponseCandidate",
    "TemplateResponder",
    "KnowledgeBase",
    "Document",
    "Retrieved",
    "IntentEnsemble",
    "IntentPrediction",
    "SlotExtractor",
    "INTENTS",
    "DemoResult",
    "run_demo",
]

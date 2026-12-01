# -*- coding: utf-8 -*-
"""Фасад диалогового ассистента: загрузка, обучение, диалог, сохранение.

`SeismicChatbot` — точка входа для приложения, CLI и ноутбука. Он собирает
корпус знаний, NLU-ансамбль и нешаблонный генератор, обучает их при
необходимости и отдаёт готовый диалоговый менеджер. Модели хранятся в
``lab_6/models/`` и загружаются без обращения к сети.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .dialogue import DialogueManager, Turn
from .generators import ResponseCandidate, SemanticResponder
from .knowledge import DEFAULT_CUSTOM_KNOWLEDGE, KnowledgeBase
from .nlu import INTENT_TITLES, INTENTS, IntentEnsemble, load_dialogues

__all__ = ["SeismicChatbot", "ChatReply", "DEFAULT_MODEL_DIR", "DEFAULT_CUSTOM_MODEL_DIR"]

PACKAGE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PACKAGE_DIR / "models"
DEFAULT_CUSTOM_MODEL_DIR = PACKAGE_DIR / "models" / "custom"
DATA_DIR = PACKAGE_DIR / "data"


@dataclass
class ChatReply:
    """Ответ ассистента, удобный для печати, JSON и ноутбука."""

    text: str
    intent: str
    intent_title: str
    confidence: float
    slots: Dict[str, str] = field(default_factory=dict)
    mode: str = "hybrid"
    score: float = 0.0
    sources: List[str] = field(default_factory=list)
    candidates: List[ResponseCandidate] = field(default_factory=list)
    demo: Optional[Dict[str, object]] = None

    def as_dict(self) -> Dict[str, object]:
        return {
            "text": self.text,
            "intent": self.intent,
            "intent_title": self.intent_title,
            "confidence": round(self.confidence, 4),
            "slots": dict(self.slots),
            "mode": self.mode,
            "score": round(self.score, 4),
            "sources": list(self.sources),
            "demo": self.demo,
            "candidates": [candidate.as_dict() for candidate in self.candidates],
        }

    def __str__(self) -> str:
        return self.text


class SeismicChatbot:
    """Автономный диалоговый ассистент по шумоподавлению и интерполяции.

    :param model_dir: каталог моделей; ``None`` — встроенный ``lab_6/models``
        (или ``models/custom`` при ``custom_path``).
    :param custom_path: JSONL с пользовательскими документами; расширяет корпус.
    :param auto_train: обучить модель, если в каталоге нет готовых файлов.
    :param seed: зерно случайности для воспроизводимости.
    """

    def __init__(self, model_dir: Optional[Path] = None, custom_path: Optional[Path] = None,
                 auto_train: bool = True, seed: int = 42):
        self.custom_path = Path(custom_path) if custom_path else None
        if model_dir is None:
            model_dir = DEFAULT_CUSTOM_MODEL_DIR if self.custom_path else DEFAULT_MODEL_DIR
        self.model_dir = Path(model_dir)
        self.seed = int(seed)
        self.kb = KnowledgeBase.load(custom_path=self.custom_path)
        self.nlu: Optional[IntentEnsemble] = None
        self.responder: Optional[SemanticResponder] = None
        self.metrics: Dict[str, object] = {}

        self.dialogue: Optional[DialogueManager] = None
        if (self.model_dir / "nlu.pt").exists() and (self.model_dir / "responder.pt").exists():
            self.load()
        elif auto_train:
            self.train()
        self.dialogue = (
            DialogueManager(self.nlu, self.responder, self.kb)
            if self.nlu is not None and self.responder is not None
            else None
        )

    # ------------------------------------------------------------------ #
    # Обучение и загрузка
    # ------------------------------------------------------------------ #

    def _training_texts(self) -> tuple:
        texts, labels, _ = load_dialogues(DATA_DIR / "dialogues_train.jsonl")
        if self.custom_path:
            custom_dialogues = DATA_DIR / "custom" / "dialogues.jsonl"
            if custom_dialogues.exists():
                more_texts, more_labels, _ = load_dialogues(custom_dialogues)
                texts += more_texts
                labels += more_labels
        return texts, labels

    def train(self, lm_epochs: int = 45, seq_epochs: int = 60,
              nlu_analyzers: Optional[List[str]] = None) -> "SeismicChatbot":
        """Обучить NLU и генератор и сохранить их в ``model_dir``."""
        started = time.time()
        texts, labels = self._training_texts()
        self.nlu = IntentEnsemble(analyzers=nlu_analyzers).fit(texts, labels)
        self.responder = SemanticResponder(self.kb, seed=self.seed).fit(
            lm_epochs=lm_epochs, seq_epochs=seq_epochs
        )
        self.metrics = {
            "trained_at_seconds": round(time.time() - started, 2),
            "nlu_examples": len(texts),
            "kb": self.kb.stats(),
            "generator": dict(self.responder.metrics),
            "analyzers": list(self.nlu.analyzers),
        }
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.nlu.save(self.model_dir / "nlu.pt")
        self.responder.save(self.model_dir / "responder.pt")
        (self.model_dir / "meta.json").write_text(
            json.dumps(self.metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.dialogue = DialogueManager(self.nlu, self.responder, self.kb)
        return self

    def load(self) -> "SeismicChatbot":
        """Загрузить ранее сохранённые NLU и генератор."""
        self.nlu = IntentEnsemble.load(self.model_dir / "nlu.pt")
        self.responder = SemanticResponder.load(self.model_dir / "responder.pt", self.kb)
        meta = self.model_dir / "meta.json"
        self.metrics = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
        return self

    # ------------------------------------------------------------------ #
    # Диалог
    # ------------------------------------------------------------------ #

    def ask(self, text: str) -> ChatReply:
        """Отправить реплику и получить ответ."""
        if self.dialogue is None:
            raise RuntimeError("ассистент не обучен: вызовите train()")
        turn = self.dialogue.process(text)
        return self._to_reply(turn)

    def reset(self) -> None:
        """Сбросить историю диалога."""
        if self.dialogue is not None:
            self.dialogue.reset()

    @property
    def history(self) -> List[Turn]:
        """История ходов диалога."""
        return list(self.dialogue.history) if self.dialogue is not None else []

    def _to_reply(self, turn: Turn) -> ChatReply:
        return ChatReply(
            text=turn.reply,
            intent=turn.intent,
            intent_title=INTENT_TITLES.get(turn.intent, turn.intent),
            confidence=turn.confidence,
            slots=dict(turn.slots),
            mode=turn.mode,
            score=turn.score,
            sources=list(turn.sources),
            candidates=list(turn.candidates),
            demo=turn.demo,
        )

    # ------------------------------------------------------------------ #
    # Диагностика
    # ------------------------------------------------------------------ #

    def classify(self, text: str) -> Dict[str, object]:
        """Только NLU: интент, уверенность, слоты и вероятности классов."""
        prediction = self.nlu.predict(text)
        return prediction.as_dict()

    def describe(self) -> Dict[str, object]:
        """Сводка о загруженной системе."""
        return {
            "model_dir": str(self.model_dir),
            "custom_data": str(self.custom_path) if self.custom_path else None,
            "intents": list(INTENTS),
            "analyzers": list(self.nlu.analyzers) if self.nlu else [],
            "kb": self.kb.stats(),
            "metrics": self.metrics,
        }

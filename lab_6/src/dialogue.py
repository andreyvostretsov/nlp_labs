# -*- coding: utf-8 -*-
"""Диалоговый менеджер: состояние, политика и вызов инструментов.

Менеджер связывает три части:

1. **NLU** — интент, уверенность и слоты запроса;
2. **политику** — уточняющий вопрос, запуск демонстрации, обычный ответ или
   fallback;
3. **генератор** — нешаблонный ответ :class:`~lab_6.src.generators.SemanticResponder`
   либо шаблонный baseline (в сравнении).

Состояние диалога хранится в истории: последний интент, накопленные слоты и
ожидаемый уточняющий ответ. Это позволяет вести короткий многошаговый диалог,
не превращаясь в шаблонную анкету.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .generators import Response, ResponseCandidate, SemanticResponder
from .knowledge import KnowledgeBase
from .nlu import IntentEnsemble, IntentPrediction
from .seismic import DemoResult, run_demo

__all__ = ["Turn", "DialogueManager", "LOW_CONFIDENCE"]

#: Ниже этой уверенности ассистент честно сообщает, что не понял вопрос.
LOW_CONFIDENCE = 0.24


@dataclass
class Turn:
    """Одна пара «реплика пользователя — ответ ассистента»."""

    user: str
    reply: str
    intent: str
    confidence: float
    slots: Dict[str, str] = field(default_factory=dict)
    mode: str = "hybrid"
    score: float = 0.0
    sources: List[str] = field(default_factory=list)
    candidates: List[ResponseCandidate] = field(default_factory=list)
    demo: Optional[Dict[str, object]] = None

    def as_dict(self) -> Dict[str, object]:
        return {
            "user": self.user,
            "reply": self.reply,
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "slots": dict(self.slots),
            "mode": self.mode,
            "score": round(self.score, 4),
            "sources": list(self.sources),
            "demo": self.demo,
        }


class DialogueManager:
    """Политика диалога поверх NLU и генератора ответов."""

    def __init__(self, nlu: IntentEnsemble, responder: SemanticResponder,
                 kb: KnowledgeBase,
                 demo_runner: Callable[[], DemoResult] = run_demo):
        self.nlu = nlu
        self.responder = responder
        self.kb = kb
        self.demo_runner = demo_runner
        self.history: List[Turn] = []
        self.last_intent: Optional[str] = None
        self.carry_slots: Dict[str, str] = {}
        self.awaiting: Optional[str] = None

    # ------------------------------------------------------------------ #
    # Состояние
    # ------------------------------------------------------------------ #

    def reset(self) -> None:
        """Сбросить историю и накопленные слоты."""
        self.history = []
        self.last_intent = None
        self.carry_slots = {}
        self.awaiting = None

    def _merge_slots(self, slots: Dict[str, str]) -> Dict[str, str]:
        merged = dict(self.carry_slots)
        merged.update({key: value for key, value in slots.items() if value})
        return merged

    # ------------------------------------------------------------------ #
    # Обработка реплики
    # ------------------------------------------------------------------ #

    def process(self, text: str) -> Turn:
        """Обработать реплику пользователя и вернуть ход диалога."""
        text = (text or "").strip()
        if not text:
            prediction = IntentPrediction(intent="fallback", confidence=0.0, analyzer="empty")
        else:
            prediction = self.nlu.predict(text)
        intent = prediction.intent
        confidence = prediction.confidence
        slots = self._merge_slots(prediction.slots) if self.awaiting else dict(prediction.slots)

        # Уточнение: рекомендация без задачи и метода бессмысленна.
        if intent == "recommend" and not slots.get("task") and not slots.get("method"):
            intent = "clarify_task"
            self.awaiting = "task"
        elif intent == "clarify_task" and not slots.get("task"):
            self.awaiting = "task"
        elif self.awaiting == "task" and slots.get("task"):
            # Пользователь ответил на уточнение — возвращаемся к рекомендации.
            intent = "recommend"
            self.awaiting = None

        if confidence < LOW_CONFIDENCE and intent not in {"clarify_task", "fallback"}:
            intent = "fallback"

        if intent == "demo" and confidence >= LOW_CONFIDENCE:
            turn = self._run_demo(text, prediction)
        else:
            response = self.responder.respond(
                text, intent=intent, slots=slots, confidence=confidence
            )
            turn = Turn(
                user=text,
                reply=response.text,
                intent=intent,
                confidence=confidence,
                slots=slots,
                mode=response.mode,
                score=response.score,
                sources=response.sources,
                candidates=response.candidates,
            )

        self.history.append(turn)
        self.last_intent = intent
        self.carry_slots = dict(slots) if self.awaiting else {}
        if intent not in {"clarify_task"}:
            self.awaiting = None
        return turn

    def _run_demo(self, text: str, prediction: IntentPrediction) -> Turn:
        """Запустить синтетический эксперимент и озвучить его результаты."""
        result = self.demo_runner()
        explanation = self.responder.respond(
            text, intent="demo", slots=prediction.slots, confidence=prediction.confidence
        )
        reply = result.to_text()
        if explanation.text:
            reply = reply + "\n" + explanation.text
        return Turn(
            user=text,
            reply=reply,
            intent="demo",
            confidence=prediction.confidence,
            slots=prediction.slots,
            mode="demo",
            score=explanation.score,
            sources=explanation.sources,
            candidates=explanation.candidates,
            demo=result.as_dict(),
        )

    # ------------------------------------------------------------------ #
    # Удобные представления
    # ------------------------------------------------------------------ #

    def transcript(self, limit: Optional[int] = None) -> List[Dict[str, object]]:
        """История в виде списка словарей (для JSON и ноутбука)."""
        turns = self.history if limit is None else self.history[-limit:]
        return [turn.as_dict() for turn in turns]

    def last_response(self) -> Optional[Response]:
        """Последний ответ генератора вместе со всеми кандидатами."""
        if not self.history:
            return None
        turn = self.history[-1]
        return Response(
            text=turn.reply,
            mode=turn.mode,
            score=turn.score,
            candidates=list(turn.candidates),
            sources=list(turn.sources),
        )

# -*- coding: utf-8 -*-
"""Оценка ассистента: NLU, качество ответов и сравнение с шаблонами.

Метрики намеренно простые и воспроизводимые:

* **точность и macro-F1 интентов** на отложенном наборе реплик;
* **релевантность** — косинус TF-IDF между запросом и ответом;
* **заземлённость** — доля слов ответа, известных корпусу, плюс перекрытие с
  запросом и покрытие слотов;
* **гладкость** — вероятность ответа под LSTM-моделью;
* **покрытие ключевых понятий** — доля ожидаемых основ, попавших в ответ;
* **итоговая оценка** — та же взвешенная функция, что использует ранжировщик.

Сравнение с шаблонным baseline идёт по одним и тем же запросам и одной и той же
функции оценки, поэтому таблицы в README и ноутбуке сопоставимы.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional, Sequence

from .baseline import TemplateResponder
from .generators import SemanticResponder
from .knowledge import KnowledgeBase
from .nlu import IntentEnsemble, load_dialogues
from .text import lemma_tokens

__all__ = [
    "EvalRow",
    "load_queries",
    "keyword_coverage",
    "evaluate_generation",
    "compare_with_template",
    "evaluate_nlu",
    "evaluate_pipeline",
    "custom_comparison",
]


@dataclass
class EvalRow:
    """Одна оценённая пара «запрос — ответ»."""

    query: str
    intent: str
    predicted_intent: str
    mode: str
    text: str
    score: float
    relevance: float
    grounding: float
    fluency: float
    completeness: float
    keyword_coverage: float
    length: int

    def as_dict(self) -> Dict[str, object]:
        return {
            "query": self.query,
            "intent": self.intent,
            "predicted_intent": self.predicted_intent,
            "mode": self.mode,
            "text": self.text,
            "score": round(self.score, 4),
            "relevance": round(self.relevance, 4),
            "grounding": round(self.grounding, 4),
            "fluency": round(self.fluency, 4),
            "completeness": round(self.completeness, 4),
            "keyword_coverage": round(self.keyword_coverage, 4),
            "length": self.length,
        }


def load_queries(path: Path) -> List[Dict]:
    """Прочитать JSONL с оценочными запросами."""
    queries = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    return queries


def keyword_coverage(text: str, keywords: Sequence[str]) -> float:
    """Доля ожидаемых основ, найденных в тексте ответа."""
    if not keywords:
        return 0.0
    lemmas = " ".join(lemma_tokens(text))
    lowered = text.lower()
    hits = 0
    for keyword in keywords:
        needle = keyword.lower()
        if needle in lemmas or needle in lowered:
            hits += 1
    return hits / len(keywords)


def _aggregate(rows: Sequence[EvalRow]) -> Dict[str, object]:
    if not rows:
        return {}
    return {
        "n": len(rows),
        "score": round(mean(row.score for row in rows), 4),
        "relevance": round(mean(row.relevance for row in rows), 4),
        "grounding": round(mean(row.grounding for row in rows), 4),
        "fluency": round(mean(row.fluency for row in rows), 4),
        "completeness": round(mean(row.completeness for row in rows), 4),
        "keyword_coverage": round(mean(row.keyword_coverage for row in rows), 4),
        "length": round(mean(row.length for row in rows), 1),
        "modes": dict(sorted({mode: sum(1 for row in rows if row.mode == mode) for mode in {row.mode for row in rows}}.items())),
    }


def _row_from_text(responder: SemanticResponder, query: str, intent: str,
                   predicted: str, text: str, mode: str, sources: Sequence[str],
                   keywords: Sequence[str], intent_fit: float) -> EvalRow:
    score, features = responder.evaluate_text(
        text, query, intent, intent_fit=intent_fit, sources=sources
    )
    return EvalRow(
        query=query,
        intent=intent,
        predicted_intent=predicted,
        mode=mode,
        text=text,
        score=score,
        relevance=features["relevance"],
        grounding=features["grounding"],
        fluency=features["fluency"],
        completeness=features["completeness"],
        keyword_coverage=keyword_coverage(text, keywords),
        length=len(text.split()),
    )


def evaluate_generation(responder: SemanticResponder, nlu: IntentEnsemble,
                        queries: Sequence[Dict], use_predicted_intent: bool = False) -> Dict[str, object]:
    """Оценить гибридный генератор на наборе запросов."""
    rows: List[EvalRow] = []
    for item in queries:
        query = item["query"]
        prediction = nlu.predict(query)
        intent = prediction.intent if use_predicted_intent else item.get("intent", prediction.intent)
        response = responder.respond(
            query, intent=intent, slots=prediction.slots, confidence=prediction.confidence
        )
        rows.append(
            _row_from_text(
                responder, query, intent, prediction.intent, response.text,
                response.mode, response.sources, item.get("keywords", []),
                intent_fit=1.0 if intent == prediction.intent else 0.6,
            )
        )
    return {"aggregate": _aggregate(rows), "rows": [row.as_dict() for row in rows]}


def compare_with_template(responder: SemanticResponder, template: TemplateResponder,
                          nlu: IntentEnsemble, queries: Sequence[Dict]) -> Dict[str, object]:
    """Сравнить гибридный и шаблонный генераторы на одних и тех же запросах."""
    neural_rows: List[EvalRow] = []
    template_rows: List[EvalRow] = []
    for item in queries:
        query = item["query"]
        prediction = nlu.predict(query)
        intent = item.get("intent", prediction.intent)
        response = responder.respond(
            query, intent=intent, slots=prediction.slots, confidence=prediction.confidence
        )
        neural_rows.append(
            _row_from_text(
                responder, query, intent, prediction.intent, response.text,
                response.mode, response.sources, item.get("keywords", []), intent_fit=1.0,
            )
        )
        template_reply = template.reply(query, intent, prediction.slots)
        template_rows.append(
            _row_from_text(
                responder, query, intent, prediction.intent, template_reply.text,
                "template", [], item.get("keywords", []), intent_fit=1.0,
            )
        )
    return {
        "neural": {"aggregate": _aggregate(neural_rows), "rows": [row.as_dict() for row in neural_rows]},
        "template": {"aggregate": _aggregate(template_rows), "rows": [row.as_dict() for row in template_rows]},
        "n": len(queries),
    }


def evaluate_nlu(chatbot, test_path: Optional[Path] = None) -> Dict[str, object]:
    """Точность интентов на отложенном наборе реплик."""
    path = Path(test_path) if test_path else Path(__file__).resolve().parents[1] / "data" / "dialogues_test.jsonl"
    texts, labels, _ = load_dialogues(path)
    return chatbot.nlu.evaluate(texts, labels)


def evaluate_pipeline(chatbot, queries: Sequence[Dict]) -> Dict[str, object]:
    """Сквозная оценка: NLU + политика + генерация (включая уточнения и demo)."""
    rows = []
    correct = 0
    for item in queries:
        reply = chatbot.ask(item["query"])
        if reply.intent == item.get("intent"):
            correct += 1
        score, features = chatbot.responder.evaluate_text(
            reply.text, item["query"], item.get("intent", reply.intent),
            slots=reply.slots, intent_fit=1.0, sources=reply.sources,
        )
        rows.append(
            {
                "query": item["query"],
                "intent": item.get("intent"),
                "predicted": reply.intent,
                "mode": reply.mode,
                "text": reply.text,
                "score": round(score, 4),
                "relevance": round(features["relevance"], 4),
                "keyword_coverage": round(keyword_coverage(reply.text, item.get("keywords", [])), 4),
            }
        )
    return {
        "intent_accuracy": round(correct / max(1, len(queries)), 4),
        "mean_score": round(mean(row["score"] for row in rows), 4),
        "mean_keyword_coverage": round(mean(row["keyword_coverage"] for row in rows), 4),
        "rows": rows,
    }


def custom_comparison(base_chatbot, adapted_chatbot, base_template: TemplateResponder,
                      extended_template: TemplateResponder,
                      queries: Sequence[Dict]) -> Dict[str, object]:
    """Сравнить системы на пользовательских данных: без адаптации и с ней.

    Шаблонный baseline получает два варианта: исходный (без новых шаблонов) и
    расширенный (шаблоны дописаны вручную). Это показывает цену адаптации.
    """
    result: Dict[str, object] = {"n": len(queries), "base": {}, "adapted": {}, "examples": []}
    base_rows: List[EvalRow] = []
    adapted_rows: List[EvalRow] = []
    template_rows: List[EvalRow] = []
    extended_rows: List[EvalRow] = []
    for item in queries:
        query = item["query"]
        prediction = adapted_chatbot.nlu.predict(query)
        intent = item.get("intent", prediction.intent)
        base_response = base_chatbot.responder.respond(
            query, intent=intent, slots=prediction.slots, confidence=prediction.confidence
        )
        adapted_response = adapted_chatbot.responder.respond(
            query, intent=intent, slots=prediction.slots, confidence=prediction.confidence
        )
        base_rows.append(
            _row_from_text(base_chatbot.responder, query, intent, prediction.intent,
                           base_response.text, base_response.mode, base_response.sources,
                           item.get("keywords", []), intent_fit=1.0)
        )
        adapted_rows.append(
            _row_from_text(adapted_chatbot.responder, query, intent, prediction.intent,
                           adapted_response.text, adapted_response.mode, adapted_response.sources,
                           item.get("keywords", []), intent_fit=1.0)
        )
        template_rows.append(
            _row_from_text(adapted_chatbot.responder, query, intent, prediction.intent,
                           base_template.reply(query, intent, prediction.slots).text, "template", [],
                           item.get("keywords", []), intent_fit=1.0)
        )
        extended_rows.append(
            _row_from_text(adapted_chatbot.responder, query, intent, prediction.intent,
                           extended_template.reply(query, intent, prediction.slots).text, "template", [],
                           item.get("keywords", []), intent_fit=1.0)
        )
        if len(result["examples"]) < 4:
            result["examples"].append(
                {
                    "query": query,
                    "base": base_response.text,
                    "adapted": adapted_response.text,
                    "template": base_template.reply(query, intent, prediction.slots).text,
                }
            )
    result["base"] = _aggregate(base_rows)
    result["adapted"] = _aggregate(adapted_rows)
    result["template_base"] = _aggregate(template_rows)
    result["template_extended"] = _aggregate(extended_rows)
    result["detail"] = {
        "base": [row.as_dict() for row in base_rows],
        "adapted": [row.as_dict() for row in adapted_rows],
        "template_base": [row.as_dict() for row in template_rows],
        "template_extended": [row.as_dict() for row in extended_rows],
    }
    return result

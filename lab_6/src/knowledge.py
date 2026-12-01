# -*- coding: utf-8 -*-
"""Корпус знаний и поиск по нему (TF-IDF + фильтры по метаданным).

Корпус — это набор документов о шумоподавлении и интерполяции сейсмических
данных. Каждый документ размечен задачей, методами, метриками и интентами, для
которых он релевантен. Поиск идёт по отдельным предложениям: именно они служат
кандидатами ответа, поэтому ассистент не «сочиняет» факты, а отбирает и
переранжирует реальные формулировки корпуса.

Индекс детерминирован и не требует внешних библиотек: TF-IDF считается в
`numpy`, косинусная близость — скалярным произведением нормированных векторов.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .text import content_lemmas, split_sentences

__all__ = [
    "Document",
    "Retrieved",
    "TfidfIndex",
    "KnowledgeBase",
    "DEFAULT_KNOWLEDGE",
    "DEFAULT_CUSTOM_KNOWLEDGE",
]

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_KNOWLEDGE = DATA_DIR / "knowledge.jsonl"
DEFAULT_SOCIAL = DATA_DIR / "social.jsonl"
DEFAULT_CUSTOM_KNOWLEDGE = DATA_DIR / "custom" / "knowledge_extra.jsonl"


# --------------------------------------------------------------------------- #
# Структуры данных
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Document:
    """Документ корпуса знаний."""

    id: str
    task: str
    title: str
    text: str
    tags: Tuple[str, ...] = ()
    intents: Tuple[str, ...] = ()
    methods: Tuple[str, ...] = ()
    metrics: Tuple[str, ...] = ()
    source: str = "builtin"

    @classmethod
    def from_record(cls, record: Dict, source: str = "builtin") -> "Document":
        """Собрать документ из записи JSONL, мягко проверяя поля."""
        if not isinstance(record, dict):
            raise ValueError("запись корпуса должна быть объектом")
        text = str(record.get("text", "")).strip()
        if not text:
            raise ValueError("у документа корпуса пустой текст")
        return cls(
            id=str(record.get("id") or "doc_" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]),
            task=str(record.get("task", "general")),
            title=str(record.get("title", "")),
            text=text,
            tags=tuple(str(tag) for tag in record.get("tags", ())),
            intents=tuple(str(intent) for intent in record.get("intents", ())),
            methods=tuple(str(method) for method in record.get("methods", ())),
            metrics=tuple(str(metric) for metric in record.get("metrics", ())),
            source=source,
        )

    @staticmethod
    def _index_text(sentence: str, document: Document) -> str:
        """Текст для индекса: предложение + название и теги документа."""
        return " ".join([sentence, document.title, *document.tags])

    def sentence_similarity(self, query: str, sentence: str, document: Document) -> float:
        """Косинус запроса и предложения с учётом метаданных документа."""
        return self.similarity(query, self._index_text(sentence, document))

    @property
    def sentences(self) -> List[str]:
        """Предложения документа (кешируются при первом обращении)."""
        cached = getattr(self, "_sentences", None)
        if cached is None:
            cached = split_sentences(self.text)
            object.__setattr__(self, "_sentences", cached)
        return list(cached)


@dataclass
class Retrieved:
    """Найденное предложение с оценкой и объяснением, почему оно выбрано."""

    document: Document
    sentence: str
    score: float
    reason: str = ""

    @property
    def text(self) -> str:
        return self.sentence

    @property
    def doc_id(self) -> str:
        return self.document.id


# --------------------------------------------------------------------------- #
# TF-IDF
# --------------------------------------------------------------------------- #

class TfidfIndex:
    """Разреженный по факту, но плотный по хранению TF-IDF над леммами."""

    def __init__(self, min_df: int = 1):
        self.min_df = max(1, int(min_df))
        self.vocabulary: Dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)

    @staticmethod
    def _terms(text: str) -> List[str]:
        """Леммы плюс их пятибуквенные основы.

        Основы смягчают морфологическую несовместимость («восстановить» и
        «восстанавливает» дают разные леммы, но общую основу) и заметно
        повышают полноту поиска на маленьком корпусе.
        """
        lemmas = content_lemmas(text) or ["<empty>"]
        stems = [lemma[:5] for lemma in lemmas if len(lemma) >= 5]
        return list(lemmas) + stems

    def fit(self, texts: Sequence[str]) -> "TfidfIndex":
        """Построить словарь и IDF по обучающим текстам."""
        tokenized = [self._terms(text) for text in texts]
        document_frequency: Dict[str, int] = {}
        for terms in tokenized:
            for term in set(terms):
                document_frequency[term] = document_frequency.get(term, 0) + 1
        vocabulary = {
            term: index
            for index, term in enumerate(
                sorted(term for term, df in document_frequency.items() if df >= self.min_df)
            )
        }
        n_documents = max(1, len(tokenized))
        idf = np.ones(len(vocabulary), dtype=np.float32)
        for term, index in vocabulary.items():
            idf[index] = math.log((1.0 + n_documents) / (1.0 + document_frequency[term])) + 1.0
        self.vocabulary = vocabulary
        self.idf = idf
        self.matrix = self._encode(tokenized)
        return self

    def _encode(self, tokenized: Sequence[Sequence[str]]) -> np.ndarray:
        matrix = np.zeros((len(tokenized), len(self.vocabulary)), dtype=np.float32)
        for row, terms in enumerate(tokenized):
            counts: Dict[str, int] = {}
            for term in terms:
                index = self.vocabulary.get(term)
                if index is not None:
                    counts[index] = counts.get(index, 0) + 1
            if not counts:
                continue
            for index, count in counts.items():
                matrix[row, index] = (1.0 + math.log(count)) * float(self.idf[index])
            norm = float(np.linalg.norm(matrix[row]))
            if norm > 0:
                matrix[row] /= norm
        return matrix

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        """Преобразовать тексты в нормированные TF-IDF векторы."""
        return self._encode([self._terms(text) for text in texts])

    def similarity(self, query: str, matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """Косинусная близость запроса ко всем строкам матрицы."""
        target = self.matrix if matrix is None else matrix
        if target.size == 0:
            return np.zeros((0,), dtype=np.float32)
        vector = self.transform([query])[0]
        return target @ vector


# --------------------------------------------------------------------------- #
# Корпус
# --------------------------------------------------------------------------- #

class KnowledgeBase:
    """Корпус знаний с поиском по предложениям и поддержкой пользовательских данных."""

    def __init__(self, documents: Optional[Iterable[Document]] = None):
        self.documents: List[Document] = list(documents or [])
        self.social: List[Tuple[str, str]] = []
        self.sources: Dict[str, int] = {}
        self._index = TfidfIndex()
        self._sentences: List[str] = []
        self._owners: List[Document] = []
        if self.documents:
            self.rebuild()

    # ------------------------------------------------------------------ #
    # Загрузка
    # ------------------------------------------------------------------ #

    @classmethod
    def load(
        cls,
        path: Optional[Path] = None,
        social_path: Optional[Path] = None,
        custom_path: Optional[Path] = None,
    ) -> "KnowledgeBase":
        """Загрузить встроенный корпус и, если задан, пользовательский.

        :param path: JSONL с документами (по умолчанию ``data/knowledge.jsonl``).
        :param social_path: JSONL с репликами для социальных интентов.
        :param custom_path: JSONL с дополнительными документами пользователя.
        """
        knowledge = cls()
        knowledge.add_file(path or DEFAULT_KNOWLEDGE, source="builtin")
        if social_path is None:
            social_path = DEFAULT_SOCIAL
        if Path(social_path).exists():
            knowledge.add_social_file(Path(social_path))
        if custom_path is not None and Path(custom_path).exists():
            knowledge.add_file(Path(custom_path), source="custom")
        knowledge.rebuild()
        return knowledge

    @staticmethod
    def _read_jsonl(path: Path) -> List[Dict]:
        records: List[Dict] = []
        with Path(path).open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: некорректный JSON ({exc})") from exc
        return records

    def add_file(self, path: Path, source: str = "custom") -> "KnowledgeBase":
        """Добавить документы из JSONL и перестроить индекс."""
        for record in self._read_jsonl(Path(path)):
            self.documents.append(Document.from_record(record, source=source))
            self.sources[source] = self.sources.get(source, 0) + 1
        self.rebuild()
        return self

    def add_social_file(self, path: Path) -> "KnowledgeBase":
        """Добавить реплики социальных интентов (приветствие, благодарность и т.п.)."""
        for record in self._read_jsonl(Path(path)):
            intent = str(record.get("intent", "")).strip()
            text = str(record.get("text", "")).strip()
            if intent and text:
                self.social.append((intent, text))
        return self

    def add_records(self, records: Iterable[Dict], source: str = "custom") -> "KnowledgeBase":
        """Добавить документы из списка словарей (удобно в ноутбуке и тестах)."""
        for record in records:
            self.documents.append(Document.from_record(record, source=source))
            self.sources[source] = self.sources.get(source, 0) + 1
        self.rebuild()
        return self

    # ------------------------------------------------------------------ #
    # Индекс
    # ------------------------------------------------------------------ #

    def rebuild(self) -> "KnowledgeBase":
        """Пересобрать предложенческий индекс и TF-IDF."""
        self._sentences = []
        self._owners = []
        texts = []
        for document in self.documents:
            for sentence in document.sentences:
                if len(content_lemmas(sentence)) < 2:
                    continue
                self._sentences.append(sentence)
                self._owners.append(document)
                texts.append(self._index_text(sentence, document))
        self._index = TfidfIndex().fit(texts) if self._sentences else TfidfIndex()
        return self

    @staticmethod
    def _index_text(sentence: str, document: Document) -> str:
        """Текст для индекса: предложение + название и теги документа."""
        return " ".join([sentence, document.title, *document.tags])

    def sentence_similarity(self, query: str, sentence: str, document: Document) -> float:
        """Косинус запроса и предложения с учётом метаданных документа."""
        return self.similarity(query, self._index_text(sentence, document))

    @property
    def sentences(self) -> List[str]:
        """Все предложения корпуса (кандидаты ответа и корпус языковой модели)."""
        return list(self._sentences)

    def sentence_records(self) -> List[Tuple[str, Document]]:
        """Пары «предложение — документ» в порядке индекса."""
        return list(zip(self._sentences, self._owners))

    def documents_for_intent(self, intent: str) -> List[Document]:
        """Документы, размеченные данным интентом."""
        return [document for document in self.documents if intent in document.intents]

    def social_responses(self, intent: str) -> List[str]:
        """Готовые реплики для социального интента."""
        return [text for candidate, text in self.social if candidate == intent]

    # ------------------------------------------------------------------ #
    # Поиск
    # ------------------------------------------------------------------ #

    @staticmethod
    def _slot_bonus(document: Document, slots: Dict[str, str]) -> float:
        bonus = 0.0
        for slot, field in (("method", document.methods), ("metric", document.metrics)):
            value = slots.get(slot)
            if value and value in field:
                bonus += 0.20
        task = slots.get("task")
        if task and task == document.task:
            bonus += 0.10
        for slot, value in slots.items():
            if slot in {"method", "metric", "task"} or not value:
                continue
            if value in document.tags or any(value in tag for tag in document.tags):
                bonus += 0.08
        return bonus

    def search(
        self,
        query: str,
        *,
        intent: Optional[str] = None,
        slots: Optional[Dict[str, str]] = None,
        k: int = 5,
        min_score: float = 0.02,
        sources: Optional[Sequence[str]] = None,
    ) -> List[Retrieved]:
        """Найти релевантные предложения корпуса.

        Итоговая оценка = косинус TF-IDF + бонус за совпадение интента и слотов.
        Предложения из документов, размеченных запрошенным интентом, получают
        приоритет: это дешёвая и прозрачная реализация обусловливания ответа.
        """
        if not self._sentences:
            return []
        slots = slots or {}
        similarities = self._index.similarity(query)
        scored: List[Retrieved] = []
        for index, base in enumerate(similarities):
            document = self._owners[index]
            if sources is not None and document.source not in sources:
                continue
            score = float(base)
            reason_parts = []
            if intent and intent in document.intents:
                score += 0.25
                reason_parts.append("интент")
            bonus = self._slot_bonus(document, slots)
            if bonus:
                score += bonus
                reason_parts.append("слоты")
            if score < min_score:
                continue
            scored.append(
                Retrieved(
                    document=document,
                    sentence=self._sentences[index],
                    score=round(score, 4),
                    reason=", ".join(reason_parts) or "текст",
                )
            )
        scored.sort(key=lambda item: (-item.score, item.document.id, item.sentence))
        return scored[: max(1, int(k))]

    def best_for_intent(self, intent: str, query: str = "", k: int = 1) -> List[Retrieved]:
        """Лучшие предложения документов, размеченных интентом."""
        pool = self.documents_for_intent(intent)
        if not pool:
            return self.search(query, intent=intent, k=k)
        slots: Dict[str, str] = {}
        results = self.search(query, intent=intent, slots=slots, k=len(self._sentences) or 1)
        filtered = [item for item in results if item.document.id in {doc.id for doc in pool}]
        return filtered[:k] if filtered else results[:k]

    def similarity(self, query: str, text: str) -> float:
        """Косинусная близость двух текстов в TF-IDF пространстве корпуса."""
        if not self._index.vocabulary:
            return 0.0
        left, right = self._index.transform([query, text])
        return float(np.dot(left, right))

    # ------------------------------------------------------------------ #
    # Статистика
    # ------------------------------------------------------------------ #

    def stats(self) -> Dict[str, object]:
        """Краткая статистика корпуса для README, ноутбука и CLI."""
        tasks: Dict[str, int] = {}
        for document in self.documents:
            tasks[document.task] = tasks.get(document.task, 0) + 1
        return {
            "documents": len(self.documents),
            "sentences": len(self._sentences),
            "social": len(self.social),
            "vocabulary": len(self._index.vocabulary),
            "tasks": dict(sorted(tasks.items())),
            "sources": dict(sorted(self.sources.items())),
        }

# -*- coding: utf-8 -*-
"""Понимание запроса: классификация интента и извлечение слотов.

Интенты классифицируются пятью моделями, которые повторяют подходы
практических работ 1–4 и переиспользуют их архитектуры:

* ``nb`` — наивный байесовский классификатор на леммах (`lab_1`);
* ``lsa`` — TF-IDF + усечённое SVD и косинус до центроидов классов (`lab_2`);
* ``doc2vec`` — PV-DBOW-эмбеддинги документов на PyTorch (`lab_3`);
* ``cnn`` — свёрточная сеть Kim (2014) из `lab_4`;
* ``gru`` — двунаправленный GRU-энкодер из `lab_4`.

Все модели обучаются с нуля на маленьком размеченном наборе реплик и
детерминированы при фиксированном ``seed``. Ансамбль повышает устойчивость
диалога: одиночная модель на 13 классах и ~150 примерах легко переобучается.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._lab5 import TextCNN, GRUEncoder  # type: ignore[attr-defined]
from .knowledge import TfidfIndex
from .text import lemma_tokens

__all__ = [
    "INTENTS",
    "IntentPrediction",
    "SlotExtractor",
    "NaiveBayesIntent",
    "LsaIntent",
    "Doc2VecIntent",
    "NeuralIntent",
    "IntentEnsemble",
    "load_dialogues",
]

#: Поддерживаемые интенты. Порядок фиксирован (он же порядок классов).
INTENTS: Tuple[str, ...] = (
    "greeting",
    "goodbye",
    "thanks",
    "capabilities",
    "denoising",
    "interpolation",
    "recommend",
    "compare",
    "metric",
    "demo",
    "data",
    "limitations",
    "custom",
)

#: Веса моделей ансамбля: сильные на этом наборе Байес и GRU получают больший
#: голос, слабые на малых данных LSA и Doc2Vec — меньший.
DEFAULT_ENSEMBLE_WEIGHTS: Dict[str, float] = {
    "nb": 2.0,
    "lsa": 1.0,
    "doc2vec": 0.7,
    "cnn": 1.0,
    "gru": 2.0,
}

#: Человекочитаемые названия интентов (для отчётов и подсказок).
INTENT_TITLES: Dict[str, str] = {
    "greeting": "приветствие",
    "goodbye": "прощание",
    "thanks": "благодарность",
    "capabilities": "возможности",
    "denoising": "шумоподавление",
    "interpolation": "интерполяция",
    "recommend": "рекомендация метода",
    "compare": "сравнение подходов",
    "metric": "метрики качества",
    "demo": "демонстрация",
    "data": "подготовка данных",
    "limitations": "ограничения",
    "custom": "адаптация к своим данным",
}


def _softmax(values: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(values, dtype=np.float64) / max(1e-6, float(temperature))
    scaled = scaled - float(np.max(scaled))
    exponents = np.exp(scaled)
    total = float(np.sum(exponents))
    return exponents / total if total > 0 else np.full_like(exponents, 1.0 / len(exponents))


@dataclass
class IntentPrediction:
    """Результат распознавания запроса."""

    intent: str
    confidence: float
    scores: Dict[str, float] = field(default_factory=dict)
    analyzer: str = "ensemble"
    slots: Dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return {
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "analyzer": self.analyzer,
            "slots": dict(self.slots),
            "scores": dict(self.scores),
        }


# --------------------------------------------------------------------------- #
# Данные
# --------------------------------------------------------------------------- #

def load_dialogues(path: Path) -> Tuple[List[str], List[str], List[Dict[str, str]]]:
    """Прочитать JSONL с репликами: тексты, интенты, слоты."""
    import json

    texts: List[str] = []
    labels: List[str] = []
    slots: List[Dict[str, str]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            text = str(record.get("text", "")).strip()
            intent = str(record.get("intent", "")).strip()
            if not text or intent not in INTENTS:
                raise ValueError(f"{path}:{line_number}: неизвестный интент или пустой текст")
            texts.append(text)
            labels.append(intent)
            slots.append(dict(record.get("slots", {})))
    return texts, labels, slots


# --------------------------------------------------------------------------- #
# Слоты
# --------------------------------------------------------------------------- #

class SlotExtractor:
    """Извлечение слотов по словарю синонимов и основам слов.

    Это не шаблонная генерация, а разбор запроса: найденные значения лишь
    обусловливают поиск и ранжирование ответа. Словарь покрывает методы,
    метрики, типы шума, характер пропуска и задачу.
    """

    #: Слот -> {значение: список основ}.
    GAZETTEER: Dict[str, Dict[str, Tuple[str, ...]]] = {
        "task": {
            "denoising": ("шум", "денойз", "denois", "подав", "очист", "помех", "зашум"),
            "interpolation": ("пропуск", "интерпол", "interpol", "трасс", "дыр", "восстанов", "заполн"),
        },
        "method": {
            "mssa": ("mssa", "cadzow", "кадзов", "низкоранг", "ганкел"),
            "pocs": ("pocs", "покс"),
            "radon": ("radon", "радон"),
            "curvelet": ("curvelet", "кёрвлет", "курвлет"),
            "fx": ("f-x", "fx", "spitz", "gulunay", "шпиц", "предсказан"),
            "ldm": ("ldm", "диффуз", "diffusion", "repaint", "латентн"),
            "vae": ("vae", "автоэнкодер", "вариационн"),
            "unet": ("unet", "u-net", "юнет", "свёрточ", "сверточ"),
            "sfm": ("sfm", "vit", "vision transformer", "трансформер", "mae"),
            "median": ("median", "медиан"),
            "linear": ("linear", "линейн", "нулев", "zero-fill"),
            "wavelet": ("wavelet", "вейвлет", "curvelet-порог"),
            "pwd": ("pwd", "наклон"),
            "nmo": ("nmo", "вынос"),
        },
        "noise": {
            "random": ("случайн", "некоррелир", "гаусс", "белый шум"),
            "coherent": ("когерент", "кратн", "регулярн помех", "линейн помех"),
            "spike": ("выброс", "импульс", "spike"),
            "swell": ("волнен", "swell", "морск"),
        },
        "gap": {
            "narrow": ("узк", "одиночн", "одну трасс", "1-3", "тонк"),
            "wide": ("широк", "протяж", "блок", "подряд", "дыр больш"),
            "regular": ("регулярн", "децимац", "равномерн", "сетк"),
            "random": ("случайн пропуск", "нерегулярн"),
        },
        "metric": {
            "snr": ("snr", "сигнал-шум", "отношение сигнал"),
            "rmse": ("rmse", "среднеквадратичн", "ошибк"),
            "mse": ("mse", "mse-ошибк"),
            "ssim": ("ssim", "структурн сходств"),
            "edge": ("edge", "сшивк", "соседн"),
            "fidelity": ("fidelity", "верност", "эталон"),
            "nrms": ("nrms", "повторяемост", "4d-разност"),
        },
        "data": {
            "2d": ("2d", "разрез", "двумерн"),
            "3d": ("3d", "куб", "трёхмерн", "объём"),
            "segy": ("segy", "полев", "файл"),
        },
    }

    def __init__(self, gazetteer: Optional[Dict[str, Dict[str, Tuple[str, ...]]]] = None):
        self.gazetteer = gazetteer or self.GAZETTEER

    def extract(self, text: str) -> Dict[str, str]:
        """Вернуть найденные слоты ``{имя: значение}``."""
        lemmas = lemma_tokens(text)
        joined = " ".join(lemmas)
        slots: Dict[str, str] = {}
        for slot, values in self.gazetteer.items():
            for value, stems in values.items():
                if any(stem in joined for stem in stems):
                    slots[slot] = value
                    break
        return slots

    def describe(self, slots: Dict[str, str]) -> str:
        """Короткое описание слотов для отладки и логов."""
        if not slots:
            return "слоты не найдены"
        return ", ".join(f"{key}={value}" for key, value in sorted(slots.items()))


# --------------------------------------------------------------------------- #
# Базовый класс
# --------------------------------------------------------------------------- #

class BaseIntentClassifier:
    """Общий интерфейс классификаторов интентов."""

    name = "base"

    def __init__(self) -> None:
        self.intents: List[str] = []
        self.is_fitted = False

    def _prepare(self, labels: Sequence[str]) -> None:
        self.intents = list(INTENTS)
        missing = sorted(set(labels) - set(self.intents))
        if missing:
            raise ValueError(f"неизвестные интенты: {missing}")
        self.is_fitted = True

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "BaseIntentClassifier":
        raise NotImplementedError

    def predict_proba(self, text: str) -> np.ndarray:
        raise NotImplementedError

    def predict(self, text: str) -> IntentPrediction:
        if not self.is_fitted:
            raise RuntimeError("классификатор не обучен: вызовите fit()")
        probabilities = np.asarray(self.predict_proba(text), dtype=np.float64)
        probabilities = probabilities / max(1e-12, probabilities.sum())
        best = int(np.argmax(probabilities))
        scores = {intent: round(float(probability), 4) for intent, probability in zip(self.intents, probabilities)}
        return IntentPrediction(
            intent=self.intents[best],
            confidence=float(probabilities[best]),
            scores=scores,
            analyzer=self.name,
        )


# --------------------------------------------------------------------------- #
# Наивный Байес (lab_1)
# --------------------------------------------------------------------------- #

class NaiveBayesIntent(BaseIntentClassifier):
    """Мультиномиальный Байес на леммах с лапласовым сглаживанием."""

    name = "nb"

    def __init__(self, alpha: float = 0.4):
        super().__init__()
        self.alpha = float(alpha)
        self.vocabulary: Dict[str, int] = {}
        self.log_prior = np.zeros(0)
        self.log_likelihood = np.zeros((0, 0))

    def _terms(self, text: str) -> List[str]:
        return lemma_tokens(text) or ["<empty>"]

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "NaiveBayesIntent":
        self._prepare(labels)
        terms = [self._terms(text) for text in texts]
        vocab = sorted({term for row in terms for term in row})
        self.vocabulary = {term: index for index, term in enumerate(vocab)}
        n_classes = len(self.intents)
        counts = np.zeros((n_classes, len(vocab)), dtype=np.float64)
        priors = np.zeros(n_classes, dtype=np.float64)
        for row, label in zip(terms, labels):
            class_index = self.intents.index(label)
            priors[class_index] += 1
            for term in row:
                counts[class_index, self.vocabulary[term]] += 1
        self.log_prior = np.log(np.maximum(priors, 1.0)) - math.log(max(1.0, float(len(labels))))
        smoothed = counts + self.alpha
        self.log_likelihood = np.log(smoothed) - np.log(smoothed.sum(axis=1, keepdims=True))
        return self

    def predict_proba(self, text: str) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("классификатор не обучен: вызовите fit()")
        scores = np.array(self.log_prior, dtype=np.float64)
        for term in set(self._terms(text)):
            index = self.vocabulary.get(term)
            if index is not None:
                scores += self.log_likelihood[:, index]
        return _softmax(scores)


# --------------------------------------------------------------------------- #
# LSA (lab_2)
# --------------------------------------------------------------------------- #

class LsaIntent(BaseIntentClassifier):
    """TF-IDF + усечённое SVD; класс определяется по косинусу до центроида."""

    name = "lsa"

    def __init__(self, dim: int = 48, temperature: float = 0.08):
        super().__init__()
        self.dim = int(dim)
        self.temperature = float(temperature)
        self.index: Optional[TfidfIndex] = None
        self.components = np.zeros((0, 0), dtype=np.float32)
        self.centroids = np.zeros((0, 0), dtype=np.float32)

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-9)

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "LsaIntent":
        self._prepare(labels)
        self.index = TfidfIndex().fit(texts)
        matrix = self.index.matrix
        max_dim = max(1, min(self.dim, matrix.shape[0] - 1, matrix.shape[1]))
        u, singular, vt = np.linalg.svd(matrix, full_matrices=False)
        self.components = vt[:max_dim].T.astype(np.float32)
        embedded = self._normalize((matrix @ self.components).astype(np.float32))
        centroids = np.zeros((len(self.intents), max_dim), dtype=np.float32)
        for class_index, intent in enumerate(self.intents):
            rows = [i for i, label in enumerate(labels) if label == intent]
            if rows:
                centroids[class_index] = embedded[rows].mean(axis=0)
        self.centroids = self._normalize(centroids)
        return self

    def predict_proba(self, text: str) -> np.ndarray:
        if not self.is_fitted or self.index is None:
            raise RuntimeError("классификатор не обучен: вызовите fit()")
        vector = self.index.transform([text])[0] @ self.components
        vector = vector / max(1e-9, float(np.linalg.norm(vector)))
        return _softmax(self.centroids @ vector, temperature=self.temperature)


# --------------------------------------------------------------------------- #
# Doc2Vec (lab_3)
# --------------------------------------------------------------------------- #

class Doc2VecIntent(BaseIntentClassifier):
    """PV-DBOW: вектор документа предсказывает его слова (полный softmax)."""

    name = "doc2vec"

    def __init__(self, dim: int = 48, epochs: int = 60, lr: float = 0.05, seed: int = 42):
        super().__init__()
        self.dim = int(dim)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.vocabulary: Dict[str, int] = {}
        self.word_embeddings = np.zeros((0, 0), dtype=np.float32)
        self.centroids = np.zeros((0, 0), dtype=np.float32)

    def _encode(self, text: str) -> List[int]:
        return [
            self.vocabulary[term]
            for term in lemma_tokens(text)
            if term in self.vocabulary
        ]

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "Doc2VecIntent":
        self._prepare(labels)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        terms = [[term for term in lemma_tokens(text)] for text in texts]
        vocabulary = sorted({term for row in terms for term in row})
        self.vocabulary = {term: index for index, term in enumerate(vocabulary)}
        n_words = len(vocabulary)
        if n_words == 0:
            raise ValueError("пустой словарь: нечего обучать")
        n_docs = len(texts)
        doc_vectors = torch.nn.Embedding(n_docs, self.dim)
        word_vectors = torch.nn.Embedding(n_words, self.dim)
        nn.init.uniform_(doc_vectors.weight, -0.5 / self.dim, 0.5 / self.dim)
        nn.init.zeros_(word_vectors.weight)
        optimizer = torch.optim.Adam(list(doc_vectors.parameters()) + list(word_vectors.parameters()), lr=self.lr)
        doc_ids = torch.arange(n_docs)
        encoded = [
            torch.tensor([self.vocabulary[term] for term in row] or [0], dtype=torch.long)
            for row in terms
        ]
        for _ in range(self.epochs):
            optimizer.zero_grad()
            context = doc_vectors(doc_ids)
            loss = torch.zeros((), dtype=torch.float32)
            for row, word_ids in zip(context, encoded):
                logits = row @ word_vectors.weight.t()
                loss = loss + F.cross_entropy(
                    logits.unsqueeze(0).expand(word_ids.size(0), -1), word_ids
                )
            loss = loss / max(1, n_docs)
            loss.backward()
            optimizer.step()
        self.word_embeddings = word_vectors.weight.detach().numpy().astype(np.float32)
        doc_matrix = doc_vectors.weight.detach().numpy().astype(np.float32)
        centroids = np.zeros((len(self.intents), self.dim), dtype=np.float32)
        for class_index, intent in enumerate(self.intents):
            rows = [i for i, label in enumerate(labels) if label == intent]
            if rows:
                centroids[class_index] = doc_matrix[rows].mean(axis=0)
        norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        self.centroids = centroids / np.maximum(norms, 1e-9)
        return self

    def predict_proba(self, text: str) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("классификатор не обучен: вызовите fit()")
        ids = self._encode(text)
        if ids:
            vector = self.word_embeddings[ids].mean(axis=0)
        else:
            vector = np.zeros(self.dim, dtype=np.float32)
        vector = vector / max(1e-9, float(np.linalg.norm(vector)))
        return _softmax(self.centroids @ vector, temperature=0.1)


# --------------------------------------------------------------------------- #
# CNN / GRU (lab_4)
# --------------------------------------------------------------------------- #

class NeuralIntent(BaseIntentClassifier):
    """Нейросетевой классификатор на архитектуре `lab_4` (CNN или GRU)."""

    def __init__(self, kind: str = "cnn", epochs: int = 90, lr: float = 0.01,
                 max_len: int = 14, seed: int = 42):
        super().__init__()
        if kind not in {"cnn", "gru"}:
            raise ValueError("kind должен быть 'cnn' или 'gru'")
        self.kind = kind
        self.name = kind
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.max_len = int(max_len)
        self.seed = int(seed)
        self.vocabulary: Dict[str, int] = {}
        self.model: Optional[nn.Module] = None

    def _encode(self, text: str) -> Tuple[List[int], int]:
        ids = [self.vocabulary[term] for term in lemma_tokens(text) if term in self.vocabulary]
        ids = ids[: self.max_len] or [0]
        return ids, len(ids)

    def _batch(self, texts: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        rows = [self._encode(text) for text in texts]
        width = max(4, max(len(ids) for ids, _ in rows))
        tokens = torch.zeros((len(rows), width), dtype=torch.long)
        lengths = torch.zeros((len(rows),), dtype=torch.long)
        for row, (ids, length) in enumerate(rows):
            tokens[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            lengths[row] = max(1, length)
        return tokens, lengths

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "NeuralIntent":
        self._prepare(labels)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        terms = [[term for term in lemma_tokens(text)] for text in texts]
        vocabulary = sorted({term for row in terms for term in row})
        self.vocabulary = {term: index + 1 for index, term in enumerate(vocabulary)}
        vocab_size = len(vocabulary) + 1
        if self.kind == "cnn":
            model: nn.Module = TextCNN(
                vocab_size=vocab_size,
                embedding_dim=64,
                num_filters=64,
                kernel_sizes=(2, 3, 4),
                num_classes=len(self.intents),
                dropout=0.2,
            )
        else:
            model = GRUEncoder(
                vocab_size=vocab_size,
                embedding_dim=64,
                hidden_dim=64,
                num_layers=1,
                num_classes=len(self.intents),
                dropout=0.2,
                bidirectional=True,
            )
        self.model = model
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        tokens, lengths = self._batch(texts)
        targets = torch.tensor([self.intents.index(label) for label in labels], dtype=torch.long)
        model.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            logits = model(tokens, lengths)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
        model.eval()
        self.train_loss = float(loss.detach())
        return self

    def predict_proba(self, text: str) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            raise RuntimeError("классификатор не обучен: вызовите fit()")
        tokens, lengths = self._batch([text])
        with torch.no_grad():
            logits = self.model(tokens, lengths)[0].numpy()
        return _softmax(logits)


# --------------------------------------------------------------------------- #
# Ансамбль
# --------------------------------------------------------------------------- #

class IntentEnsemble:
    """Ансамбль классификаторов интентов с усреднением вероятностей.

    :param analyzers: имена моделей; по умолчанию все пять.
    :param weights: веса моделей (по умолчанию равные).
    """

    def __init__(self, analyzers: Optional[Sequence[str]] = None,
                 weights: Optional[Dict[str, float]] = None):
        self.analyzers = tuple(analyzers or ("nb", "lsa", "doc2vec", "cnn", "gru"))
        self.models: Dict[str, BaseIntentClassifier] = {}
        self.weights = dict(
            weights or {name: DEFAULT_ENSEMBLE_WEIGHTS.get(name, 1.0) for name in self.analyzers}
        )
        self.slot_extractor = SlotExtractor()
        self.intents = list(INTENTS)

    def _make(self, name: str) -> BaseIntentClassifier:
        if name == "nb":
            return NaiveBayesIntent()
        if name == "lsa":
            return LsaIntent()
        if name == "doc2vec":
            return Doc2VecIntent()
        if name in {"cnn", "gru"}:
            return NeuralIntent(kind=name)
        raise ValueError(f"неизвестный анализатор: {name}")

    @property
    def is_fitted(self) -> bool:
        return bool(self.models) and all(model.is_fitted for model in self.models.values())

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "IntentEnsemble":
        """Обучить все модели ансамбля и проверить, что интенты известны."""
        unknown = sorted(set(labels) - set(INTENTS))
        if unknown:
            raise ValueError(f"неизвестные интенты: {unknown}")
        self.models = {}
        for name in self.analyzers:
            model = self._make(name)
            self.models[name] = model.fit(texts, labels)
        return self

    def _probabilities(self, text: str) -> Dict[str, np.ndarray]:
        return {name: model.predict_proba(text) for name, model in self.models.items()}

    def predict(self, text: str, analyzer: Optional[str] = None,
                with_slots: bool = True) -> IntentPrediction:
        """Распознать интент; ``analyzer`` позволяет выбрать одну модель."""
        if not self.models:
            raise RuntimeError("ансамбль не обучен: вызовите fit()")
        slots = self.slot_extractor.extract(text) if with_slots else {}
        if analyzer is not None:
            model = self.models.get(analyzer)
            if model is None:
                raise ValueError(f"анализатор {analyzer!r} не входит в ансамбль")
            prediction = model.predict(text)
            prediction.slots = slots
            return prediction
        total = np.zeros(len(INTENTS), dtype=np.float64)
        weight_sum = 0.0
        per_model: Dict[str, float] = {}
        for name, probabilities in self._probabilities(text).items():
            weight = float(self.weights.get(name, 1.0))
            total += weight * probabilities
            weight_sum += weight
            per_model[name] = self.intents[int(np.argmax(probabilities))]
        total /= max(1e-9, weight_sum)
        best = int(np.argmax(total))
        scores = {intent: round(float(probability), 4) for intent, probability in zip(self.intents, total)}
        return IntentPrediction(
            intent=self.intents[best],
            confidence=float(total[best]),
            scores=scores,
            analyzer="ensemble",
            slots=slots,
        )

    def evaluate(self, texts: Sequence[str], labels: Sequence[str]) -> Dict[str, object]:
        """Точность каждой модели и ансамбля на размеченном наборе."""
        if not self.models:
            raise RuntimeError("ансамбль не обучен: вызовите fit()")
        result: Dict[str, object] = {"n": len(texts), "accuracy": {}, "macro_f1": {}}
        gold = list(labels)
        for name, model in self.models.items():
            predicted = [model.predict(text).intent for text in texts]
            result["accuracy"][name] = round(float(np.mean([p == g for p, g in zip(predicted, gold)])), 4)
            result["macro_f1"][name] = round(_macro_f1(predicted, gold, INTENTS), 4)
        predicted = [self.predict(text, with_slots=False).intent for text in texts]
        result["accuracy"]["ensemble"] = round(float(np.mean([p == g for p, g in zip(predicted, gold)])), 4)
        result["macro_f1"]["ensemble"] = round(_macro_f1(predicted, gold, INTENTS), 4)
        result["confusion"] = _confusion(predicted, gold)
        result["errors"] = [
            {"text": text, "gold": gold_item, "predicted": predicted_item}
            for text, gold_item, predicted_item in zip(texts, gold, predicted)
            if gold_item != predicted_item
        ]
        return result

    # ------------------------------------------------------------------ #
    # Персистенция
    # ------------------------------------------------------------------ #

    def save(self, path: Path) -> Path:
        """Сохранить ансамбль вместе с векторами и весами сетей."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "analyzers": self.analyzers,
                "weights": self.weights,
                "models": self.models,
                "intents": self.intents,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "IntentEnsemble":
        """Загрузить ансамбль, сохранённый :meth:`save`."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        ensemble = cls(analyzers=payload["analyzers"], weights=payload["weights"])
        ensemble.models = payload["models"]
        ensemble.intents = payload.get("intents", list(INTENTS))
        return ensemble


def _macro_f1(predicted: Sequence[str], gold: Sequence[str], labels: Sequence[str]) -> float:
    scores = []
    for label in labels:
        tp = sum(1 for p, g in zip(predicted, gold) if p == label and g == label)
        fp = sum(1 for p, g in zip(predicted, gold) if p == label and g != label)
        fn = sum(1 for p, g in zip(predicted, gold) if p != label and g == label)
        if tp + fp + fn == 0:
            continue
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        scores.append(2 * precision * recall / max(1e-9, precision + recall))
    return float(np.mean(scores)) if scores else 0.0


def _confusion(predicted: Sequence[str], gold: Sequence[str]) -> Dict[str, Dict[str, int]]:
    matrix: Dict[str, Dict[str, int]] = {}
    for expected, actual in zip(gold, predicted):
        matrix.setdefault(expected, {})
        matrix[expected][actual] = matrix[expected].get(actual, 0) + 1
    return matrix

# -*- coding: utf-8 -*-
"""Генерация ответа без шаблонов: поиск, LSTM, sequence-to-sequence и ранжирование.

Основной генератор ассистента **не использует шаблоны**. Он собирает несколько
кандидатов ответа разными способами и выбирает лучший по прозрачной функции
оценки:

* ``retrieval`` — лучшее предложение корпуса знаний, найденное TF-IDF-поиском
  с учётом интента и слотов (retrieval-based generation);
* ``fusion`` — два лучших предложения из разных документов (extractive fusion);
* ``lstm`` — продолжение запроса LSTM-языковой моделью из `lab_5`,
  обусловленной интентом и ограниченной n-граммами корпуса;
* ``seq2seq`` — ответ, порождённый LSTM-энкодером и декодером с вниманием из
  `lab_5` (обучен на парах «вопрос → ответ»).

Кандидаты оцениваются по шести признакам: релевантность запросу, заземлённость
на корпус, соответствие интенту, гладкость языковой модели, уникальность и
завершённость. Такой гибрид остаётся генеративным (LSTM и seq2seq реально
порождают текст), но не выдаёт выдуманных фактов, потому что поиск и
ранжирование опираются на корпус.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._lab5 import (
    BOS,
    EOS,
    PAD,
    UNK,
    LSTMLanguageModel,
    Seq2SeqLSTM,
    build_vocabulary,
    decode_ids,
    encode_tokens,
    format_tokens_as_text,
    pad_token_sequences,
)
from .knowledge import KnowledgeBase, Retrieved
from .text import content_lemmas, detokenize, lemma_tokens, word_tokens

__all__ = [
    "SOCIAL_INTENTS",
    "ResponseCandidate",
    "Response",
    "SemanticResponder",
    "NOT_FITTED_MESSAGE",
]

#: Интенты, на которые отвечают готовые реплики корпуса, а не поиск по знаниям.
SOCIAL_INTENTS = frozenset({"greeting", "goodbye", "thanks", "capabilities", "fallback", "clarify_task", "clarify_method", "offer_demo", "confirm"})

NOT_FITTED_MESSAGE = "генератор не обучен: вызовите fit() или загрузите модель"

#: Веса признаков ранжирования (сумма = 1).
DEFAULT_WEIGHTS: Dict[str, float] = {
    "relevance": 0.30,
    "grounding": 0.22,
    "intent_fit": 0.18,
    "fluency": 0.12,
    "uniqueness": 0.08,
    "completeness": 0.10,
}


@dataclass
class ResponseCandidate:
    """Кандидат ответа с режимом генерации и оценками."""

    text: str
    mode: str
    score: float = 0.0
    features: Dict[str, float] = field(default_factory=dict)
    sources: List[str] = field(default_factory=list)
    intent_fit: float = 0.5

    def as_dict(self) -> Dict[str, object]:
        return {
            "text": self.text,
            "mode": self.mode,
            "score": round(self.score, 4),
            "features": {key: round(value, 4) for key, value in self.features.items()},
            "sources": list(self.sources),
        }


@dataclass
class Response:
    """Ответ ассистента: лучший кандидат и все рассмотренные варианты."""

    text: str
    mode: str
    score: float
    features: Dict[str, float] = field(default_factory=dict)
    candidates: List[ResponseCandidate] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {
            "text": self.text,
            "mode": self.mode,
            "score": round(self.score, 4),
            "features": {key: round(value, 4) for key, value in self.features.items()},
            "sources": list(self.sources),
            "candidates": [candidate.as_dict() for candidate in self.candidates],
        }


class SemanticResponder:
    """Гибридный генератор ответов на основе корпуса знаний.

    :param kb: корпус знаний (может быть расширен пользовательскими данными).
    :param seed: зерно случайности; при одном зерне обучение и генерация
        воспроизводимы.
    """

    MODEL_VERSION = 1

    def __init__(self, kb: KnowledgeBase, seed: int = 42, max_len: int = 22,
                 seq_max_len: int = 30, weights: Optional[Dict[str, float]] = None):
        self.kb = kb
        self.seed = int(seed)
        self.max_len = int(max_len)
        self.seq_max_len = int(seq_max_len)
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self._reset()

    def _reset(self) -> None:
        self.vocabulary: Dict[str, int] = {}
        self.reverse_vocabulary: Dict[int, str] = {}
        self.lm: Optional[LSTMLanguageModel] = None
        self.seq2seq: Optional[Seq2SeqLSTM] = None
        self.topic_to_index: Dict[str, int] = {}
        self.bigram_next: Dict[str, set] = {}
        self.trigram_next: Dict[Tuple[str, str], set] = {}
        self.metrics: Dict[str, object] = {}
        self.history: Dict[str, List[float]] = {"lm": [], "seq": []}
        self._lemma_cache: Dict[str, set] = {}
        self._corpus_lemmas: set = set()
        self._is_fitted = False

    # ------------------------------------------------------------------ #
    # Обучение
    # ------------------------------------------------------------------ #

    def _corpus(self) -> List[Tuple[str, str]]:
        """Пары «предложение — интент» из корпуса знаний и социальных реплик."""
        from .nlu import INTENTS

        intents = list(INTENTS)
        items: List[Tuple[str, str]] = []
        for sentence, document in self.kb.sentence_records():
            if document.task in {"denoising", "interpolation"}:
                topic = document.task
            else:
                topic = next(
                    (intent for intent in document.intents if intent not in {"capabilities", "compare"}),
                    "capabilities",
                )
            items.append((sentence, topic))
        for intent, text in self.kb.social:
            if intent in intents:
                items.append((text, intent))
        return items

    def _build_ngrams(self, sequences: Sequence[Sequence[str]]) -> None:
        self.bigram_next = {}
        self.trigram_next = {}
        for tokens in sequences:
            for first, second in zip(tokens, tokens[1:]):
                self.bigram_next.setdefault(first, set()).add(second)
            for first, second, third in zip(tokens, tokens[1:], tokens[2:]):
                self.trigram_next.setdefault((first, second), set()).add(third)

    def fit(self, pairs_path: Optional[Path] = None, lm_epochs: int = 45,
            seq_epochs: int = 60, lr: float = 0.01) -> "SemanticResponder":
        """Обучить языковую модель, seq2seq и построить n-граммы корпуса."""
        from .nlu import INTENTS

        started = time.time()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        corpus = self._corpus()
        if len(corpus) < 10:
            raise ValueError("слишком маленький корпус для обучения генератора")
        filtered = []
        for text, topic in corpus:
            tokens = word_tokens(text)
            if len(tokens) >= 3:
                filtered.append((tokens, topic))
        sequences = [tokens for tokens, _ in filtered]
        self.vocabulary = build_vocabulary(sequences)
        self.reverse_vocabulary = {index: token for token, index in self.vocabulary.items()}
        self._build_ngrams(sequences)
        self._corpus_lemmas = {lemma for tokens in sequences for lemma in lemma_tokens(" ".join(tokens))}

        self.topic_to_index = {intent: index + 1 for index, intent in enumerate(INTENTS)}
        topics = [self.topic_to_index.get(topic, 0) for _, topic in filtered]

        self.lm = LSTMLanguageModel(
            vocab_size=len(self.vocabulary),
            embedding_dim=64,
            hidden_dim=128,
            num_layers=2,
            dropout=0.15,
            n_topics=len(INTENTS),
            topic_dim=16,
        )
        inputs = [encode_tokens(tokens, self.vocabulary, add_bos=True) for tokens in sequences]
        targets = [encode_tokens(tokens, self.vocabulary, add_eos=True) for tokens in sequences]
        tokens_tensor, _ = pad_token_sequences(inputs)
        target_tensor, _ = pad_token_sequences(targets)
        topic_tensor = torch.tensor(topics[: tokens_tensor.size(0)], dtype=torch.long)
        optimizer = torch.optim.Adam(self.lm.parameters(), lr=lr)
        self.lm.train()
        lm_loss = 0.0
        self.history = {"lm": [], "seq": []}
        for _ in range(int(lm_epochs)):
            optimizer.zero_grad()
            logits, _ = self.lm(tokens_tensor, topic_tensor)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                target_tensor.reshape(-1),
                ignore_index=PAD,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.lm.parameters(), 5.0)
            optimizer.step()
            lm_loss = float(loss.detach())
            self.history["lm"].append(round(lm_loss, 4))
        self.lm.eval()

        # --- sequence-to-sequence ---
        pairs = self._load_pairs(pairs_path)
        self.seq2seq = Seq2SeqLSTM(
            vocab_size=len(self.vocabulary),
            embedding_dim=64,
            hidden_dim=96,
            num_layers=1,
            dropout=0.1,
            n_topics=len(INTENTS),
            topic_dim=8,
        )
        source_rows = [
            encode_tokens(word_tokens(pair["query"]), self.vocabulary, add_bos=True, add_eos=True, max_len=16)
            for pair in pairs
        ]
        target_in_rows = [
            encode_tokens(word_tokens(pair["answer"]), self.vocabulary, add_bos=True, max_len=self.seq_max_len)
            for pair in pairs
        ]
        target_out_rows = [
            encode_tokens(word_tokens(pair["answer"]), self.vocabulary, add_eos=True, max_len=self.seq_max_len)
            for pair in pairs
        ]
        source, lengths = pad_token_sequences(source_rows, max_len=16)
        target_in, _ = pad_token_sequences(target_in_rows, max_len=self.seq_max_len)
        target_out, _ = pad_token_sequences(target_out_rows, max_len=self.seq_max_len)
        topic_seq = torch.tensor(
            [self.topic_to_index.get(pair.get("intent", ""), 0) for pair in pairs],
            dtype=torch.long,
        )
        seq_optimizer = torch.optim.Adam(self.seq2seq.parameters(), lr=lr)
        self.seq2seq.train()
        seq_loss = 0.0
        for _ in range(int(seq_epochs)):
            seq_optimizer.zero_grad()
            logits = self.seq2seq(source, lengths, target_in, topic_seq)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                target_out.reshape(-1),
                ignore_index=PAD,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.seq2seq.parameters(), 5.0)
            seq_optimizer.step()
            seq_loss = float(loss.detach())
            self.history["seq"].append(round(seq_loss, 4))
        self.seq2seq.eval()

        self.metrics = {
            "corpus_sentences": len(sequences),
            "vocabulary": len(self.vocabulary),
            "pairs": len(pairs),
            "lm_loss": round(lm_loss, 4),
            "lm_ppl": round(math.exp(min(lm_loss, 20.0)), 3),
            "seq_loss": round(seq_loss, 4),
            "train_seconds": round(time.time() - started, 2),
            "seed": self.seed,
        }
        self._is_fitted = True
        return self

    def _load_pairs(self, pairs_path: Optional[Path]) -> List[Dict]:
        path = Path(pairs_path) if pairs_path else Path(__file__).resolve().parents[1] / "data" / "pairs.jsonl"
        if not path.exists():
            return []
        pairs: List[Dict] = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    pairs.append(json.loads(line))
        return [pair for pair in pairs if word_tokens(pair.get("query", "")) and word_tokens(pair.get("answer", ""))]

    # ------------------------------------------------------------------ #
    # Языковая модель
    # ------------------------------------------------------------------ #

    def _topic_for(self, intent: str = "", sources: Optional[Sequence[str]] = None) -> int:
        """Тема для языковой модели: задача документа важнее интента запроса."""
        documents = {document.id: document for document in self.kb.documents}
        for source in sources or ():
            document = documents.get(source)
            if document is not None and document.task in {"denoising", "interpolation"}:
                return self.topic_to_index.get(document.task, 0)
        return self.topic_to_index.get(intent, 0)

    def _lm_logprob(self, text: str, intent: str = "",
                    sources: Optional[Sequence[str]] = None) -> float:
        """Средний логарифм вероятности текста под LSTM-моделью."""
        if self.lm is None:
            return -10.0
        tokens = word_tokens(text)
        if not tokens:
            return -10.0
        encoded = encode_tokens(tokens, self.vocabulary, add_bos=True, add_eos=True)
        tensor, _ = pad_token_sequences([encoded])
        target = tensor.clone()
        target[:, :-1] = tensor[:, 1:]
        target[:, -1] = EOS
        input_tensor = tensor[:, :-1]
        target = target[:, :-1]
        with torch.no_grad():
            topic = torch.tensor(
                [self._topic_for(intent, sources)] * input_tensor.size(0), dtype=torch.long
            )
            logits, _ = self.lm(input_tensor, topic)
            log_probs = F.log_softmax(logits, dim=-1)
            picked = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            mask = target.ne(PAD)
            if mask.sum() == 0:
                return -10.0
            return float(picked.masked_select(mask).mean())

    def perplexity(self, text: str, intent: str = "") -> float:
        """Перплексия текста под языковой моделью (для отчётов)."""
        return float(math.exp(-min(20.0, max(-20.0, self._lm_logprob(text, intent)))))

    def _allowed_next(self, produced: Sequence[str]) -> Optional[set]:
        """Множество допустимых следующих слов по триграмме/биграмме корпуса."""
        if len(produced) >= 2:
            allowed = self.trigram_next.get((produced[-2], produced[-1]))
            if allowed:
                return allowed
        if produced:
            return self.bigram_next.get(produced[-1])
        return None

    def _pick_token(self, logits: torch.Tensor, context: Sequence[str],
                    generated_len: int, min_len: int) -> int:
        """Жадный выбор токена с n-граммными ограничениями.

        ``context`` включает последние слова запроса, поэтому ограничения
        работают и на первом сгенерированном слове.
        """
        masked = logits.clone()
        masked[UNK] = -1e9
        if generated_len < min_len:
            masked[EOS] = -1e9
        if context and context[-1] in self.vocabulary:
            masked[self.vocabulary[context[-1]]] = -1e9
        allowed = self._allowed_next(context)
        if allowed:
            allowed_ids = [self.vocabulary[word] for word in allowed if word in self.vocabulary]
            if allowed_ids:
                mask = torch.full_like(masked, -1e9)
                mask[torch.tensor(allowed_ids, dtype=torch.long)] = 0.0
                masked = masked + mask
        return int(torch.argmax(masked).item())

    def generate_lstm(self, prompt: str, intent: str = "", min_len: int = 5) -> str:
        """Продолжить запрос LSTM-моделью (условная генерация по интенту)."""
        if self.lm is None:
            raise RuntimeError(NOT_FITTED_MESSAGE)
        topic = torch.tensor([self.topic_to_index.get(intent, 0)], dtype=torch.long)
        state = None
        prompt_tokens = [token for token in word_tokens(prompt) if token in self.vocabulary][:8]
        produced: List[str] = []
        current = BOS
        with torch.no_grad():
            if prompt_tokens:
                for token in prompt_tokens[:-1]:
                    index = self.vocabulary.get(token, UNK)
                    _, state = self.lm.step(torch.tensor([index]), topic, state)
                current = self.vocabulary.get(prompt_tokens[-1], BOS)
            context = list(prompt_tokens[-2:])
            for _ in range(self.max_len):
                logits, state = self.lm.step(torch.tensor([current]), topic, state)
                current = self._pick_token(logits[0], context, len(produced), min_len)
                if current == EOS:
                    break
                word = self.reverse_vocabulary.get(current)
                if word:
                    produced.append(word)
                    context.append(word)
        if not produced:
            return ""
        return detokenize(produced)

    def generate_seq2seq(self, query: str) -> str:
        """Породить ответ seq2seq-моделью с ограничениями корпуса."""
        if self.seq2seq is None:
            raise RuntimeError(NOT_FITTED_MESSAGE)
        source = encode_tokens(word_tokens(query), self.vocabulary, add_bos=True, add_eos=True, max_len=16)
        tensor, lengths = pad_token_sequences([source])
        topic = torch.tensor([0], dtype=torch.long)
        with torch.no_grad():
            encoder_outputs, hidden, cell, mask = self.seq2seq.encode(tensor, lengths, topic)
            current = BOS
            produced: List[str] = []
            for _ in range(self.seq_max_len):
                logits, hidden, cell, _ = self.seq2seq.decode_step(
                    torch.tensor([current]), hidden, cell, encoder_outputs, mask, topic
                )
                current = self._pick_token(logits[0], produced, len(produced), min_len=4)
                if current == EOS:
                    break
                word = self.reverse_vocabulary.get(current)
                if word:
                    produced.append(word)
        if not produced:
            return ""
        return detokenize(produced)

    # ------------------------------------------------------------------ #
    # Кандидаты и оценка
    # ------------------------------------------------------------------ #

    #: Слова, с которых предложение плохо читается как самостоятельный ответ.
    ANAPHORA = (
        "такой", "такая", "такое", "такие", "этот", "эта", "это", "эти",
        "однако", "поэтому", "затем", "также", "кроме", "при", "в", "он",
        "она", "они", "его", "её", "их", "результате",
    )

    def _standalone_penalty(self, sentence: str) -> float:
        """Штраф за анафорическое начало: «Такой конвейер...» вне контекста."""
        tokens = word_tokens(sentence)
        if not tokens:
            return 0.15
        first = tokens[0]
        if first in {"такой", "такая", "такое", "такие", "этот", "эта", "это", "эти",
                     "однако", "поэтому", "затем", "также", "кроме", "он", "она", "они"}:
            return 0.25
        if len(tokens) < 5:
            return 0.08
        return 0.0

    def _retrieval_candidates(self, query: str, intent: str,
                              slots: Dict[str, str], confidence: float) -> List[ResponseCandidate]:
        retrieved = self.kb.search(query, intent=intent, slots=slots, k=8)
        candidates: List[ResponseCandidate] = []
        if not retrieved:
            return candidates
        # Сначала выбираем документ, затем — лучшее самостоятельное предложение
        # внутри него. Так ответ остаётся связным абзацем, а не набором обрывков.
        grouped: Dict[str, List[Retrieved]] = {}
        for item in retrieved:
            grouped.setdefault(item.document.id, []).append(item)
        best_doc_id = max(grouped, key=lambda key: max(entry.score for entry in grouped[key]))
        document = grouped[best_doc_id][0].document
        sentence_scores = []
        total = max(1, len(document.sentences))
        meta_question = any(
            marker in query.lower()
            for marker in (
                "что такое", "почему", "зачем", "как работает", "как устроен", "объясни",
                "как восстановить", "как заполнить", "как убрать", "как очистить",
                "как избавиться", "как подготовить", "как выбрать",
                "как добавить", "как расширить", "как подключить", "как обучить",
            )
        )
        for position, sentence in enumerate(document.sentences):
            score = self.kb.sentence_similarity(query, sentence, document) - self._standalone_penalty(sentence)
            score += 0.06 * (1.0 - position / total)  # первые предложения — определения
            if meta_question and position == 0:
                score += 0.12
            sentence_scores.append((score, position, sentence))
        sentence_scores.sort(key=lambda item: (-item[0], item[1]))
        best_score, best_position, best_sentence = sentence_scores[0]
        candidates.append(
            ResponseCandidate(
                text=best_sentence,
                mode="retrieval",
                sources=[document.id],
                intent_fit=1.0 if intent in document.intents else 0.35,
            )
        )
        sentences = document.sentences
        window = sentences[best_position : best_position + 2]
        if len(window) < 2 and best_position > 0:
            window = sentences[best_position - 1 : best_position + 1]
        if len(window) >= 2:
            candidates.append(
                ResponseCandidate(
                    text=" ".join(window),
                    mode="fusion",
                    sources=[document.id],
                    intent_fit=1.0 if intent in document.intents else 0.35,
                )
            )
        # Второй документ нужен, когда запрос затрагивает две темы (например,
        # сравнение методов); его предложение добавляется отдельным кандидатом.
        compare_query = intent == "compare" or "сравн" in query.lower()
        if compare_query:
            for other_id in grouped:
                if other_id == best_doc_id:
                    continue
                other = grouped[other_id][0]
                if other.score < 0.5 * max(entry.score for entry in grouped[best_doc_id]):
                    break
                candidates.append(
                    ResponseCandidate(
                        text=other.sentence,
                        mode="retrieval",
                        sources=[other.document.id],
                        intent_fit=1.0 if intent in other.document.intents else 0.35,
                    )
                )
                break
        return candidates

    def candidates(self, query: str, intent: str, slots: Optional[Dict[str, str]] = None,
                   confidence: float = 1.0) -> List[ResponseCandidate]:
        """Собрать кандидатов всеми нешаблонными способами."""
        if not self._is_fitted:
            raise RuntimeError(NOT_FITTED_MESSAGE)
        slots = slots or {}
        result = self._retrieval_candidates(query, intent, slots, confidence)
        try:
            lstm_text = self.generate_lstm(query, intent)
        except RuntimeError:
            lstm_text = ""
        if len(word_tokens(lstm_text)) >= 3:
            result.append(
                ResponseCandidate(
                    text=lstm_text, mode="lstm", sources=["corpus"],
                    intent_fit=0.4 + 0.4 * confidence,
                )
            )
        try:
            seq_text = self.generate_seq2seq(query)
        except RuntimeError:
            seq_text = ""
        if len(word_tokens(seq_text)) >= 3:
            result.append(
                ResponseCandidate(
                    text=seq_text, mode="seq2seq", sources=["pairs"],
                    intent_fit=0.4 + 0.4 * confidence,
                )
            )
        return result

    def _lemmas(self, text: str) -> set:
        cached = self._lemma_cache.get(text)
        if cached is None:
            cached = set(content_lemmas(text))
            if len(self._lemma_cache) > 2048:
                self._lemma_cache.clear()
            self._lemma_cache[text] = cached
        return cached

    def _slot_coverage(self, text: str, slots: Dict[str, str]) -> float:
        if not slots:
            return 0.5
        lowered = text.lower()
        hits = 0
        for value in slots.values():
            if value and (value in lowered or value in self._lemmas(text)):
                hits += 1
        return hits / max(1, len(slots))

    def evaluate_text(self, text: str, query: str, intent: str,
                      slots: Optional[Dict[str, str]] = None,
                      intent_fit: float = 0.5,
                      sources: Optional[Sequence[str]] = None) -> Tuple[float, Dict[str, float]]:
        """Оценить произвольный текст теми же шестью признаками (для baseline)."""
        slots = slots or {}
        query_lemmas = self._lemmas(query)
        text_lemmas = self._lemmas(text)
        relevance = self.kb.similarity(query, text)
        documents = {document.id: document for document in self.kb.documents}
        for source in sources or ():
            document = documents.get(source)
            if document is not None:
                relevance = max(relevance, self.kb.sentence_similarity(query, text, document))
        if text_lemmas:
            known = len(text_lemmas & self._corpus_lemmas) / len(text_lemmas)
        else:
            known = 0.0
        overlap = len(text_lemmas & query_lemmas) / max(1, len(text_lemmas | query_lemmas))
        grounding = 0.6 * known + 0.25 * overlap + 0.15 * self._slot_coverage(text, slots)
        fluency = math.exp(max(-10.0, self._lm_logprob(text, intent, sources)))
        uniqueness = 1.0 - overlap
        words = word_tokens(text)
        completeness = 1.0 if text.rstrip().endswith((".", "!", "?")) else 0.6
        completeness *= min(1.0, len(words) / 6.0)
        completeness *= 1.0 - self._standalone_penalty(text)
        if len(words) > 45:
            completeness *= 0.7
        features = {
            "relevance": float(relevance),
            "grounding": float(grounding),
            "intent_fit": float(intent_fit),
            "fluency": float(fluency),
            "uniqueness": float(uniqueness),
            "completeness": float(completeness),
        }
        score = sum(self.weights[name] * features[name] for name in self.weights)
        return float(score), features

    def score_candidate(self, candidate: ResponseCandidate, query: str, intent: str,
                        slots: Optional[Dict[str, str]] = None) -> ResponseCandidate:
        """Заполнить оценку и признаки кандидата."""
        score, features = self.evaluate_text(
            candidate.text, query, intent, slots, intent_fit=candidate.intent_fit,
            sources=candidate.sources,
        )
        candidate.score = score
        candidate.features = features
        return candidate

    # ------------------------------------------------------------------ #
    # Публичная генерация
    # ------------------------------------------------------------------ #

    def respond(self, query: str, intent: str = "capabilities",
                slots: Optional[Dict[str, str]] = None,
                confidence: float = 1.0) -> Response:
        """Сгенерировать ответ: социальная реплика или гибридное ранжирование."""
        if not self._is_fitted:
            raise RuntimeError(NOT_FITTED_MESSAGE)
        slots = slots or {}
        if intent in SOCIAL_INTENTS:
            pool = self.kb.social_responses(intent)
            if pool:
                index = sum(ord(char) for char in query) % len(pool)
                candidate = ResponseCandidate(
                    text=pool[index], mode="retrieval", sources=["social"], intent_fit=1.0
                )
                candidate = self.score_candidate(candidate, query, intent, slots)
                return Response(
                    text=candidate.text, mode=candidate.mode, score=candidate.score,
                    features=candidate.features, candidates=[candidate], sources=["social"],
                )
        candidates = [self.score_candidate(item, query, intent, slots)
                      for item in self.candidates(query, intent, slots, confidence)]
        if not candidates:
            fallback_pool = self.kb.social_responses("fallback")
            text = fallback_pool[0] if fallback_pool else "В корпусе нет подходящего ответа."
            candidate = ResponseCandidate(text=text, mode="fallback", intent_fit=0.2)
            candidate = self.score_candidate(candidate, query, intent, slots)
            return Response(
                text=candidate.text, mode=candidate.mode, score=candidate.score,
                features=candidate.features, candidates=[candidate], sources=[],
            )
        candidates.sort(key=lambda item: -item.score)
        best = candidates[0]
        return Response(
            text=best.text, mode=best.mode, score=best.score,
            features=best.features, candidates=candidates, sources=best.sources,
        )

    # ------------------------------------------------------------------ #
    # Персистенция
    # ------------------------------------------------------------------ #

    def save(self, path: Path) -> Path:
        """Сохранить обученный генератор (словарь, веса, n-граммы, метрики)."""
        if not self._is_fitted:
            raise RuntimeError(NOT_FITTED_MESSAGE)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "version": self.MODEL_VERSION,
                "vocabulary": self.vocabulary,
                "topic_to_index": self.topic_to_index,
                "bigram_next": self.bigram_next,
                "trigram_next": self.trigram_next,
                "metrics": self.metrics,
                "history": self.history,
                "seed": self.seed,
                "max_len": self.max_len,
                "seq_max_len": self.seq_max_len,
                "weights": self.weights,
                "lm": self.lm.state_dict() if self.lm is not None else None,
                "seq2seq": self.seq2seq.state_dict() if self.seq2seq is not None else None,
                "corpus_lemmas": self._corpus_lemmas,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: Path, kb: KnowledgeBase) -> "SemanticResponder":
        """Загрузить генератор, сохранённый :meth:`save`."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("version") != cls.MODEL_VERSION:
            raise ValueError("несовместимая версия модели генератора")
        responder = cls(kb, seed=payload.get("seed", 42),
                        max_len=payload.get("max_len", 22),
                        seq_max_len=payload.get("seq_max_len", 30),
                        weights=payload.get("weights"))
        responder.vocabulary = payload["vocabulary"]
        responder.reverse_vocabulary = {index: token for token, index in responder.vocabulary.items()}
        responder.topic_to_index = payload["topic_to_index"]
        responder.bigram_next = payload["bigram_next"]
        responder.trigram_next = payload["trigram_next"]
        responder.metrics = payload.get("metrics", {})
        responder.history = payload.get("history", {"lm": [], "seq": []})
        responder._corpus_lemmas = payload.get("corpus_lemmas", set())
        n_topics = len(responder.topic_to_index)
        responder.lm = LSTMLanguageModel(
            vocab_size=len(responder.vocabulary), embedding_dim=64, hidden_dim=128,
            num_layers=2, dropout=0.15, n_topics=n_topics, topic_dim=16,
        )
        responder.lm.load_state_dict(payload["lm"])
        responder.lm.eval()
        responder.seq2seq = Seq2SeqLSTM(
            vocab_size=len(responder.vocabulary), embedding_dim=64, hidden_dim=96,
            num_layers=1, dropout=0.1, n_topics=n_topics, topic_dim=8,
        )
        responder.seq2seq.load_state_dict(payload["seq2seq"])
        responder.seq2seq.eval()
        responder._is_fitted = True
        return responder

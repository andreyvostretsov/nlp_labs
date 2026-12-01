# -*- coding: utf-8 -*-
"""Текстовые утилиты ассистента: токены, леммы, предложения, детокенизация.

Нормализация полностью переиспользуется из `lab_1` через мост :mod:`._lab5`,
поэтому ассистент видит текст так же, как анализаторы практических работ 1–4.
Для поиска и классификации интентов используются леммы без стоп-слов, а для
языковой модели — словоформы в нижнем регистре: так генерация остаётся
читаемой, а сравнение документов — устойчивым к морфологии.
"""
from __future__ import annotations

import functools
import re
from typing import Iterable, List, Sequence

from ._lab5 import canonical_tokens, format_tokens_as_text, sent_tokenize, tokenize

__all__ = [
    "STOPWORD_LEMMAS",
    "word_tokens",
    "lemma_tokens",
    "content_lemmas",
    "split_sentences",
    "detokenize",
    "normalize_text",
    "looks_like_question",
]

#: Дополнительные служебные леммы, которые не несут темы вопроса.
STOPWORD_LEMMAS = frozenset(
    {
        "можно",
        "нужно",
        "надо",
        "расскажи",
        "рассказать",
        "подскажи",
        "подсказать",
        "объясни",
        "объяснить",
        "покажи",
        "показать",
        "хочу",
        "хотеть",
        "скажи",
        "сказать",
        "пожалуйста",
        "какой",
        "какая",
        "какие",
        "что",
        "чем",
        "как",
        "где",
        "когда",
        "почему",
        "зачем",
        "это",
        "весь",
        "самый",
        "мочь",
        "быть",
        "работать",
        "устроить",
        "устроен",
        "делать",
        "сделать",
        "происходить",
        "получаться",
        "использовать",
        "применять",
    }
)


@functools.lru_cache(maxsize=4096)
def _lemmas_cached(text: str) -> tuple:
    return tuple(canonical_tokens(text))


def normalize_text(text: str) -> str:
    """Схлопнуть пробелы и обрезать края; ``None`` -> пустая строка."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def word_tokens(text: str) -> List[str]:
    """Словоформы в нижнем регистре (для языковой модели)."""
    return tokenize(normalize_text(text))


def lemma_tokens(text: str) -> List[str]:
    """Леммы без стоп-слов (для поиска, TF-IDF и классификаторов)."""
    return list(_lemmas_cached(normalize_text(text)))


def content_lemmas(text: str) -> List[str]:
    """Леммы без стоп-слов и без служебной лексики вопросов."""
    return [lemma for lemma in lemma_tokens(text) if lemma not in STOPWORD_LEMMAS]


def split_sentences(text: str) -> List[str]:
    """Разбить текст на предложения, сохраняя пунктуацию."""
    return sent_tokenize(normalize_text(text))


def detokenize(tokens: Sequence[str]) -> str:
    """Собрать читаемое предложение из словоформ (заглавная буква и точка)."""
    return format_tokens_as_text(tokens)


def looks_like_question(text: str) -> bool:
    """Есть ли в тексте вопросительный знак или вопросительное слово."""
    normalized = normalize_text(text).lower()
    if not normalized:
        return False
    if "?" in normalized:
        return True
    return bool(
        re.search(
            r"\b(что|как|какой|какая|какие|чем|где|когда|почему|зачем|можно ли|стоит ли)\b",
            normalized,
        )
    )


def unique_preserving_order(items: Iterable[str]) -> List[str]:
    """Убрать повторы, сохранив порядок (полезно для ключевых понятий)."""
    seen = set()
    result: List[str] = []
    for item in items:
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result

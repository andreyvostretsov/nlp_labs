# -*- coding: utf-8 -*-
"""Мост к результатам `lab_5` и `lab_1` (см. `INTERFACES.md` §1).

`lab_6` переиспользует:

* LSTM-языковую модель и sequence-to-sequence из `lab_5` — это готовые
  генераторы осмысленного текста, обученные в практической работе №5;
* токенизацию, разбиение на предложения и лемматизацию из `lab_1` — единый
  конвейер нормализации для всего проекта.

Обращение к предыдущим работам идёт только через этот модуль, поэтому
зависимости видны в одном месте и не расползаются по коду ассистента.
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from lab_5.src.generators import (  # noqa: E402,F401
    BOS,
    EOS,
    FIRST_WORD_INDEX,
    PAD,
    SPECIAL_TOKENS,
    UNK,
    BahdanauAttention,
    LSTMLanguageModel,
    Seq2SeqLSTM,
    build_vocabulary,
    decode_ids,
    encode_tokens,
    format_tokens_as_text,
    pad_token_sequences,
)
from lab_1.src.normalization import canonical_tokens  # noqa: E402,F401
from lab_1.src.tokenizer import sent_tokenize, tokenize  # noqa: E402,F401
from lab_4.src.models import GRUEncoder, TextCNN  # noqa: E402,F401

__all__ = [
    "BOS",
    "EOS",
    "FIRST_WORD_INDEX",
    "PAD",
    "SPECIAL_TOKENS",
    "UNK",
    "BahdanauAttention",
    "LSTMLanguageModel",
    "Seq2SeqLSTM",
    "build_vocabulary",
    "decode_ids",
    "encode_tokens",
    "format_tokens_as_text",
    "pad_token_sequences",
    "canonical_tokens",
    "sent_tokenize",
    "tokenize",
    "TextCNN",
    "GRUEncoder",
]

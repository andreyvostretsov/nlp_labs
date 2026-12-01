# Интерфейсы лабораторной работы №6

Документ фиксирует контракты диалогового ассистента: форматы данных, публичные
классы, сигнатуры, схему модели и соглашения об ошибках. Внутренние детали
(структура тензоров, порядок кандидатов, конкретные шаблоны) могут меняться, не
нарушая описанных здесь обязательств.

## 1. Переиспользование предыдущих работ

Обращение к `lab_1` … `lab_5` идёт только через мост `lab_6/src/_lab5.py`:

```python
from lab_6.src._lab5 import (
    LSTMLanguageModel, Seq2SeqLSTM,          # lab_5: генераторы
    build_vocabulary, encode_tokens, decode_ids,
    pad_token_sequences, format_tokens_as_text,
    BOS, EOS, PAD, UNK,
    tokenize, sent_tokenize, canonical_tokens,   # lab_1: текст
    TextCNN, GRUEncoder,                     # lab_4: архитектуры
)
```

Правила:

* `lab_6` не импортирует `lab_1`…`lab_5` напрямую нигде, кроме `_lab5.py`;
* `lab_1`…`lab_5` не модифицируются;
* мост добавляет корень проекта в `sys.path`, поэтому пакет работает из корня
  репозитория;
* зависимости при развёртывании: `lab_1`, `lab_4`, `lab_5`, `lab_6`.

## 2. Данные

### 2.1 Корпус знаний (`data/knowledge.jsonl`, `data/custom/*.jsonl`)

Одна JSON-запись на строку:

| Поле | Тип | Обязательное | Смысл |
| --- | --- | --- | --- |
| `id` | str | нет | уникальный идентификатор; при отсутствии генерируется |
| `task` | str | нет | `denoising`, `interpolation`, `general` |
| `title` | str | нет | название документа, участвует в индексе |
| `text` | str | **да** | 2–5 предложений; пустой текст запрещён |
| `tags` | list[str] | нет | свободные метки, участвуют в поиске и слотах |
| `intents` | list[str] | нет | для каких интентов документ релевантен |
| `methods` | list[str] | нет | коды методов (`mssa`, `fx`, `ldm`, …) |
| `metrics` | list[str] | нет | коды метрик (`snr`, `rmse`, `edge`, …) |

`Document.from_record` бросает `ValueError`, если запись не объект или текст
пуст. `KnowledgeBase.add_file` бросает `ValueError` с номером строки при
некорректном JSON.

### 2.2 Социальные реплики (`data/social.jsonl`)

```json
{"intent": "greeting", "text": "Здравствуйте! ..."}
```

Используются как пул готовых ответов для `greeting`, `goodbye`, `thanks`,
`capabilities`, `fallback`, `clarify_task`, `clarify_method`, `offer_demo`,
`confirm`. Это retrieval-пул, а не шаблоны.

### 2.3 Размеченные реплики (`data/dialogues_*.jsonl`)

```json
{"text": "как убрать шум", "intent": "denoising", "slots": {"task": "denoising"}}
```

`slots` может отсутствовать. Интент обязан входить в `INTENTS`, иначе
`load_dialogues` бросает `ValueError` с именем файла и номером строки.

### 2.4 Пары для seq2seq (`data/pairs.jsonl`)

```json
{"query": "что такое snr", "answer": "SNR в децибелах ...", "intent": "metric"}
```

Строятся скриптом `scripts/build_pairs.py` детерминированно: ответ выбирается
из документов с совпадающим интентом и слотами.

### 2.5 Оценочные запросы (`data/eval_queries.jsonl`, `data/custom/eval_queries.jsonl`)

```json
{"query": "...", "intent": "metric", "keywords": ["snr", "децибел"], "expected_ids": ["gen_metric_defs"]}
```

`intent` — золотой интент для оценки генератора, `keywords` — основы для
покрытия, `expected_ids` — ожидаемые документы (используются в отчётах).

## 3. Текст (`lab_6/src/text.py`)

```python
word_tokens(text: str) -> list[str]          # словоформы в нижнем регистре
lemma_tokens(text: str) -> list[str]         # леммы без стоп-слов (+ «данные»)
content_lemmas(text: str) -> list[str]       # леммы без служебных слов вопросов
split_sentences(text: str) -> list[str]      # предложения с пунктуацией
detokenize(tokens: Sequence[str]) -> str     # заглавная буква, пробелы, точка
normalize_text(text: str) -> str             # схлопывание пробелов
looks_like_question(text: str) -> bool
```

`None` и пустая строка дают `[]`/`""`, исключений нет. Лемматизация кешируется
(`lru_cache`), поэтому повторные вызовы дешевы.

## 4. Корпус (`lab_6/src/knowledge.py`)

### `Document`

Замороженный dataclass: `id`, `task`, `title`, `text`, `tags`, `intents`,
`methods`, `metrics`, `source`. Свойство `sentences` возвращает список
предложений (кешируется).

### `TfidfIndex`

* `fit(texts) -> TfidfIndex` — словарь, IDF, матрица;
* `transform(texts) -> np.ndarray` — нормированные TF-IDF-векторы;
* `similarity(query, matrix=None) -> np.ndarray` — косинус ко всем строкам.

Признаки — леммы **и** их пятибуквенные основы: это смягчает морфологическую
несовместимость («восстановить» / «восстанавливает»).

### `KnowledgeBase`

```python
KnowledgeBase.load(path=None, social_path=None, custom_path=None) -> KnowledgeBase
kb.add_file(path, source="custom") -> KnowledgeBase
kb.add_records(records, source="custom") -> KnowledgeBase
kb.add_social_file(path) -> KnowledgeBase
kb.rebuild() -> KnowledgeBase
kb.search(query, *, intent=None, slots=None, k=5, min_score=0.02, sources=None) -> list[Retrieved]
kb.documents_for_intent(intent) -> list[Document]
kb.social_responses(intent) -> list[str]
kb.similarity(query, text) -> float
kb.sentence_similarity(query, sentence, document) -> float
kb.stats() -> dict
kb.sentences -> list[str]
kb.sentence_records() -> list[tuple[str, Document]]
```

Формула поиска: косинус TF-IDF + `0.25` за совпадение интента + до `0.20` за
метод/метрику + `0.10` за задачу + `0.08` за тег. Результаты сортируются по
убыванию оценки, при равенстве — по `document.id`.

`Retrieved` содержит `document`, `sentence`, `score`, `reason`.

## 5. NLU (`lab_6/src/nlu.py`)

### Константы

```python
INTENTS: tuple[str, ...]  # 13 интентов, порядок фиксирован
INTENT_TITLES: dict[str, str]
DEFAULT_ENSEMBLE_WEIGHTS: dict[str, float]
```

### `SlotExtractor`

```python
extract(text: str) -> dict[str, str]
describe(slots: dict[str, str]) -> str
```

Слоты: `task` (`denoising`/`interpolation`), `method`, `noise`, `gap`, `metric`,
`data`. Неизвестные значения не добавляются.

### Классификаторы

Общий интерфейс:

```python
fit(texts: Sequence[str], labels: Sequence[str]) -> Self
predict_proba(text: str) -> np.ndarray   # длина len(INTENTS)
predict(text: str) -> IntentPrediction
```

Реализации: `NaiveBayesIntent`, `LsaIntent`, `Doc2VecIntent`,
`NeuralIntent(kind="cnn"|"gru")`. Обучение детерминировано при `seed`.

### `IntentEnsemble`

```python
IntentEnsemble(analyzers=None, weights=None)
fit(texts, labels) -> IntentEnsemble
predict(text, analyzer=None, with_slots=True) -> IntentPrediction
evaluate(texts, labels) -> dict   # accuracy, macro_f1, confusion, errors
save(path) -> Path
IntentEnsemble.load(path) -> IntentEnsemble
```

`IntentPrediction`: `intent`, `confidence`, `scores` (13 вероятностей),
`analyzer`, `slots`, метод `as_dict()`.

Вес по умолчанию: `nb=2.0`, `lsa=1.0`, `doc2vec=0.7`, `cnn=1.0`, `gru=2.0`.
Выбор одной модели: `predict(text, analyzer="nb")`; неизвестный анализатор —
`ValueError`.

## 6. Генератор (`lab_6/src/generators.py`)

### `ResponseCandidate`

```python
text: str
mode: str                  # retrieval | fusion | lstm | seq2seq | fallback | demo
score: float
features: dict[str, float] # шесть признаков
sources: list[str]         # id документов или "social"/"pairs"/"corpus"
intent_fit: float
```

### `Response`

```python
text, mode, score, features, candidates: list[ResponseCandidate], sources
as_dict() -> dict
```

### `SemanticResponder`

```python
SemanticResponder(kb, seed=42, max_len=22, seq_max_len=30, weights=None)

fit(pairs_path=None, lm_epochs=45, seq_epochs=60, lr=0.01) -> SemanticResponder
generate_lstm(prompt, intent="", min_len=5) -> str
generate_seq2seq(query) -> str
candidates(query, intent, slots=None, confidence=1.0) -> list[ResponseCandidate]
evaluate_text(text, query, intent, slots=None, intent_fit=0.5, sources=None) -> (score, features)
score_candidate(candidate, query, intent, slots=None) -> ResponseCandidate
perplexity(text, intent="") -> float
respond(query, intent="capabilities", slots=None, confidence=1.0) -> Response
save(path) -> Path
SemanticResponder.load(path, kb) -> SemanticResponder
```

Контракт:

* до `fit`/`load` методы генерации и `respond` бросают `RuntimeError` с
  `NOT_FITTED_MESSAGE`;
* пустой `prompt`/`query` не приводит к исключению: генерируется текст по
  интенту или возвращается fallback;
* `respond` для интентов из `SOCIAL_INTENTS` берёт реплику из
  `kb.social_responses`, не вызывая нейросеть;
* режим `template` в `respond` никогда не появляется.

### Признаки и веса

| Признак | Вес | Формула (кратко) |
| --- | --- | --- |
| `relevance` | 0.30 | `kb.similarity(query, text)` c учётом метаданных источника |
| `grounding` | 0.22 | `0.6·known + 0.25·overlap + 0.15·slot_coverage` |
| `intent_fit` | 0.18 | 1.0 для документа с интентом, иначе 0.35/0.4–0.8 |
| `fluency` | 0.12 | `exp(mean log P_LSTM)` с темой документа |
| `uniqueness` | 0.08 | `1 − jaccard(query, text)` |
| `completeness` | 0.10 | пунктуация × длина × штраф за анафору |

Итог — взвешенная сумма; `score ∈ [0, 1]`.

### Ограничения декодирования

`_allowed_next(context)` возвращает множество слов из триграммы, затем
биграммы корпуса. `_pick_token` запрещает `<unk>`, `<eos>` до `min_len` и
повтор предыдущего слова, затем маскирует логиты вне разрешённого множества.
Если ограничений нет, работает обычный жадный выбор.

### Персистенция

Схема файла — в README, раздел «Формат модели». При несовпадении `version`
`SemanticResponder.load` бросает `ValueError`.

## 7. Шаблонный baseline (`lab_6/src/baseline.py`)

```python
TemplateResponder(kb, templates=None)

reply(query, intent, slots=None) -> TemplateReply   # text, intent, template, slots
respond(query, intent, slots=None, **_) -> ResponseCandidate  # mode="template"
add_template(intent, template) -> None
coverage(intents) -> float
methods_for(task) -> list[str]
word_count() -> int
```

`TemplateReply.text` не содержит незаполненных `{...}`. Подстановки:
`{method}`, `{methods}`, `{alternative}`, `{metric}`, `{gap}`, `{noise}`,
`{task}`. Это единственный компонент, который подставляет слоты в заранее
написанную фразу; он используется только для сравнения.

## 8. Диалог (`lab_6/src/dialogue.py`)

### `Turn`

`user`, `reply`, `intent`, `confidence`, `slots`, `mode`, `score`, `sources`,
`candidates`, `demo`, метод `as_dict()`.

### `DialogueManager`

```python
DialogueManager(nlu, responder, kb, demo_runner=run_demo)
process(text: str) -> Turn
reset() -> None
transcript(limit=None) -> list[dict]
last_response() -> Response | None
```

Политика:

1. пустой ввод → `fallback` с уверенностью 0;
2. `recommend` без `task`/`method` → `clarify_task`, `awaiting="task"`;
3. ответ на уточнение с `task` → снова `recommend`;
4. `confidence < LOW_CONFIDENCE (0.24)` → `fallback`;
5. `demo` → вызов `demo_runner()` и озвучивание метрик;
6. иначе — `responder.respond`.

Слоты переносятся на следующий ход только при активном уточнении.

## 9. Сейсмическая демонстрация (`lab_6/src/seismic.py`)

```python
ricker_wavelet(length=41, frequency=25.0, dt=0.002) -> np.ndarray
synthetic_section(n_traces=64, n_samples=256, n_events=5, dt=0.002, seed=42) -> ndarray
add_noise(clean, snr_db=6.0, seed=42) -> ndarray
decimate_traces(data, every=4) -> (gappy, mask)
median_denoise(noisy, kernel=5) -> ndarray
linear_interpolate(gappy, mask) -> ndarray
fx_interpolate(gappy, mask, order=4, ridge=1e-3) -> ndarray
snr_db(reference, estimate) -> float
rmse(reference, estimate, mask=None) -> float
run_demo(seed=42, gap_every=4, noise_snr=6.0) -> DemoResult
```

`DemoResult`: `shape`, `gap_fraction`, `snr_in`, `snr_out`, `rmse_median`,
`rmse_linear`, `rmse_fx`, `method_best`; методы `as_dict()`, `to_text()`.

Гарантии: размеры положительны; при одном `seed` результат совпадает; пустые
массивы обрабатываются без деления на ноль (возвращается 0.0 или 99.0 дБ для
идеального совпадения).

## 10. Фасад (`lab_6/src/chatbot.py`)

```python
SeismicChatbot(model_dir=None, custom_path=None, auto_train=True, seed=42)

train(lm_epochs=45, seq_epochs=60, nlu_analyzers=None) -> SeismicChatbot
load() -> SeismicChatbot
ask(text: str) -> ChatReply
reset() -> None
classify(text: str) -> dict
describe() -> dict
history -> list[Turn]
```

`ChatReply`: `text`, `intent`, `intent_title`, `confidence`, `slots`, `mode`,
`score`, `sources`, `candidates`, `demo`, метод `as_dict()`; `str(reply)` даёт
текст.

Поведение конструктора:

* если в `model_dir` есть `nlu.pt` и `responder.pt` — загружает их;
* иначе при `auto_train=True` обучает и сохраняет;
* при `auto_train=False` оставляет `nlu`/`responder`/`dialogue` пустыми,
  чтобы можно было вызвать `train()` вручную;
* `ask()` до обучения бросает `RuntimeError`.

## 11. CLI (`lab_6/src/cli.py`)

```text
python -m lab_6 train   [--custom PATH] [--model-dir DIR] [--lm-epochs N] [--seq-epochs N]
python -m lab_6 ask     TEXT [--custom PATH] [--model-dir DIR] [--json]
python -m lab_6 chat    [--custom PATH] [--model-dir DIR]
python -m lab_6 demo    [--seed N]
python -m lab_6 evaluate [--custom PATH] [--model-dir DIR] [--json]
```

`main(argv=None) -> int`; неизвестная команда завершает `argparse` с
`SystemExit`. Команда `evaluate` печатает таблицы, `--json` — полный словарь с
`nlu`, `generation`, `comparison` и (при `--custom`) `custom`.

## 12. Ошибки и соглашения

* текстовые входы — `str`; `None` трактуется как пустая строка там, где это
  безопасно (текстовые утилиты, поиск);
* модели до обучения: `RuntimeError` с `NOT_FITTED_MESSAGE`;
* неизвестный интент/анализатор/метод — `ValueError`;
* пустой или слишком маленький корпус при `fit` — `ValueError`;
* некорректный JSONL — `ValueError` с `path:line`;
* версия модели не совпала — `ValueError`;
* отсутствие файлов модели при `auto_train=False` — пустой фасад без
  исключения (исключение возникает только при вызове `ask`);
* все генераторы детерминированы при фиксированном `seed`; сети работают на
  CPU и не требуют GPU.

## 13. Тесты

```bash
.venv/bin/python -m pytest lab_6/tests -q
```

`tests/conftest.py` добавляет корень проекта в `sys.path` и даёт фикстуры:
`kb`, `chatbot`, `custom_chatbot`, `template`, `eval_queries`.

Покрытие: данные и их целостность, текст, поиск, NLU и слоты, персистенция
ансамбля, все режимы генератора, отсутствие шаблонов, детерминизм, диалоговая
политика, сейсмическая демонстрация, baseline, оценка качества, CLI.

# -*- coding: utf-8 -*-
"""Шаблонный генератор ответов — baseline для сравнения (INTERFACES.md §4).

Условие лабораторной работы запрещает использовать шаблоны в основном
генераторе, но требует сравнить его с шаблонным подходом. Этот модуль и есть
такой baseline: ответы собираются из заранее написанных фраз с подстановкой
названий методов, метрик и типов пропуска. Шаблоны не обращаются к корпусу
знаний, поэтому:

* текст всегда грамматически правильный и предсказуемый;
* конкретика ограничена слотами, которые распознал NLU;
* новый домен требует ручного написания новых шаблонов — это и показывает
  сравнение на пользовательских данных.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .generators import ResponseCandidate
from .knowledge import KnowledgeBase
from .text import word_tokens

__all__ = ["TemplateResponder", "TemplateReply", "METHOD_NAMES"]


METHOD_NAMES: Dict[str, str] = {
    "mssa": "MSSA/Cadzow",
    "pocs": "POCS с Radon",
    "radon": "параболический Radon",
    "curvelet": "curvelet-преобразование",
    "fx": "f-x предсказание",
    "ldm": "латентная диффузия",
    "vae": "вариационный автоэнкодер",
    "unet": "свёрточный U-Net",
    "sfm": "предобученный энкодер SFM",
    "median": "медианный фильтр",
    "linear": "линейная интерполяция",
    "wavelet": "вейвлет-пороговая обработка",
    "pwd": "сглаживание по наклону PWD",
    "nmo": "NMO-спрямление",
}

METRIC_NAMES: Dict[str, str] = {
    "snr": "SNR",
    "rmse": "RMSE",
    "mse": "MSE",
    "ssim": "SSIM",
    "edge": "корреляция сшивки edge_r",
    "fidelity": "корреляция верности fidelity_r",
    "nrms": "NRMS",
}

GAP_NAMES: Dict[str, str] = {
    "narrow": "узких одиночных пропусках",
    "wide": "протяжённых пропусках",
    "regular": "регулярной децимации",
    "random": "случайных пропусках",
}

NOISE_NAMES: Dict[str, str] = {
    "random": "случайный шум",
    "coherent": "когерентный шум",
    "spike": "импульсные выбросы",
    "swell": "помеха от волнения",
}

TASK_NAMES: Dict[str, str] = {
    "denoising": "шумоподавления",
    "interpolation": "интерполяции пропущенных трасс",
}

#: Шаблоны по интентам. ``{method}``, ``{methods}``, ``{metric}``, ``{gap}``,
#: ``{noise}``, ``{task}`` заполняются результатами NLU и списком методов корпуса.
TEMPLATES: Dict[str, List[str]] = {
    "greeting": [
        "Здравствуйте! Я ассистент по шумоподавлению и интерполяции сейсмических данных.",
        "Добрый день! Спросите о методах подавления шума, восстановления трасс или о метриках качества.",
    ],
    "goodbye": [
        "До свидания! Если понадобится помощь с обработкой сейсмики, возвращайтесь.",
        "Всего доброго! Успехов с проектом по шумоподавлению и интерполяции.",
    ],
    "thanks": [
        "Пожалуйста! Рад, что объяснение оказалось полезным.",
        "Не за что! Если нужно, разберём ещё один метод или метрику.",
    ],
    "capabilities": [
        "Я объясняю методы шумоподавления и интерполяции, сравниваю классику с нейросетями и запускаю синтетическую демонстрацию.",
        "Мои темы: случайный и когерентный шум, f-x деконволюция, MSSA, POCS с Radon, латентная диффузия, U-Net и метрики качества.",
    ],
    "denoising": [
        "Для подавления шума применяют {methods}. Начните с метода «{method}» и проверьте результат по SNR.",
        "Если преобладает {noise}, используйте {method}: метод интерпретируем и легко проверяется на синтетике.",
        "В задаче шумоподавления важны пары чистый-зашумлённый и контроль остатков; базовый вариант — {method}.",
    ],
    "interpolation": [
        "Для восстановления пропущенных трасс используют {methods}. При {gap} разумно начать с метода «{method}».",
        "Интерполяция заполняет пропуски по известным трассам; в корпусе описаны {methods}.",
        "При {gap} сравните метод «{method}» с линейной интерполяцией по RMSE в области пропуска.",
    ],
    "recommend": [
        "Для задачи {task} подходит {method}: он даёт интерпретируемый результат и не требует обучения.",
        "Рекомендую {method}; сравните его с методом «{alternative}» по RMSE и корреляции сшивки.",
        "Начните с метода «{method}», а нейросетевой вариант подключайте, если классики не хватает.",
    ],
    "compare": [
        "Классические методы ({methods}) интерпретируемы и быстры, нейросетевые лучше дорисовывают текстуру, но зависят от домена.",
        "На узких пропусках {method} часто не хуже сложной модели; сравнение нужно проводить на независимых разрезах.",
        "Нейросеть требует пар чистый-зашумлённый, классический метод — только параметров; это главное различие подходов.",
    ],
    "metric": [
        "Метрика {metric} оценивает качество обработки; её считают до и после применения метода.",
        "Для контроля используйте {metric}, а также визуальную проверку остаточных разрезов.",
        "Значение {metric} само по себе не доказывает качество: сравните его с базовым уровнем.",
    ],
    "demo": [
        "Демонстрация запускается командой demo: она строит синтетический разрез, добавляет шум и пропуски и возвращает SNR и RMSE.",
        "Синтетический эксперимент показывает, как меняются SNR и RMSE после медианного фильтра и линейной интерполяции.",
    ],
    "data": [
        "Подготовьте пары чистый-зашумлённый, нормируйте амплитуды и проверьте геометрию расстановки.",
        "Для обучения нужны синтетические пары и независимый набор разрезов; аугментация не должна ломать физику годографов.",
    ],
    "limitations": [
        "Ассистент отвечает по локальному корпусу и не обрабатывает полевые SEGY-файлы произвольного размера.",
        "Демонстрация упрощена и не заменяет производственный обрабатывающий комплекс.",
    ],
    "custom": [
        "Добавьте свои документы в JSONL с полями text, task, tags и intents, затем переобучите индекс и языковую модель.",
        "Для новых формулировок вопросов добавьте размеченные примеры интентов и переобучите классификатор.",
    ],
    "clarify_task": [
        "Уточните, пожалуйста, речь о подавлении шума или о восстановлении пропущенных трасс?",
    ],
    "clarify_method": [
        "Какой метод вас интересует: MSSA, f-x предсказание, POCS с Radon, латентная диффузия или свёрточный U-Net?",
    ],
    "fallback": [
        "В корпусе знаний нет точного ответа на этот вопрос, но я могу рассказать о шумоподавлении, интерполяции и метриках.",
    ],
}


@dataclass
class TemplateReply:
    """Ответ шаблонного генератора с указанием использованного шаблона."""

    text: str
    intent: str
    template: str
    slots: Dict[str, str] = field(default_factory=dict)


class TemplateResponder:
    """Генератор на шаблонах: подставляет слоты в заранее заданные фразы."""

    name = "template"
    DEFAULT_METHOD = {"denoising": "median", "interpolation": "linear"}

    def __init__(self, kb: KnowledgeBase, templates: Optional[Dict[str, List[str]]] = None):
        self.kb = kb
        self.templates: Dict[str, List[str]] = {
            intent: list(values) for intent, values in (templates or TEMPLATES).items()
        }

    # ------------------------------------------------------------------ #
    # Словари подстановок
    # ------------------------------------------------------------------ #

    def methods_for(self, task: str) -> List[str]:
        """Методы, упомянутые в документах корпуса для данной задачи."""
        methods = []
        for document in self.kb.documents:
            if document.task == task or task == "general":
                for method in document.methods:
                    name = METHOD_NAMES.get(method, method)
                    if name not in methods:
                        methods.append(name)
        return methods

    def _method(self, slots: Dict[str, str], task: str) -> str:
        value = slots.get("method")
        if value:
            return METHOD_NAMES.get(value, value)
        default = self.DEFAULT_METHOD.get(task, "линейная интерполяция")
        return METHOD_NAMES.get(default, default)

    def _fill(self, intent: str, slots: Dict[str, str], template: str) -> TemplateReply:
        task = slots.get("task", "interpolation" if intent == "interpolation" else "denoising")
        methods = self.methods_for(task)
        method = self._method(slots, task)
        alternative = next((item for item in methods if item != method), "линейная интерполяция")
        values = {
            "method": method,
            "methods": ", ".join(methods[:3]) if methods else method,
            "alternative": alternative,
            "metric": METRIC_NAMES.get(slots.get("metric", ""), "RMSE"),
            "gap": GAP_NAMES.get(slots.get("gap", ""), "пропусках трасс"),
            "noise": NOISE_NAMES.get(slots.get("noise", ""), "случайный шум"),
            "task": TASK_NAMES.get(task, "обработки"),
        }
        text = template.format(**values)
        return TemplateReply(text=text, intent=intent, template=template, slots=dict(slots))

    # ------------------------------------------------------------------ #
    # API
    # ------------------------------------------------------------------ #

    def add_template(self, intent: str, template: str) -> None:
        """Добавить шаблон вручную — единственный способ адаптации baseline."""
        self.templates.setdefault(intent, []).append(template)

    def coverage(self, intents: Sequence[str]) -> float:
        """Доля интентов, для которых есть хотя бы один шаблон."""
        if not intents:
            return 0.0
        return sum(1 for intent in intents if self.templates.get(intent)) / len(intents)

    def reply(self, query: str, intent: str, slots: Optional[Dict[str, str]] = None) -> TemplateReply:
        """Собрать ответ по шаблону; выбор шаблона детерминирован запросом."""
        slots = slots or {}
        pool = self.templates.get(intent) or self.templates["fallback"]
        index = sum(ord(char) for char in query) % len(pool)
        return self._fill(intent, slots, pool[index])

    def respond(self, query: str, intent: str,
                slots: Optional[Dict[str, str]] = None, **_: object) -> ResponseCandidate:
        """Совместимый с :class:`SemanticResponder` интерфейс кандидата."""
        reply = self.reply(query, intent, slots)
        return ResponseCandidate(
            text=reply.text,
            mode="template",
            sources=[],
            intent_fit=1.0,
        )

    def word_count(self) -> int:
        """Сколько слов во всех шаблонах (мера ручного труда)."""
        return sum(len(word_tokens(text)) for values in self.templates.values() for text in values)

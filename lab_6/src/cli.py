# -*- coding: utf-8 -*-
"""Командная строка ассистента: обучение, вопрос, чат, демонстрация, оценка.

Примеры::

    python -m lab_6 train
    python -m lab_6 ask "как убрать случайный шум"
    python -m lab_6 chat
    python -m lab_6 demo
    python -m lab_6 evaluate
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .baseline import TemplateResponder
from .chatbot import DEFAULT_CUSTOM_MODEL_DIR, DEFAULT_MODEL_DIR, SeismicChatbot
from .evaluation import (compare_with_template, custom_comparison, evaluate_generation,
                         evaluate_nlu, load_queries)
from .knowledge import KnowledgeBase

DATA = Path(__file__).resolve().parents[1] / "data"


def _model_dir(args) -> Optional[Path]:
    if args.model_dir:
        return Path(args.model_dir)
    if args.custom:
        return DEFAULT_CUSTOM_MODEL_DIR
    return DEFAULT_MODEL_DIR


def _print_reply(reply, as_json: bool) -> None:
    if as_json:
        print(json.dumps(reply.as_dict(), ensure_ascii=False, indent=2))
        return
    print(reply.text)
    print(
        f"\n[интент: {reply.intent} ({reply.intent_title}), уверенность {reply.confidence:.2f}, "
        f"режим {reply.mode}, оценка {reply.score:.3f}]"
    )


def cmd_train(args) -> int:
    bot = SeismicChatbot(model_dir=_model_dir(args), custom_path=args.custom, auto_train=False)
    bot.train(lm_epochs=args.lm_epochs, seq_epochs=args.seq_epochs)
    print(json.dumps(bot.describe(), ensure_ascii=False, indent=2))
    return 0


def cmd_ask(args) -> int:
    bot = SeismicChatbot(model_dir=_model_dir(args), custom_path=args.custom)
    _print_reply(bot.ask(args.text), args.json)
    return 0


def cmd_chat(args) -> int:
    bot = SeismicChatbot(model_dir=_model_dir(args), custom_path=args.custom)
    print("Ассистент по шумоподавлению и интерполяции сейсмических данных.")
    print("Команды: /reset — сброс диалога, /exit — выход, /help — подсказка.\n")
    while True:
        try:
            text = input("вы> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in {"/exit", "/quit", "exit", "quit"}:
            break
        if text == "/reset":
            bot.reset()
            print("История диалога сброшена.\n")
            continue
        if text == "/help":
            print("Спросите про методы, метрики, подготовку данных или попросите demo.\n")
            continue
        reply = bot.ask(text)
        _print_reply(reply, as_json=False)
        print()
    return 0


def cmd_demo(args) -> int:
    from .seismic import run_demo

    result = run_demo(seed=args.seed)
    print(result.to_text())
    return 0


def cmd_evaluate(args) -> int:
    base = SeismicChatbot(model_dir=DEFAULT_MODEL_DIR, custom_path=None)
    queries = load_queries(DATA / "eval_queries.jsonl")
    nlu = evaluate_nlu(base)
    generation = evaluate_generation(base.responder, base.nlu, queries)
    template = TemplateResponder(base.kb)
    comparison = compare_with_template(base.responder, template, base.nlu, queries)
    payload = {"nlu": nlu, "generation": generation, "comparison": comparison}

    if args.custom:
        adapted = SeismicChatbot(model_dir=DEFAULT_CUSTOM_MODEL_DIR, custom_path=args.custom)
        custom_queries = load_queries(DATA / "custom" / "eval_queries.jsonl")
        extended = TemplateResponder(adapted.kb)
        # Расширение baseline — ручная работа: для нового домена инженер
        # переписывает шаблоны, иначе старые фразы не упоминают новые понятия.
        for intent, text in {
            "metric": "Метрика NRMS измеряет повторяемость базовой и мониторной съёмок и выражается в процентах.",
            "denoising": "Помеху от волнения подавляют адаптивными фильтрами и нейросетевыми денойзерами, сохраняя повторяемость съёмок.",
            "interpolation": "В 4D-обработке базовую и мониторную съёмки приводят к общей регулярной сетке, иначе разность содержит ложные события.",
            "data": "Для повторных наблюдений используют донные узлы OBN и проверяют геометрию расстановки.",
            "capabilities": "Я также объясняю особенности 4D-съёмок, метрику NRMS и интерполяцию на общую сетку.",
        }.items():
            extended.templates[intent] = [text]
        payload["custom"] = custom_comparison(base, adapted, template, extended, custom_queries)

    print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json else _format_report(payload))
    return 0


def _format_report(payload) -> str:
    lines: List[str] = []
    nlu = payload["nlu"]
    lines.append("Точность интентов:")
    for name, value in sorted(nlu["accuracy"].items(), key=lambda item: -item[1]):
        lines.append(f"  {name:9s} {value:.3f}  (macro-F1 {nlu['macro_f1'][name]:.3f})")
    comparison = payload["comparison"]
    lines.append("\nОтветы на 25 запросах (нейросеть против шаблонов):")
    lines.append(f"  {'система':10s} {'score':>7s} {'rel':>7s} {'ground':>7s} {'fluency':>8s} {'keys':>6s} {'length':>7s}")
    for name in ("neural", "template"):
        aggregate = comparison[name]["aggregate"]
        lines.append(
            f"  {name:10s} {aggregate['score']:7.3f} {aggregate['relevance']:7.3f} "
            f"{aggregate['grounding']:7.3f} {aggregate['fluency']:8.3f} "
            f"{aggregate['keyword_coverage']:6.3f} {aggregate['length']:7.1f}"
        )
    if "custom" in payload:
        custom = payload["custom"]
        lines.append("\nПользовательские данные (13 запросов):")
        for name in ("base", "adapted", "template_base", "template_extended"):
            aggregate = custom[name]
            lines.append(
                f"  {name:18s} score {aggregate['score']:.3f}  keys {aggregate['keyword_coverage']:.3f}"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lab_6", description="Диалоговый ассистент по сейсмике")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(sub):
        sub.add_argument("--custom", type=Path, default=None, help="JSONL с пользовательскими документами")
        sub.add_argument("--model-dir", type=Path, default=None, help="каталог моделей")

    train = subparsers.add_parser("train", help="обучить NLU и генератор")
    add_common(train)
    train.add_argument("--lm-epochs", type=int, default=45)
    train.add_argument("--seq-epochs", type=int, default=60)
    train.set_defaults(func=cmd_train)

    ask = subparsers.add_parser("ask", help="задать один вопрос")
    add_common(ask)
    ask.add_argument("text")
    ask.add_argument("--json", action="store_true")
    ask.set_defaults(func=cmd_ask)

    chat = subparsers.add_parser("chat", help="интерактивный чат")
    add_common(chat)
    chat.set_defaults(func=cmd_chat)

    demo = subparsers.add_parser("demo", help="синтетическая демонстрация")
    demo.add_argument("--seed", type=int, default=42)
    demo.set_defaults(func=cmd_demo)

    evaluate = subparsers.add_parser("evaluate", help="оценка и сравнение с шаблонами")
    add_common(evaluate)
    evaluate.add_argument("--json", action="store_true")
    evaluate.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""Диалоговая политика: приветствие, уточнение, демонстрация, история."""

from __future__ import annotations

from lab_6.src.nlu import INTENTS


def test_greeting_is_answered(chatbot):
    chatbot.reset()
    reply = chatbot.ask("здравствуйте")
    assert reply.intent == "greeting"
    assert reply.text
    assert "ассистент" in reply.text.lower() or "добрый" in reply.text.lower() or "привет" in reply.text.lower()


def test_denoising_answer_mentions_noise(chatbot):
    chatbot.reset()
    reply = chatbot.ask("как убрать случайный шум")
    assert reply.intent == "denoising"
    assert "шум" in reply.text.lower()


def test_interpolation_answer_mentions_traces(chatbot):
    chatbot.reset()
    reply = chatbot.ask("как восстановить пропущенные трассы")
    assert reply.intent == "interpolation"
    assert "трасс" in reply.text.lower()


def test_clarification_then_recommendation(chatbot):
    chatbot.reset()
    first = chatbot.ask("посоветуй метод")
    assert first.intent == "clarify_task"
    assert "?" in first.text
    second = chatbot.ask("интерполяция")
    assert second.intent == "recommend"


def test_demo_runs_tool_and_reports_metrics(chatbot):
    chatbot.reset()
    reply = chatbot.ask("запусти демо")
    assert reply.mode == "demo"
    assert reply.demo is not None
    assert reply.demo["snr_out"] > reply.demo["snr_in"]
    assert "SNR" in reply.text
    assert reply.demo["rmse_linear"] > 0


def test_history_accumulates_and_resets(chatbot):
    chatbot.reset()
    chatbot.ask("привет")
    chatbot.ask("что такое snr")
    assert len(chatbot.history) == 2
    chatbot.reset()
    assert chatbot.history == []


def test_unrelated_question_does_not_crash(chatbot):
    chatbot.reset()
    reply = chatbot.ask("какая завтра погода в Москве")
    assert reply.intent in INTENTS
    assert reply.text


def test_custom_model_answers_about_nrms(custom_chatbot):
    custom_chatbot.reset()
    reply = custom_chatbot.ask("что такое nrms")
    assert reply.intent == "metric"
    assert "nrms" in reply.text.lower() or "повторяем" in reply.text.lower()

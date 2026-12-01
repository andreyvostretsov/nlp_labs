# -*- coding: utf-8 -*-
"""Командная строка: одноразовый вопрос и демонстрация."""

from __future__ import annotations

import pytest

from lab_6.src.cli import main


def test_ask_prints_answer(capsys):
    assert main(["ask", "что такое snr"]) == 0
    output = capsys.readouterr().out
    assert "SNR" in output
    assert "интент" in output


def test_ask_json(capsys):
    assert main(["ask", "как убрать шум", "--json"]) == 0
    output = capsys.readouterr().out
    assert '"intent"' in output
    assert "denoising" in output


def test_demo_prints_metrics(capsys):
    assert main(["demo"]) == 0
    output = capsys.readouterr().out
    assert "SNR" in output
    assert "RMSE" in output


def test_unknown_command_exits():
    with pytest.raises(SystemExit):
        main(["unknown-command"])

"""Testes do log_util.py."""
import logging
import time

import pytest

from log_util import TimerEtapa, configure_logging, get_logger


class TestGetLogger:
    def test_retorna_logger(self):
        log = get_logger("teste.modulo")
        assert isinstance(log, logging.Logger)
        assert log.name == "teste.modulo"

    def test_configure_idempotente(self):
        """configure_logging deve ser idempotente (chamar 2x nao quebra)."""
        configure_logging()
        configure_logging()
        configure_logging(level="DEBUG")


class TestTimerEtapa:
    def test_elapsed_positivo(self):
        with TimerEtapa("teste") as t:
            time.sleep(0.01)
        assert t.elapsed is not None
        assert t.elapsed >= 0.01

    def test_label_preservado(self):
        with TimerEtapa("minha etapa") as t:
            pass
        assert t.label == "minha etapa"

    def test_exceptions_propagam(self):
        """Exception dentro do with deve propagar."""
        with pytest.raises(ValueError):
            with TimerEtapa("falha esperada"):
                raise ValueError("teste")

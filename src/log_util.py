"""
log_util.py - Utilitario de logging para a pipeline.

Configura o logger root com formato consistente e nivel ajustavel via
variavel de ambiente TCC_LOG_LEVEL (DEBUG/INFO/WARNING/ERROR).

Uso:
    from log_util import get_logger
    log = get_logger(__name__)
    log.info("mensagem")
"""
from __future__ import annotations

import logging
import os
import sys
import time
from typing import Optional


_CONFIGURED = False


def configure_logging(level: Optional[str] = None) -> None:
    """Configura o logger root uma unica vez por sessao.

    Parameters
    ----------
    level : str, optional
        Nivel de log (DEBUG/INFO/WARNING/ERROR). Se None, le da variavel de
        ambiente TCC_LOG_LEVEL ou usa INFO como default.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    if level is None:
        level = os.environ.get("TCC_LOG_LEVEL", "INFO").upper()

    nivel = getattr(logging, level, logging.INFO)
    logging.basicConfig(
        level=nivel,
        format="%(asctime)s [%(levelname).1s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Retorna logger nomeado. Configura logging root se ainda nao foi feito.

    Parameters
    ----------
    name : str
        Nome do logger (tipicamente __name__).

    Returns
    -------
    logging.Logger
    """
    configure_logging()
    return logging.getLogger(name)


# ─── Timer utility ─────────────────────────────────────────────────────
class TimerEtapa:
    """Context manager para cronometrar etapas da pipeline.

    Uso:
        with TimerEtapa("Despacho horario") as t:
            # codigo
        # t.elapsed esta disponivel apos o with
    """

    def __init__(self, label: str, logger: Optional[logging.Logger] = None):
        self.label = label
        self.logger = logger or get_logger("pipeline")
        self.t0: Optional[float] = None
        self.elapsed: Optional[float] = None

    def __enter__(self):
        self.t0 = time.time()
        self.logger.info("[etapa] %s ...", self.label)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed = time.time() - self.t0 if self.t0 else 0.0
        if exc_type is None:
            self.logger.info("[etapa] %s OK em %.1fs", self.label, self.elapsed)
        else:
            self.logger.error("[etapa] %s FALHOU em %.1fs: %s",
                              self.label, self.elapsed, exc_val)
        return False

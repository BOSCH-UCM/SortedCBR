import sys


class DebugLogger:
    """
    Logger muy simple que escribe solo en stderr cuando debug esta activo.

    Se usa stderr para separar claramente dos tipos de salida:
    1. logs humanos de depuracion
    2. salidas estructuradas o respuestas del protocolo

    Si ambas cosas se mezclan en stdout, el lado Java tendria que distinguir que es
    una traza y que es una respuesta valida, lo que complica el parseo y hace el
    sistema mas fragil.
    """

    def __init__(self, enabled: bool):
        self.enabled = enabled

    def log(self, message: str):
        if self.enabled:
            print(message, file=sys.stderr, flush=True)
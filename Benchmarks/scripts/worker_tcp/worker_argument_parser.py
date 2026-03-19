import argparse

from scripts.worker_tcp.worker_defaults import WorkerDefaults


class WorkerArgumentParser:
    """Construye el parser de argumentos del worker TCP."""

    @staticmethod
    def build() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Worker TCP persistente para evaluar individuos del algoritmo genetico "
                "contra la CaseBase de SCBR."
            )
        )

        parser.add_argument(
            "--mode",
            choices=["worker", "once"],
            default=WorkerDefaults.MODE,
            help="worker: escucha peticiones TCP. once: ejecuta una sola evaluacion local.",
        )

        parser.add_argument(
            "--host",
            default=WorkerDefaults.HOST,
            help="Host local del worker. Por defecto escucha solo en loopback.",
        )

        parser.add_argument(
            "--port",
            type=int,
            default=WorkerDefaults.PORT,
            help=(
                "Puerto TCP del worker. Cada proceso persistente debe tener un puerto distinto. "
                "Lo normal es que Java asigne y gestione ese puerto."
            ),
        )

        parser.add_argument(
            "--dataset-config",
            default=WorkerDefaults.DATASET_CONFIG,
            help="Ruta al JSON de dataset que se cargara una sola vez al arrancar el worker.",
        )

        parser.add_argument(
            "--test-split",
            choices=["train_test", "final_test", "all_test"],
            default=WorkerDefaults.TEST_SPLIT,
            help="Split a usar para evaluar accuracy.",
        )

        parser.add_argument(
            "--debug",
            action="store_true",
            help="Activa logs por stderr y mediciones internas detalladas.",
        )

        parser.add_argument(
            "--k",
            type=int,
            default=WorkerDefaults.K,
            help="Solo para mode=once: valor de k a usar.",
        )

        parser.add_argument(
            "--reorder-config",
            default=WorkerDefaults.REORDER_CONFIG,
            help="Solo para mode=once: fichero reorder config a evaluar.",
        )

        return parser
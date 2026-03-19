
import json
import time

PROCESS_START = time.perf_counter()

from scripts.worker_tcp.genetic_evaluation_session import GeneticEvaluationSession
from scripts.worker_tcp.genetic_worker_server import GeneticWorkerServer
from scripts.worker_tcp.worker_argument_parser import WorkerArgumentParser


def run_single_evaluation(debug: bool, k: int, reorder_config_path: str, dataset_config_path: str, test_split: str):
    """
    Modo auxiliar para pruebas manuales.

    Mantiene el comportamiento de evaluacion directa sin servidor para que puedas
    depurar localmente el backend sin depender todavia del lado Java.
    """
    session = GeneticEvaluationSession(
        debug=debug,
        dataset_config_path=dataset_config_path,
        process_start=PROCESS_START,
        test_split=test_split,
    )

    try:
        result = session.evaluate(k=k, reorder_config_path=reorder_config_path)
        output = {"accuracy": result["accuracy"]}
        if debug:
            output["worker_info"] = session.get_debug_info()
            output["evaluation"] = result
        print(json.dumps(output, indent=2))
    finally:
        session.close()


def main():

    args = WorkerArgumentParser.build().parse_args()

    if args.mode == "once":
        run_single_evaluation(
            debug=args.debug,
            k=args.k,
            reorder_config_path=args.reorder_config,
            dataset_config_path=args.dataset_config,
            test_split=args.test_split,
        )
        return

    session = GeneticEvaluationSession(
        debug=args.debug,
        dataset_config_path=args.dataset_config,
        process_start=PROCESS_START,
        test_split=args.test_split,
    )

    server = GeneticWorkerServer(
        host=args.host,
        port=args.port,
        session=session,
        debug=args.debug,
    )

    try:
        server.serve_forever()
    finally:
        session.close()


if __name__ == "__main__":
    main()
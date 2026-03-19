import json
import os
import socket

from scripts.worker_tcp.debug_logger import DebugLogger
from scripts.worker_tcp.genetic_evaluation_session import GeneticEvaluationSession
from scripts.worker_tcp.worker_defaults import WorkerDefaults


class GeneticWorkerServer:
    """
    Worker TCP persistente con protocolo JSON por linea.

    Motivo del diseno:
    - El worker se mantiene vivo y amortiza imports + DLL + casebase.
    - El canal TCP evita mezclar logs con mensajes de control.
    - Cada proceso worker escucha en un puerto distinto y procesa una request cada vez.

    Modelo de espera:
    - No hay espera activa.
    - accept() bloquea hasta que llega una conexion nueva.
    - readline() bloquea hasta que llega una linea completa del cliente.
    - Mientras tanto, el sistema operativo mantiene el proceso dormido sin hacer polling.
    """

    def __init__(self, host: str, port: int, session: GeneticEvaluationSession, debug: bool):
        self.host = host
        self.port = port
        self.session = session
        self.debug = debug
        self.logger = DebugLogger(debug)
        self.running = True

    def serve_forever(self):
        """
        Bucle principal del servidor.

        listen() prepara el socket para aceptar conexiones. accept() es una llamada
        bloqueante, asi que el worker no gira en un bucle consumiendo CPU; simplemente
        espera dormido hasta que el SO le entrega una conexion.
        """
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
            server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_socket.bind((self.host, self.port))
            server_socket.listen(WorkerDefaults.SOCKET_BACKLOG)

            self.logger.log(f"Worker escuchando en {self.host}:{self.port}")

            while self.running:
                connection, address = server_socket.accept()
                with connection:
                    self.logger.log(f"Conexion aceptada desde {address}")
                    self._handle_connection(connection)

    def _handle_connection(self, connection: socket.socket):
        """
        Gestiona una conexion ya aceptada.

        El protocolo es JSON por linea. readline() tambien es bloqueante, de modo que
        el worker queda dormido hasta que el cliente envia una linea terminada en '\n'.
        """
        reader = connection.makefile("r", encoding="utf-8", newline="\n")
        writer = connection.makefile("w", encoding="utf-8", newline="\n")

        try:
            while self.running:
                raw_line = reader.readline()
                if not raw_line:
                    break

                raw_line = raw_line.strip()
                if not raw_line:
                    continue

                response = self._process_request(raw_line)
                writer.write(json.dumps(response) + "\n")
                writer.flush()

                if response.get("type") == "shutdown_ack":
                    break
        finally:
            reader.close()
            writer.close()

    def _process_request(self, raw_line: str) -> dict:
        try:
            request = json.loads(raw_line)
        except json.JSONDecodeError as error:
            return {
                "status": "error",
                "request_id": None,
                "error_code": "INVALID_JSON",
                "message": str(error),
            }

        request_type = request.get("type")
        request_id = request.get("request_id")

        try:
            if request_type == "ping":
                response = {
                    "status": "ok",
                    "type": "pong",
                    "request_id": request_id,
                    "worker_pid": os.getpid(),
                }
                if self.debug:
                    response["worker_info"] = self.session.get_debug_info()
                return response

            if request_type == "evaluate":
                result = self.session.evaluate(
                    k=int(request["k"]),
                    reorder_config_path=request["reorder_config_path"],
                )
                response = {
                    "status": "ok",
                    "type": "evaluation_result",
                    "request_id": request_id,
                    "accuracy": result["accuracy"],
                }
                if self.debug:
                    response.update(
                        {
                            "precision": result["precision"],
                            "recall": result["recall"],
                            "f1": result["f1"],
                            "confusion_matrix": result["confusion_matrix"],
                            "timings": result["timings"],
                        }
                    )
                return response

            if request_type == "shutdown":
                self.running = False
                return {
                    "status": "ok",
                    "type": "shutdown_ack",
                    "request_id": request_id,
                    "worker_pid": os.getpid(),
                }

            return {
                "status": "error",
                "request_id": request_id,
                "error_code": "UNKNOWN_REQUEST_TYPE",
                "message": f"Tipo de request no soportado: {request_type}",
            }
        except Exception as error:
            self.logger.log(f"Error procesando request {request_id}: {error}")
            return {
                "status": "error",
                "request_id": request_id,
                "error_code": type(error).__name__,
                "message": str(error),
            }
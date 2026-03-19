class WorkerDefaults:
    """
    Valores por defecto del worker.

    Se centralizan aqui para evitar que queden repartidos entre el parser y la
    inicializacion interna del worker. Asi es mas facil cambiar defaults sin tener
    que rastrear literales por todo el proyecto.

    Los grupos internos Employee y WaterPotability agrupan los paths especificos
    de cada dataset. Los atributos generales de la clase apuntan al grupo activo
    por defecto para mantener compatibilidad con el codigo existente.
    """

    class Employee:
        DATASET_CONFIG = "./configs/employee/datasets_data/cb_data_config_5.json"
        LIBRARY_CONFIG = "./configs/employee/libraries_data/scbr_data_01.json"
        REORDER_CONFIG = "./configs/employee/scbr/reorder_genetic.cfg"
        COMPRESSION_CONFIG = "./configs/employee/scbr/compression.cfg"
        INITIAL_REORDER_CONFIG = "./configs/employee/scbr/reorder_02.cfg"
        ORDER_SCHEMA = "./resources/employee/employee_key.bfbs"
        UNORDER_SCHEMA = "./resources/employee/employee_value.bfbs"
        KEY_ENCODER = "employee_default"
        VALUE_DECODER = "employee_default"

    class WaterPotability:
        DATASET_CONFIG = "./configs/water_potability/datasets_data/cb_data_config_5.json"
        LIBRARY_CONFIG = "./configs/water_potability/libraries_data/scbr_data_01.json"
        REORDER_CONFIG = "./configs/water_potability/scbr/reorder_01.cfg"
        COMPRESSION_CONFIG = "./configs/water_potability/scbr/compression.cfg"
        INITIAL_REORDER_CONFIG = "./configs/water_potability/scbr/reorder_01.cfg"
        ORDER_SCHEMA = "./resources/water_potability/water_potability_key.bfbs"
        UNORDER_SCHEMA = "./resources/water_potability/water_potability_value.bfbs"
        KEY_ENCODER = "water_potability_default"
        VALUE_DECODER = "water_potability_default"

    class LoanApproval:
        DATASET_CONFIG = "./configs/loan_approval/datasets_data/cb_data_config_5.json"
        LIBRARY_CONFIG = "./configs/loan_approval/libraries_data/scbr_data_01.json"
        REORDER_CONFIG = "./configs/loan_approval/scbr/reorder_01.cfg"
        COMPRESSION_CONFIG = "./configs/loan_approval/scbr/compression.cfg"
        INITIAL_REORDER_CONFIG = "./configs/loan_approval/scbr/reorder_01.cfg"
        ORDER_SCHEMA = "./resources/loan_approval/loan_approval_key.bfbs"
        UNORDER_SCHEMA = "./resources/loan_approval/loan_approval_value.bfbs"
        KEY_ENCODER = "loan_approval_default"
        VALUE_DECODER = "loan_approval_default"

    class Stellar:
        # Config 4 para pruebas mas manejables (2000 casos totales aprox.).
        DATASET_CONFIG = "./configs/stellar/datasets_data/cb_data_config_4.json"
        LIBRARY_CONFIG = "./configs/stellar/libraries_data/scbr_data_01.json"
        REORDER_CONFIG = "./configs/stellar/scbr/reorder_01.cfg"
        COMPRESSION_CONFIG = "./configs/stellar/scbr/compression.cfg"
        INITIAL_REORDER_CONFIG = "./configs/stellar/scbr/reorder_01.cfg"
        ORDER_SCHEMA = "./resources/stellar/stellar_key.bfbs"
        UNORDER_SCHEMA = "./resources/stellar/stellar_value.bfbs"
        KEY_ENCODER = "stellar_default"
        VALUE_DECODER = "stellar_default"

    # Defaults generales.
    MODE = "worker"
    HOST = "127.0.0.1"
    PORT = 5000
    TEST_SPLIT = "train_test"
    K = 9
    SOCKET_BACKLOG = 16
    DATASET_CONFIG = LoanApproval.DATASET_CONFIG
    LIBRARY_CONFIG = None
    REORDER_CONFIG = LoanApproval.REORDER_CONFIG
    COMPRESSION_CONFIG = LoanApproval.COMPRESSION_CONFIG
    INITIAL_REORDER_CONFIG = LoanApproval.INITIAL_REORDER_CONFIG
    ORDER_SCHEMA = LoanApproval.ORDER_SCHEMA
    UNORDER_SCHEMA = LoanApproval.UNORDER_SCHEMA
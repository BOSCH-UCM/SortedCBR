import os
import numpy as np
from scripts.scbr.wrapper import SCBR_CaseBaseWrapper
from scripts.datasets_generators.employee.datasets_employee_generator_cb import build_employee_key
from scripts.datasets_generators.loan_approval.datasets_loan_approval_generator_cb import build_loan_approval_key
from scripts.datasets_generators.stellar.datasets_stellar_generator_cb import build_stellar_key
from scripts.datasets_generators.water_potability.datasets_water_potability_generator_cb import build_water_potability_key
from scripts.knn_interfaces.knn_adapter_interface import knn_adapter_interface

from scripts.datasets_generators.employee.flatbuffers.Employee_value import Employee_value
from scripts.datasets_generators.loan_approval.flatbuffers.Loan_approval_value import Loan_approval_value
from scripts.datasets_generators.stellar.flatbuffers.Stellar_value import Stellar_value
from scripts.datasets_generators.water_potability.flatbuffers.Water_potability_value import Water_potability_value


class scbr_adapter_knn(knn_adapter_interface):
    """
    Adapter KNN para usar SCBR_CaseBaseWrapper como backend, compatible con la interfaz knn_adapter_interface.
    """

    def __init__(self):
        self.casebase = SCBR_CaseBaseWrapper()
        self.key_encoder = self._encode_employee_key_from_array
        self.value_decoder = self._decode_employee_value

    def _resolve_key_encoder(self, encoder_name: str):
        encoders = {
            "employee_default": self._encode_employee_key_from_array,
            "loan_approval_default": self._encode_loan_approval_key_from_array,
            "stellar_default": self._encode_stellar_key_from_array,
            "water_potability_default": self._encode_water_potability_key_from_array,
        }

        if encoder_name not in encoders:
            raise ValueError(
                f"Encoder de key no soportado: {encoder_name}. "
                f"Disponibles: {list(encoders.keys())}"
            )

        return encoders[encoder_name]

    def _resolve_value_decoder(self, decoder_name: str):
        decoders = {
            "employee_default": self._decode_employee_value,
            "loan_approval_default": self._decode_loan_approval_value,
            "stellar_default": self._decode_stellar_value,
            "water_potability_default": self._decode_water_potability_value,
        }

        if decoder_name not in decoders:
            raise ValueError(
                f"Decoder de value no soportado: {decoder_name}. "
                f"Disponibles: {list(decoders.keys())}"
            )

        return decoders[decoder_name]

    def fit(self, train_path: str, library_params: dict):
        """
        Construye el índice SCBR a partir del path al archivo de CaseBase.
        - train_path: ruta al archivo .cb
        - library_params: dict con parámetros, acepta:
            'k': número de vecinos a recuperar
            'reorder_config_path_initialize': reorder usado al inicializar la CaseBase
            'reorder_config_path_after_load': reorder aplicado tras load_from_file
        """
        self.k_neighbors = library_params.get("k", 5)

        key_encoder = library_params.get("key_encoder", "employee_default")
        if callable(key_encoder):
            self.key_encoder = key_encoder
        else:
            self.key_encoder = self._resolve_key_encoder(str(key_encoder))

        value_decoder = library_params.get("value_decoder", key_encoder if not callable(key_encoder) else "employee_default")
        if callable(value_decoder):
            self.value_decoder = value_decoder
        else:
            self.value_decoder = self._resolve_value_decoder(str(value_decoder))

        # Configuración del CaseBase
        serialization_format = library_params.get("serialization_format")
        compression_config_path = library_params.get("compression_config_path")
        # Compatibilidad: si no se pasan los nuevos nombres, usa reorder_config_path.
        
        reorder_config_path_initialize = library_params.get(
            "reorder_config_path_initialize",
            library_params.get("reorder_config_path")
        )
        reorder_config_path_after_load = library_params.get(
            "reorder_config_path_after_load",
            None
        )
        order_data_schema_path = library_params.get( "order_data_schema_path")
        unorder_data_schema_path = library_params.get("unorder_data_schema_path" )

        # Inicializar CaseBase
        self.casebase.initialize(
            serialization_format=serialization_format,
            compression_config_path=compression_config_path,
            reorder_config_path=reorder_config_path_initialize,
            order_data_schema_path=order_data_schema_path,
            unorder_data_schema_path=unorder_data_schema_path
        )

        # Cargar CaseBase desde archivo
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"CaseBase no encontrada: {train_path}")
        

        self.casebase.load_from_file(train_path)

        if reorder_config_path_after_load:
            self.casebase.set_reorder_config_from_file(reorder_config_path_after_load)

    def query(self, X_query, k, batch=True):

        preds = []

        for i in range(X_query.shape[0]):

            x_row = X_query[i]
            key_buffer = self.key_encoder(x_row)

            knn_result = self.casebase.get_knn(key_buffer, k=k, return_keys=False)

            votes = {}

            for j in range(knn_result.get_size()):
                val_buf = knn_result.get_value(j)
                pred = self.value_decoder(val_buf)

                votes[pred] = votes.get(pred, 0) + 1

            knn_result.close()

            preds.append(max(votes.items(), key=lambda x: x[1])[0])

        return np.array(preds)

    def _encode_employee_key_from_array(self, x_array):
        # Orden de columnas: Education,JoiningYear,City,PaymentTier,Age,Gender,EverBenched,ExperienceInCurrentDomain
        return build_employee_key(
            int(x_array[0]),  # Education
            int(x_array[1]),  # JoiningYear
            int(x_array[2]),  # City
            int(x_array[3]),  # PaymentTier
            int(x_array[4]),  # Age
            bool(x_array[5]), # Gender
            bool(x_array[6]), # EverBenched
            int(x_array[7]),  # ExperienceInCurrentDomain
            leave_or_not=False
        )

    def _encode_water_potability_key_from_array(self, x_array):
        # Orden de columnas: ph,Hardness,Solids,Chloramines,Sulfate,Conductivity,Organic_carbon,Trihalomethanes,Turbidity
        # x_array ya viene en int32 (cuantizado) desde el NPZ
        return build_water_potability_key(
            ph=int(x_array[0]),
            hardness=int(x_array[1]),
            solids=int(x_array[2]),
            chloramines=int(x_array[3]),
            sulfate=int(x_array[4]),
            conductivity=int(x_array[5]),
            organic_carbon=int(x_array[6]),
            trihalomethanes=int(x_array[7]),
            turbidity=int(x_array[8]),
        )

    def _encode_loan_approval_key_from_array(self, x_array):
        # Orden de columnas:
        # no_of_dependents,education,self_employed,income_annum,loan_amount,
        # loan_term,cibil_score,residential_assets_value,
        # commercial_assets_value,luxury_assets_value,bank_asset_value
        return build_loan_approval_key(
            no_of_dependents=int(x_array[0]),
            education=int(x_array[1]),
            self_employed=int(x_array[2]),
            income_annum=int(x_array[3]),
            loan_amount=int(x_array[4]),
            loan_term=int(x_array[5]),
            cibil_score=int(x_array[6]),
            residential_assets_value=int(x_array[7]),
            commercial_assets_value=int(x_array[8]),
            luxury_assets_value=int(x_array[9]),
            bank_asset_value=int(x_array[10]),
        )

    def _encode_stellar_key_from_array(self, x_array):
        # Orden de columnas:
        # alpha,delta,UV_filter,green_filter,red_filter,near_IR_filter,IR_filter,red_shift
        # x_array ya viene en int32 (cuantizado) desde el NPZ de CB.
        return build_stellar_key(
            alpha=int(x_array[0]),
            delta=int(x_array[1]),
            uv_filter=int(x_array[2]),
            green_filter=int(x_array[3]),
            red_filter=int(x_array[4]),
            near_ir_filter=int(x_array[5]),
            ir_filter=int(x_array[6]),
            redshift=int(x_array[7]),
        )

    def _decode_employee_value(self, val_buf):
        emp_val = Employee_value.GetRootAs(val_buf)
        return emp_val.LeaveOrNot()

    def _decode_water_potability_value(self, val_buf):
        water_val = Water_potability_value.GetRootAs(val_buf)
        return water_val.Potability()

    def _decode_loan_approval_value(self, val_buf):
        loan_val = Loan_approval_value.GetRootAs(val_buf)
        return loan_val.LoanStatus()

    def _decode_stellar_value(self, val_buf):
        stellar_val = Stellar_value.GetRootAs(val_buf)
        return stellar_val.Class()

    def get_model_size(self):
        """
        Retorna tamaño en bytes de la CaseBase cargada
        """
        return self.casebase.get_size_bytes() if hasattr(self.casebase, "get_size_bytes") else 0

    def clear(self):
        """Libera recursos de la CaseBase"""
        self.casebase.close()
        #self.casebase = SCBR_CaseBaseWrapper()
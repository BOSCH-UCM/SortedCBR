# scbr/wrapper/SCBR_CaseBaseWrapper.py
from ctypes import c_void_p, c_uint8, c_size_t, c_uint32, cast
from typing import Union

from .SCBR_NativeLoader import SCBR_NativeLoader
from .SCBR_KNNResultWrapper import SCBR_KNNResultWrapper

class SCBR_CaseBaseWrapper:
    """
    Wrapper Python para CaseBase nativo.

    La memoria interna es gestionada por C++ y será liberada al llamar a close().
    Los objetos de KNNResult son gestionados aparte en su wrapper correspondiente.
    """

    # Atributos
    _nativeHandle: c_void_p
    _destroyed: bool
    _dll: object

    # Constructor
    def __init__(self) -> None:
        """
        Crea un CaseBase nativo.
        """
        self._dll = SCBR_NativeLoader.get_dll()

        self._nativeHandle = self._dll.SCBR_CreateCaseBase()
        
        if not self._nativeHandle:
            raise RuntimeError("No se pudo crear CaseBase nativo")

        self._destroyed = False

    # ===========================
    # Métodos públicos
    # ===========================


    def initialize(
        self,
        serialization_format: int,
        compression_config_path: str,
        reorder_config_path: str,
        order_data_schema_path: str,
        unorder_data_schema_path: str
    ) -> bool:
        self._check_alive()

        return self._dll.SCBR_InitialiceCaseBase(
            self._nativeHandle,
            serialization_format,
            compression_config_path.encode() if compression_config_path else None,
            reorder_config_path.encode() if reorder_config_path else None,
            order_data_schema_path.encode() if order_data_schema_path else None,
            unorder_data_schema_path.encode() if unorder_data_schema_path else None
        )

    def load_from_file(self, path: str) -> bool:
        self._check_alive()

        return self._dll.SCBR_LoadCaseBaseFromFile(
            self._nativeHandle,
            path.encode()
        )

    def insert_case(self, key: Union[bytes, bytearray, memoryview], 
                    value: Union[bytes, bytearray, memoryview]) -> bool:
        """Inserta un caso en la base de datos.
        
        Acepta datos binarios en tres formatos:
        - memoryview: RECOMENDADO. Sin copia, máxima eficiencia.
                      Úsalo directamente desde serialización ejemplo flatbuffers.abajo
        - bytearray:  Sin copia, eficiente. Para datos ya en bytearray.
        - bytes:      NO RECOMENDADO. Fuerza copia interna (ineficiente).
                      Evita pasar bytes si es posible.
        
        Args:
            key: Datos serializados de la clave
            value: Datos serializados del valor
            
        Example (flatbuffers - óptimo):
            key = memoryview(builder.Bytes)[builder.Head():]
            self.insert_case(key, value)
            
        Example (bytes - NO RECOMENDADO):
            key = builder.Output()  # bytearray, genera copia interna
            self.insert_case(key, value)  # Mejor pasar memoryview
        """
        self._check_alive()

        # Normalizar bytes -> bytearray (from_buffer requiere objeto mutable)
        if isinstance(key, bytes):
            key = bytearray(key)
        if isinstance(value, bytes):
            value = bytearray(value)
        
        # Ahora key y value son: bytearray o memoryview (ambos mutables)
        key_ptr = (c_uint8 * 1).from_buffer(key)
        value_ptr = (c_uint8 * 1).from_buffer(value)

        return self._dll.SCBR_InsertCase(
            self._nativeHandle,
            cast(key_ptr, c_void_p), c_size_t(len(key)),
            cast(value_ptr, c_void_p), c_size_t(len(value))
        )
    
    def delete_case(self, key: Union[bytes, bytearray, memoryview]) -> bool:
        """Elimina un caso de la base de datos.
        
        Acepta datos binarios en tres formatos:
        - memoryview: RECOMENDADO. Sin copia, máxima eficiencia.
        - bytearray:  Sin copia, eficiente.
        - bytes:      NO RECOMENDADO. Fuerza copia interna.
        
        Args:
            key: Datos serializados de la clave
            
        Example (flatbuffers - óptimo):
            key = memoryview(builder.Bytes)[builder.Head():]
            self.delete_case(key)
        """
        self._check_alive()

        # Normalizar bytes -> bytearray (from_buffer requiere objeto mutable)
        if isinstance(key, bytes):
            key = bytearray(key)
        
        key_ptr = (c_uint8 * 1).from_buffer(key)
        
        return self._dll.SCBR_DeleteCase(
            self._nativeHandle,
            cast(key_ptr, c_void_p),
            c_size_t(len(key))
        )

    def get_knn(self, key: Union[bytes, bytearray, memoryview], 
                 k: int, return_keys: bool) -> SCBR_KNNResultWrapper:
        """Obtiene los k vecinos más cercanos a una clave.
        
        Acepta datos binarios en tres formatos:
        - memoryview: RECOMENDADO. Sin copia, máxima eficiencia.
                      Úsalo directamente desde serialización.
        - bytearray:  Sin copia, eficiente. Para datos ya en bytearray.
        - bytes:      NO RECOMENDADO. Fuerza copia interna (ineficiente).
                      Evita pasar bytes si es posible.
        
        Args:
            key: Datos serializados de la clave
            k: Número de vecinos a retornar
            return_keys: Si True, retorna las claves; si False, solo valores
            
        Example (flatbuffers - óptimo):
            key = memoryview(builder.Bytes)[builder.Head():]
            results = self.get_knn(key, k=5)
            
        Example (bytes - NO RECOMENDADO):
            key = builder.Output()  # Genera copia interna
            results = self.get_knn(key, k=5)  # Mejor pasar memoryview
        """
        self._check_alive()

        # Normalizar bytes -> bytearray (from_buffer requiere objeto mutable)
        if isinstance(key, bytes):
            key = bytearray(key)
        
        key_ptr = (c_uint8 * 1).from_buffer(key)

        knnHandle = self._dll.SCBR_GetKNN(
            self._nativeHandle,
            cast(key_ptr, c_void_p),
            c_size_t(len(key)),
            c_uint32(k),
            return_keys
        )

        if not knnHandle:
            raise RuntimeError("nativeGetKNN devolvió handle nulo")

        return SCBR_KNNResultWrapper(knnHandle)

    def save_to_file(self, path: str) -> bool:

        self._check_alive()
        return self._dll.SCBR_SaveCaseBaseToFile(self._nativeHandle, path.encode())


    def size(self) -> int:
        self._check_alive()

        return self._dll.SCBR_GetCaseBaseSize(
            self._nativeHandle
        )
    
    def set_reorder_config_from_file(self, path: str) -> bool:

        self._check_alive()
        return self._dll.SCBR_SetCaseBaseReorderConfigFromFile(self._nativeHandle, path.encode())

    # ===========================
    # Gestión de ciclo de vida
    # ===========================


    def close(self) -> None:
       if not self._destroyed:
            self._dll.SCBR_DestroyCaseBase(
                self._nativeHandle
            )
            self._destroyed = True
            self._nativeHandle = None


    def _check_alive(self) -> None:
        if self._destroyed or self._nativeHandle is None:
            raise RuntimeError("CaseBase ya destruido")
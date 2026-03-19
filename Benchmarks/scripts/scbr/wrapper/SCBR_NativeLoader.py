# scbr/wrapper/SCBR_NativeLoader.py
import ctypes
import os
from ctypes import c_void_p, c_uint32, c_bool, c_char_p, c_size_t
from typing import Optional

class SCBR_NativeLoader:
    """
    Clase responsable de cargar la DLL y configurar las llamadas a las funciones del API de C++.
    """
     
    # Atributos de clase

    _dll: Optional[ctypes.CDLL] = None   # Guarda la DLL cargada
    _configured: bool = False

    # Métodos 

    @classmethod
    def load_library(cls, name: str = "SortedCBR_core.dll") -> ctypes.CDLL:
        """
        Carga la DLL nativa si no se ha cargado todavía.
        Si la carga, ademas configura el API (argtypes/restype) para todas las funciones.
        Args:
            name (str): Nombre del archivo DLL
        Returns:
            ctypes.CDLL: Objeto que representa la DLL cargada
        """
        if cls._dll is not None:
            return cls._dll  # Ya cargada

        project_root: str = os.getcwd()
        dll_path: str = os.path.join(project_root, name)

        if not os.path.exists(dll_path):
            raise FileNotFoundError(f"DLL no encontrada en: {dll_path}")

        print(f"Cargando DLL desde: {dll_path}")
        cls._dll = ctypes.CDLL(dll_path)

        cls._configure_api()  # Configura la API tras cargar la DLL

        return cls._dll

    @classmethod
    def get_dll(cls) -> ctypes.CDLL:
        """
        Devuelve la DLL cargada.
        Lanza error si no se ha cargado aún.
        """
        if cls._dll is None:
            raise RuntimeError("DLL no cargada. Llama a load_library() primero")
        return cls._dll
    
    

    @classmethod
    def _configure_api(cls) -> None:
        
        """
        Configura todos los argtypes y restype de las funciones expuestas por la DLL.
        Se ejecuta una única vez tras cargar la DLL.
        """

        if cls._configured:
            return

        dll = cls._dll
        
        
        # CaseBase

        # void* SCBR_CreateCaseBase() 
        dll.SCBR_CreateCaseBase.argtypes = []
        dll.SCBR_CreateCaseBase.restype = c_void_p

        # bool SCBR_InitialiceCaseBase(void*, uint32_t, const char*, const char*, const char*, const char*)
        dll.SCBR_InitialiceCaseBase.argtypes = [
            c_void_p,  # handle
            c_uint32,  # serializationFormat
            c_char_p,  # compressionConfigPath
            c_char_p,  # reorderConfigPath
            c_char_p,  # orderDataSchemaPath
            c_char_p   # unorderDataSchemaPath
        ]
        dll.SCBR_InitialiceCaseBase.restype = c_bool

        # bool SCBR_LoadCaseBaseFromFile(void*, const char*)
        dll.SCBR_LoadCaseBaseFromFile.argtypes = [c_void_p, c_char_p]
        dll.SCBR_LoadCaseBaseFromFile.restype = c_bool

        # bool SCBR_InsertCase(void*, const void*, size_t, const void*, size_t)
        dll.SCBR_InsertCase.argtypes = [
            c_void_p,          # handle
            
            c_void_p,  # key
            c_size_t,  # keySize
            
            c_void_p,  # value
            c_size_t   # valueSize
        ]
        dll.SCBR_InsertCase.restype = c_bool

        # bool SCBR_DeleteCase(void*, const void*, size_t)
        dll.SCBR_DeleteCase.argtypes = [
            c_void_p,  # handle
            c_void_p,  # key
            c_size_t   # keySize
        ]
        dll.SCBR_DeleteCase.restype = c_bool

        # void* SCBR_GetKNN(const void*, const void*, size_t, uint32_t, bool)
        dll.SCBR_GetKNN.argtypes = [
            c_void_p,          # handle
            c_void_p,          # key
            c_size_t,          # keySize
            c_uint32,          # k
            c_bool             # returnKeys
        ]
        dll.SCBR_GetKNN.restype = c_void_p

        # bool SCBR_SaveCaseBaseToFile(const void*, const char*)
        dll.SCBR_SaveCaseBaseToFile.argtypes = [c_void_p, c_char_p]
        dll.SCBR_SaveCaseBaseToFile.restype = c_bool

        # void SCBR_DestroyCaseBase(void*)
        dll.SCBR_DestroyCaseBase.argtypes = [c_void_p]
        dll.SCBR_DestroyCaseBase.restype = None

        # uint32_t SCBR_GetCaseBaseSize(const void*)
        dll.SCBR_GetCaseBaseSize.argtypes = [c_void_p]
        dll.SCBR_GetCaseBaseSize.restype = c_uint32

        # bool SCBR_SetCaseBaseReorderConfigFromFile(void*, const char*)
        dll.SCBR_SetCaseBaseReorderConfigFromFile.argtypes = [c_void_p, c_char_p]
        dll.SCBR_SetCaseBaseReorderConfigFromFile.restype = c_bool



        # KNNResult

        # uint32_t SCBR_KNNResult_GetSize(const void*)
        dll.SCBR_KNNResult_GetSize.argtypes = [c_void_p]
        dll.SCBR_KNNResult_GetSize.restype = c_uint32

        # const void* SCBR_KNNResult_GetKey(const void*, uint32_t)
        dll.SCBR_KNNResult_GetKey.argtypes = [c_void_p, c_uint32]
        dll.SCBR_KNNResult_GetKey.restype = c_void_p

        # const void* SCBR_KNNResult_GetValue(const void*, uint32_t)
        dll.SCBR_KNNResult_GetValue.argtypes = [c_void_p, c_uint32]
        dll.SCBR_KNNResult_GetValue.restype = c_void_p

        # uint32_t SCBR_KNNResult_GetKeyBufferSize(const void*, uint32_t)
        dll.SCBR_KNNResult_GetKeyBufferSize.argtypes = [c_void_p, c_uint32]
        dll.SCBR_KNNResult_GetKeyBufferSize.restype = c_uint32

        # uint32_t SCBR_KNNResult_GetValueBufferSize(const void*, uint32_t)
        dll.SCBR_KNNResult_GetValueBufferSize.argtypes = [c_void_p, c_uint32]
        dll.SCBR_KNNResult_GetValueBufferSize.restype = c_uint32

        # uint32_t SCBR_KNNResult_GetEqualBits(const void*, uint32_t)
        dll.SCBR_KNNResult_GetEqualBits.argtypes = [c_void_p, c_uint32]
        dll.SCBR_KNNResult_GetEqualBits.restype = c_uint32

        # void SCBR_DestroyKNNResult(void*)
        dll.SCBR_DestroyKNNResult.argtypes = [c_void_p]
        dll.SCBR_DestroyKNNResult.restype = None

        # Marca como configurado para no repetirlo
        cls._configured = True
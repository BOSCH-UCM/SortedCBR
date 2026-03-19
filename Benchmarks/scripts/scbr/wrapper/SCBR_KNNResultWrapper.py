# scbr/wrapper/SCBR_KNNResultWrapper.py
from ctypes import c_void_p, c_uint8, c_uint32
from typing import List, Optional   
from .SCBR_NativeLoader import SCBR_NativeLoader

class SCBR_KNNResultWrapper:
    """
    Wrapper Python para KNNResult nativo.
    
    No se asume ningún formato de serialización.
    Los buffers devueltos apuntan a memoria nativa.
    Memoria gestionada por C++, liberada con close().
    
    Este wrapper debe ser creado únicamente desde CaseBaseWrapper.
    
    
    Los métodos get_all_keys() y get_all_values() realizan copias completas y son
    significativamente más costosos. No deben utilizarse en rutas críticas
    de rendimiento.

    IMPORTANTE - Ciclo de vida:
    - get_key() y get_value() devuelven memoryview que apuntan a memoria de C++
    - Los datos son válidos SOLO mientras este KNNResult no esté destruido
    - Llamar a close() invalida todos los memoryview pendientes
    - Si necesitas datos persistentes, usa get_all_keys() o get_all_values()

    """

    # Atributos
    _nativeHandle: c_void_p
    _destroyed: bool
    _dll: object

    # Constructor 
    def __init__(self, handle: c_void_p) -> None:
        """
        Solo debe ser llamado desde CaseBaseWrapper.
        """
        if handle == 0:
            raise ValueError("Handle inválido")

        self._dll = SCBR_NativeLoader.get_dll()

        #como recibimos directamente un c_void_p, no necesitamos llamar a addressof ni cast (c_void_p es lo que devuelve directamente el get_knn de la dll)
        self._nativeHandle = handle
        
        self._destroyed = False

    
    # ===========================
    # Métodos públicos
    # ===========================

    def get_size(self) -> int:
        """
        Devuelve el número de elementos encontrados.
        """
        self._check_alive()

        return self._dll.SCBR_KNNResult_GetSize(
            self._nativeHandle
        )
    
    def get_key(self, index: int) -> Optional[memoryview]:
        """
        Devuelve la key serializada como memoryview read-only.
        No se realiza copia de memoria. Apunta directamente a datos de C++.
        El buffer es devuelto como readOnly, ya que no está pensado para modificarse

        Importante: El buffer es válido solo mientras KNNResult no esté destruido.

        """
        self._check_alive()


        ptr : c_void_p = self._dll.SCBR_KNNResult_GetKey(
            self._nativeHandle,
            index
        )

        if not ptr:
            return None
        
        # si el puntero es válido, es seguro obtener el size del buffer 
        size  : c_uint32 = self._dll.SCBR_KNNResult_GetKeyBufferSize(
            self._nativeHandle,
            index
        )
        
        buffer = (c_uint8 * size).from_address(ptr)
        return memoryview(buffer).toreadonly()
        

    def get_value(self, index: int) -> Optional[memoryview]:
        """
       Devuelve el value serializado como memoryview read-only.
        No se realiza copia de memoria. Apunta directamente a datos de C++.
        El buffer es devuelto como readOnly, ya que no está pensado para modificarse

        Importante: El buffer es válido solo mientras KNNResult no esté destruido.


        """
        self._check_alive()


        ptr = self._dll.SCBR_KNNResult_GetValue(
            self._nativeHandle,
            index
        )

        if not ptr:
            return None
        
        # si el puntero es válido, es seguro obtener el size del buffer 
        size = self._dll.SCBR_KNNResult_GetValueBufferSize(
            self._nativeHandle,
            index
        )

        buffer = (c_uint8 * size).from_address(ptr)
        return memoryview(buffer).toreadonly()
    

    def get_equal_bits(self, index: int) -> int:
        """
        Devuelve el número de bits iguales para el elemento indicado.
        """
        self._check_alive()

        return self._dll.SCBR_KNNResult_GetEqualBits(
            self._nativeHandle,
            index
        )
    
    # ===========================
    # Métodos que realizan copia completa (costosos)
    # ===========================


    def get_all_keys(self) -> List[bytearray]:
      
        """
        Devuelve una lista con copias mutables de todas las keys.
        
        Operación costosa: realiza UNA COPIA de cada buffer desde C++.
        El bytearray es mutable porque son datos independientes de C++.
        No utilizar en entornos de alto rendimiento.
        
        Returns:
            Lista de bytearray mutables (copias independientes de C++)
        """

        self._check_alive()

        result: List[bytearray] = []
        size: int = self.get_size()

        for i in range(size):
            ptr = self._dll.SCBR_KNNResult_GetKey(self._nativeHandle, i)
            
            if ptr:
                # Obtener tamaño del buffer
                size_val = self._dll.SCBR_KNNResult_GetKeyBufferSize(
                    self._nativeHandle, i
                )
                
                # Crear ctypes array apuntando a memoria C++ (sin copia)
                buffer = (c_uint8 * size_val).from_address(ptr)
                
                # UNA SOLA COPIA: ctypes array → bytearray
                result.append(bytearray(buffer))

        return result

    def get_all_values(self) -> List[bytearray]:

        """
        Devuelve una lista con copias mutables de todos los values.
        
        Operación costosa: realiza UNA COPIA de cada buffer desde C++.
        El bytearray es mutable porque son datos independientes de C++.
        No utilizar en entornos de alto rendimiento.
        
        Returns:
            Lista de bytearray mutables (copias independientes de C++)
        """

        self._check_alive()

        result: List[bytearray] = []
        size: int = self.get_size()

        for i in range(size):
            ptr = self._dll.SCBR_KNNResult_GetValue(self._nativeHandle, i)
            
            if ptr:
                # Obtener tamaño del buffer
                size_val = self._dll.SCBR_KNNResult_GetValueBufferSize(
                    self._nativeHandle, i
                )
                
                # Crear ctypes array apuntando a memoria C++ (sin copia)
                buffer = (c_uint8 * size_val).from_address(ptr)
                
                # UNA SOLA COPIA: ctypes array → bytearray
                result.append(bytearray(buffer))

        return result


    # ===========================
    # Gestión de ciclo de vida
    # ===========================
    
    def close(self) -> None:
        """
        Libera la memoria del KNNResult nativo, no debe accederse a este objeto despues de llamar a close.
        """
        if not self._destroyed:
            self._dll.SCBR_DestroyKNNResult(
                self._nativeHandle
            )
            self._destroyed = True
            self._nativeHandle = None



    def _check_alive(self) -> None:
        """
        Comprueba que el objeto no ha sido destruido.
        """
        if self._destroyed or self._nativeHandle is None:
            raise RuntimeError("KNNResult ya destruido")
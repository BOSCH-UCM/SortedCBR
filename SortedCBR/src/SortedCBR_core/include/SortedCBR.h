#pragma once

#include <cinttypes>

//Macros para las exportaciones de las funciones de la dll
#ifdef EXPORTING_LIB
#define SCBR_API __declspec(dllexport)   // Cuando se compila la DLL
#else
#define SCBR_API __declspec(dllimport)   // Cuando se usa la DLL
#endif



enum class SerializationFormat {

	FLATBUFFERS,
	PROTOBUFFERS,
	RAPID_JSON,
	MAX_ENUM_VALUE
	//...
};



//class A {
extern "C" {

	/**
	* @brief crea una instancia de una base de casos y devuelve un puntero a ella
	* 
	* @note el usuario es responsable de liberar la memoria de este objeto llamando a SCBR_DestroyCaseBase
	*
	* @return un puntero valido a una nueva base de casos, nullptr si falla algo
	*/
	SCBR_API void* SCBR_CreateCaseBase();

	/**
	 * @brief inicializa una base de casos con los datos esenciales para su funcionamiento
	 *
	 * @param caseBase puntero a la base de casos 
	 * @param serializationFormat indice del formato de serializacion que va a utilizar para funcionar la base de 
	 * casos (Flatbuffers, JSON, ProtocolBuffers...) NOTA: de momento NO se utiliza
	 * @param compressionConfigPath ruta al fichero de configuracion de compresion
	 * @param reorderConfigPath ruta al fichero de configuracion de reordenacion
	 * @param orderDataSchemaPath ruta al schema de los datos que SI tienen orden (la key de la base de casos)
	 * @param unorderDataSchemaPath ruta al schema de los datos que NO tienen orden (el value de la base de casos)
	 * 
	 * @note las rutas a los schemas , son rutas a ficheros concretos dependientes del sistema de serializacion que se utilice
	 * y las necesitamos principalmente para poder utilizar correctamente reflexion en tiempo de ejecucion
	 * 
	 * @note la "orderData", suele corresponder con la descripcion de un caso, la "unorderData" suele corresponder con
	 * la accion y el result de un caso, pero el usuario lo puede utilizar como necesite. Es importante saber que 
	 * "orderData" sera lo unico que se utilice a la hora de recuperar los KNN
	 * 
	 * @return true si la inicializacion se ha completado con exito, false en otro caso
	 */
	SCBR_API bool SCBR_InitialiceCaseBase( //mal nombre, se escrible Initialize, con "ze"
		void* caseBase,
		uint32_t serializationFormat,
		const char* compressionConfigPath,
		const char* reorderConfigPath,
		const char* orderDataSchemaPath,
		const char* unorderDataSchemaPath
	);

	/**
	 * @brief lee una base de casos almacenada en un fichero y la carga en memoria
	 *
	 * @param caseBase puntero a la base de casos
	 * @param caseBasePath ruta al fichero que contiene la base de casos
	 * @return true si la carga se ha completado con exito, false en otro caso
	 */
	SCBR_API bool SCBR_LoadCaseBaseFromFile(
		void* caseBase,
		const char* caseBasePath
	);

	/**
	 * @brief inserta un nuevo caso a la base de casos
	 * 
	 * @param caseBase puntero a la base de casos
	 * 
	 * @param key puntero a un objeto serializado (el objeto concreto dependera del sistema de serializacion elegido),
	 * con la informacion relativa a los campos que SI tienen orden de un caso
	 * @param keySize size en bytes del objeto de "Key" serializado
	 * 
	 * @param value puntero a un objeto serializado (el objeto concreto dependera del sistema de serializacion elegido),
	 * con la informacion relativa a los campos que NO tienen orden de un caso
	 * @param valueSize  size en bytes del objeto de "Value" serializado
	 * 
	 * @note generalmente, key es la descripcion de un caso, y value contiene la accion y el resultado, pero el usuario
	 * puede utilizarlo como necesite. Es importante tener en cuenta que key es lo unico que se va a usar para comparar
	 * y encontrar los KNN
	 * 
	 * 
	 * 
	 * @return true si el caso se ha podido insertar correctamente, false en otro caso
	 */
	SCBR_API bool SCBR_InsertCase(
		void* caseBase,
		const void* key, size_t keySize,
		const void* value, size_t valueSize
	);

	/**
	 * @brief elimina un caso de la base de casos
	 * 
	 * @param caseBase puntero a la base de casos
	 * @param key puntero a un objeto serializado (el objeto concreto dependera del sistema de serializacion elegido),
	 * con la informacion relativa a los campos que SI tienen orden de un caso
	 * @param keySize size en bytes del objeto de "Key" serializado
	 * 
	 * @note generalmente, key es la descripcion de un caso, y value contiene la accion y el resultado, pero el usuario
	 * puede utilizarlo como necesite. Es importante tener en cuenta que key es lo unico que se va a usar para comparar
	 * y encontrar los KNN
	 * 
	 * @return true si el caso se ha podido eliminar correctamente, false en otro caso
	 */
	SCBR_API bool SCBR_DeleteCase(
		void* caseBase,
		const void* key, size_t keySize
	);


	/**
	 * @brief obtiene los K vecinos mas cercanos a un caso en concreto 
	 * 
	 * @param caseBase puntero a la base de casos
	 * @param key puntero a un objeto serializado (el objeto concreto dependera del sistema de serializacion elegido),
	 * con la informacion relativa a los campos que SI tienen orden de un caso
	 * @param keySize size en bytes del objeto de "Key" serializado
	 * @param k numero de vecinos mas cercanos que se quiere obtener
	 * @param returnKeys si es true, se devolveran tambien los "key" correspondientes a los casos mas cercanos, si es false
	 * no se devolveran los "key" (es mas rapido si no devuelve los "key"). Valor default = false
	 * 
	 * @note geneneralmente no interesa devolver los "key" , ya que lo que se usa para evaluar son los "value" , pero puede ser
	 * interesante devolverlo en ciertos escenarios como por ejemplo para debuggear , por lo que se mantiene la opcion. Si no 
	 * se van a utilizar los "key", se recomienda NO devolverlos, ya que es bastante mas rapido al evitar tener que copiar
	 * y serializar todos esos datos 
	 * 
	 * @note el usuario es respondable de liberar la memoria de este objeto llamando a SCBR_DestroyKNNResult
	 * 
	 * @return un puntero a un objeto del tipo CaseBase::KNNResult que contiene toda la informacion correspondiente a los KNN encontrados de la siguiente manera:
	 * - size : numero de casos encontrados, si es 0 es porque la base de casos esta vacia, si es menor que el parametro k original,
	 * indica que la base de casos tiene un tamaño menor al k original
	 * - keys : vector de punteros a los objetos serializados de las "keys" encontradas (SOLO si returnKeys es true)
	 * - values : vector de punteros a los objetos serializados de los "values" encontrados
	 * - nEqualBits : vector de uint32_t, en el que se indica el numero de bits iguales al parametro "key", de todos los KNN encontrados
	 * Los casos se devuelven ordenado de mas cercano a mas lejanos y mantienen el orden entre las distintas estructuras
	 * devueltas. El nEqualBits nos sirve para saber cuan parecidos son los casos y poder decidir la respuesta en funcion a un
	 * umbral por ejemplo.
	 *  
	 */
	SCBR_API void* SCBR_GetKNN(
		const void* caseBase,
		const void* key, size_t keySize, 
		uint32_t k,
		bool returnKeys = false
	);



	/**
	 * @brief guarda la informacion de la base de casos en un fichero 
	 * 
	 * @param caseBase puntero a la base de casos
	 * @param caseBasePath ruta al fichero donde se va a almacenar la base de casos (si ya existe lo sobreescribe)
	 * @return true si se ha guardado correctamente la base de casos, false en otro caso
	 */
	SCBR_API bool SCBR_SaveCaseBaseToFile(
		const void* caseBase,
		const char* caseBasePath
	);


	/**
	 * @brief destruye una instancia de una base de casos
	 * 
	 * @note NO guarda la informacion de la base de casos en ningun sitio, solo se encarga de destruir el objeto
	 * 
	 * @param caseBase puntero a la base de casos que se quiere eliminar
	 */
	SCBR_API void SCBR_DestroyCaseBase(
		void* caseBase
	);


	/**
	 * @brief devuelve el numero de casos almacenados en la base de casos
	 * 
	 * @param caseBase puntero a la base de casos que se quiere consultar
	 * 
	 * @return el numero de casos almacenados en la base de casos
	 */
	SCBR_API uint32_t SCBR_GetCaseBaseSize(
		const void* caseBase
	);

	
	/**
	 * @brief cambia la configuracion de reordenacion de la base de casos por la configuracion indicada en el fichero
	 * 
	 * @note cambia el orden de todos los elementos de la base de casos, por lo que puede ser una operacion costosa si la base de casos esta 
	 * muy llena 
	 * 
	 * @note Notese que si la base de casos se habia creado a partir de un fichero con los casos, dicho fichero NO sera modificado
	 * a no ser que se llame explicitamente a SCBR_SaveCaseBaseToFile 
	 * 
	 * @param caseBase puntero a la base de casos
	 * @param newReorderConfigPath ruta al fichero de configuracion de reordenacion 
	 * 
	 * @return true si se ha conseguido cambiar la configuracion correctamente, false en otro caso  
	 */
	SCBR_API bool SCBR_SetCaseBaseReorderConfigFromFile(
		void* caseBase,
		const char* newReorderConfigPath
	);



#pragma region Metodos de KNN result

	// Devuelve el número de elementos encontrados

	/**
	 * @param knnResult puntero a un objeto CaseBase::KNNResult
	 * 
	 * @return el numero de elementos encontrados en este knnResult
	 */
	SCBR_API uint32_t SCBR_KNNResult_GetSize(const void* knnResult);


	/**
	 * @brief Accede a un key serializado dentro de un knnResult por indice
	 * 
	 * @param knnResult puntero a un objeto CaseBase::KNNResult
	 * @param index indice del objeto key serializado
	 * 
	 * @note importante const void*, modificar el buffer puede romper offsets o estructura interna
	 * 
	 * @return un puntero al buffer con el objeto serializado, NO se debe modificar el objeto devuelto, nullptr si el knnResult tiene un size <= index
	 */
	SCBR_API const void* SCBR_KNNResult_GetKey(const void* knnResult, uint32_t index);

	/**
	* @brief Accede a un value serializado dentro de un knnResult por indice
	*
	* @param knnResult puntero a un objeto CaseBase::KNNResult
	* @param index indice del objeto value serializado
	*
	* @note importante const void*, modificar el buffer puede romper offsets o estructura interna
	*
	* @return un puntero al buffer con el objeto serializado, NO se debe modificar el objeto devuelto, nullptr si el knnResult tiene un size <= index
	*/
	SCBR_API const void* SCBR_KNNResult_GetValue(const void* knnResult, uint32_t index);

	/**
	 * @brief Accede al número de bits iguales con respecto al objeto key de la consulta, de un elemento concreto 
	 *
	 * @param knnResult puntero a un objeto CaseBase::KNNResult
	 * @param index indice del objeto que se quiere consultar 
	 *
	 * @note importante const void*, modificar el buffer puede romper offsets o estructura interna
	 *
	 * @return el numero bits iguales al objeto key de la consulta, -1 si el knnResult tiene un size <= index
	 */
	SCBR_API uint32_t SCBR_KNNResult_GetEqualBits(const void* knnResult, uint32_t index);


	/**
	 * @param knnResult puntero a un objeto CaseBase::KNNResult
	 * @param index indice del objeto que se quiere consultar
	 * 
	 * @note esta funcion esta pensada para ser llamada desde el API de los wrappers 
	 * de los diferentes lenguajes, aunque tambien puede llamarse por el usuario con propositos meramente
	 * informativos 
	 * 
	 * @note si no hay keys en el objeto knnResult, cualquier indice sera invalido
	 * 
	 * 
	 * @return el size en bytes del objeto key serializado, -1 si el index es invalido
	 */
	SCBR_API uint32_t SCBR_KNNResult_GetKeyBufferSize(const void* knnResult, uint32_t index);


	/**
	 * @param knnResult puntero a un objeto CaseBase::KNNResult
	 * @param index indice del objeto que se quiere consultar
	 *
	 * @note esta funcion esta pensada para ser llamada desde el API de los wrappers 
	 * de los diferentes lenguajes, aunque tambien puede llamarse por el usuario con propositos meramente
	 * informativos 
	 * 
	 * @return el size en bytes del objeto value serializado, -1 si el index es invalido
	 */
	SCBR_API uint32_t SCBR_KNNResult_GetValueBufferSize(const void* knnResult, uint32_t index);


	/**
	 * @brief elimina la memoria relacionada con los buffers de serializacion devueltos en el KNNResult, elimina tambien el objeto KNNResult
	 *
	 * despues de llamar a este metodo, tanto el puntero como los buffers de serializacion quedan invalidos y liberados
	 *
	 * @param knnResult puntero al KNNResult que se va eliminar
	 */
	SCBR_API void SCBR_DestroyKNNResult(
		void* knnResult
	);

#pragma endregion

};

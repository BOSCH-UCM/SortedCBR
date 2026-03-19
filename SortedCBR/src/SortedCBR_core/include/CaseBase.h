#pragma once

#include <string>
#include <vector>
#include <algorithm>
#include <set>
#include <iostream>
#include <fstream>
#include <sstream>
#include <map>
#include <bit>
#include <cstring>

#include "flatbuffers/flatbuffer_builder.h"

#include "Logger.h"

namespace reflection {
	struct Schema;
	struct Object;
}

class CaseBase {

public:

#pragma region API principal

	bool init(
		uint32_t serializationFormat,
		const std::string compressionConfigPath,
		const std::string reorderConfigPath,
		const std::string orderDataSchemaPath,
		const std::string unorderDataSchemaPath //cambiar esto en el futuro para que la inicializacion no sea dependiente del sistema de serializacion
	);


	//TODO: revisar y mejorar gestion de errores
	//TODO: ajustar endianness
	bool loadFromFile(const std::string caseBasePath);

	//TODO: cambiar firma por usar un tipo custom que englobe ambos parametros
	//TODO: mejorar mensajes de error, se puede dar un mensaje de error para ver exactamente que buffer ha fallado
	bool insertCase(
		const void* key, size_t keySize, 
		const void* value, size_t valueSize 
	);

	bool deleteCase(const void* key, size_t keySize);

	//TODO: definir politca de eleccion de mas cercanos, por diferencia o priorizar numero de bits iguales, valorar hacerla parametrizable
	void* getKNN(
		const void* key, size_t keySize,
		uint32_t k,
		bool returnKeys = false
	) const;

	//TODO: revisar y mejorar gestion de errores
	//TODO: ajustar endianness
	bool saveToFile(const std::string caseBasePath) const;


	void release();


	inline uint32_t getSize() const {
		return _map.size();
	}

	bool setReorderConfigFromFile(const std::string newReorderConfigPath);


#pragma endregion

	struct KNNResult {

		uint32_t size = 0; //numero de elementos encontrados


		std::vector<void*> keys;		//punteros a flatbuffers de keys, solo si returnKeys == true
		std::vector<void*> values;	//punteros a flatbuffers de values
		std::vector<uint32_t> nEqualBits; //vector con el numero de bits iguales

		std::vector<void*> builders;//punteros a builders , necesarios para borrar correctamente la memoria. Tambien guardan informacion del size real de los buffers
	};

private:



	struct CompressionValueInfo {

		std::string typeName; //cambiar por enum
		std::string attributeName; //necesario para la reflexion
		uint32_t nBits;
	};


	//formato de serializacion que se esta utilizando
	uint32_t _serializationFormat;
	
	//para cada atributo, se indica el tipo (para saber como comprimirlo) , el nombre (para buscarlo en el formato de serializacion) y el numero de bits que va a ocupar
	std::vector<CompressionValueInfo> _orderDataCompressionInfo;

	//vector de size n (siendo n el size de un caso comprimido), cada numero indica el indice de la posicion del bit
	std::vector<uint32_t> _orderDataReorderInfo;

	std::vector<CompressionValueInfo> _unorderDataCompressionInfo;


	uint32_t _nBitsKey;
	uint32_t _nBitsValue;

	uint32_t _nBytesKey;
	uint32_t _nBytesValue;



	// Comparador lexicografico para map
	// KeyComparer compara POR CONTENIDO, no por dirección.
	// La memoria apuntada DEBE ser inmutable tras la inserción.

	struct KeyComparer {


	public:
		size_t compareSize = 0;

		KeyComparer(size_t len) : compareSize(len) {}
		KeyComparer() {};


		bool operator()(const uint8_t* a, const uint8_t* b) const {

			//usamos comparacion de memoria porque es bastante mas rapido
			return std::memcmp(a, b, compareSize) < 0;
		}
	};

	KeyComparer _keyComparer;
	std::map<uint8_t*, uint8_t*,KeyComparer> _map;



#pragma region Flatbuffers

	//TODO: mover fuera de CaseBase para poder elegir el metodo de serializacion

	//guarda la info del schema, no borrar
	std::string _bfbsFileKey;
	std::string _bfbsFileValue;

	//punteros constantes , el contenido al que apuntan no se puede modificar, apuntan al string _bfbfsFile
	//Schema y Object , heredan de Table

	//el _schema sirve basicamente para acceder a los Object
	const reflection::Schema* _schemaKey;
	const reflection::Schema* _schemaValue;


	//los Object, sirven para acceder a cosas como el nombre , o la lista de Fields (que son de tipo Table)
	// _rootTable es Object base , con el que podemos acceder a los fields principales, si uno de esos fields es un tipo 
	// complejo, accederiamos primero al object que lo representa (usando el schema) y luego a sus fields
	const reflection::Object* _rootTableKey;
	const reflection::Object* _rootTableValue;

#pragma endregion


	//funciones de inicializacion

	//TODO: mejorar gestion de errores
	bool loadCompressionData(
		std::vector<CompressionValueInfo>& compressionDataKey,
		std::vector<CompressionValueInfo>& compressionDataValue,
		std::string compressionConfigPath
	);

	bool loadReorderData(std::vector<uint32_t>& reorderData, std::string reorderConfigPath);


	bool setupBfbs(
		std::string bfbsPath,
		std::string& bfbsFileVar,
		const reflection::Schema*& _schemaVar,
		const reflection::Object*& _rootTableVar
	);

	
	//TODO: revisar lectura de valores uint32 y int32, para capturar negativos pero evitar perder rango de valores
	bool parseCompressionLine(
		const std::string& line,
		CompressionValueInfo& outVar,
		std::string& errorMsg
	);

	bool parseNbitsLine(
		const std::string& line,
		const std::string& expectedName,
		uint32_t& outValue,
		std::string& errorMsg
	);


	//funciones para parsear flatbuffer* a byteBuffer* y viceversa


	//TODO: verificar que el buffer que hemos pasado, corresponde con la root que vamos a usar 
	uint8_t* parseFlatbufferToByteBuffer(
		const void* flatbufferPointer, size_t flatbufferSize,
		uint32_t byteBufferSize,
		const std::vector<CompressionValueInfo>& compressionInfo,
		const std::vector<uint32_t>* reorderInfoPointer,
		const reflection::Object* rootTable,
		const reflection::Schema* schema
	) const ;


	//TODO: ajustar size de flatbuffers devueltos y pensar en optimizaciones de uso de memoria
	flatbuffers::FlatBufferBuilder* parseByteBufferToFlatbuffer(
		const uint8_t* byteBufferPointer,
		uint32_t flatbufferSize,
		const std::vector<CompressionValueInfo>& compressionInfo,
		const std::vector<uint32_t>* reorderInfoPointer,
		const reflection::Object* rootTable
	) const ;


	//funciones para escribir bit a bit


	//escribe en buffer pointer, 
	// bitPosInBuffer es MSB-first
	// bitPosInValue es LSB-first
	inline void writeInBuffer(
		uint32_t value,
		int bitPosInValue,
		int bitPosInBuffer,
		uint8_t* bufferPointer
	) const
	{
		const uint8_t bit = (static_cast<uint32_t>(value) >> bitPosInValue) & 1u;//quedarnos con el valor 1 o 0

		const int byteIndex = bitPosInBuffer >> 3; //division entre 8 con puertas logicas
		const int bitIndex = 7 - (bitPosInBuffer & 7);  //modulo 8 con puertas logicas

		const uint8_t mask = uint8_t(1u << bitIndex);
		
		//usar esto en lugar de if/else para evitar brach

		bufferPointer[byteIndex] =
			(bufferPointer[byteIndex] & ~mask) | (bit * mask);

	}

	// bitPosInBuffer es MSB-first
	// bitPosInValue es LSB-first
	inline void readFromBuffer(
		uint32_t& value,
		int bitPosInValue,
		int bitPosInBuffer,
		const uint8_t* bufferPointer
	) const
	{
		// Calcular el byte donde está el bit del buffer
		const int byteIndex = bitPosInBuffer >> 3;   // división por 8
		const int bitIndex = 7 - (bitPosInBuffer & 7);   // resto mod 8

		// Leer el byte del buffer
		const uint8_t byte = bufferPointer[byteIndex];

		// Extraer el bit deseado (0 o 1)
		const uint32_t bit = (byte >> bitIndex) & 1u;


		// Escribir ese bit en la posición deseada del valor,
		// limpiando primero el bit destino y luego insertando el nuevo valor
		value = (value & ~(1u << bitPosInValue)) | (bit << bitPosInValue);
	}


	//funciones para insertar casos en la lista de mas similares

	//TODO : intentar refactorizar para no usar 2 metodos iguales
	void insertCasesFromIteratorForward(
		uint8_t* keyByteBuffer,
		std::set<std::pair<uint32_t, uint8_t*>, std::greater<std::pair<uint32_t, uint8_t*>>>& mostSimilars,
		std::map<uint8_t*, uint8_t*, KeyComparer>::const_iterator& iterator,
		uint32_t maxCases
	) const;

	void insertCasesFromIteratorBackward(
		uint8_t* keyByteBuffer,
		std::set<std::pair<uint32_t, uint8_t*>, std::greater<std::pair<uint32_t, uint8_t*>>>& mostSimilars,
		std::map<uint8_t*, uint8_t*, KeyComparer>::const_reverse_iterator& iterator,
		uint32_t maxCases
	) const;


	bool tryInsertCase(
		uint8_t* newCaseKey,
		uint8_t* originalKeyBufferPointer, //la key con la que se llama al knn, la query
		std::set<std::pair<uint32_t, uint8_t*>, std::greater<std::pair<uint32_t, uint8_t*>> >& mostSimilars,
		uint32_t maxCases
	) const;

	//devuelve el numero de bits iguales en 2 cadenas de bits de size nBytes
	inline uint32_t countFirstEqualBits(
		const uint8_t* a,
		const uint8_t* b,
		size_t nBytes
	) const {
		uint32_t result = 0;
		size_t i = 0;

		// Procesar por bloques de 64 bits
		for (; i + 8 <= nBytes; i += 8) {
			uint64_t x, y;
			std::memcpy(&x, a + i, 8);
			std::memcpy(&y, b + i, 8);

			uint64_t diff = x ^ y;

			if (diff == 0) {
				result += 64;
			}
			else {
				// contar bits iguales desde el MSB
				result += std::countl_zero(diff);
				return result;
			}
		}

		// Resto byte a byte
		for (; i < nBytes; ++i) {
			uint8_t diff = a[i] ^ b[i];

			if (diff == 0) {
				result += 8;
			}
			else {
				result += std::countl_zero(static_cast<uint8_t>(diff));
				return result;
			}
		}

		return result;
	}

	// Función auxiliar para aplicar permutación de bits
	// 
	// srcBuffer: buffer original
	// dstBuffer: buffer temporal donde escribimos los bits reordenados
	// oldReorder: vector con la posición original de cada bit
	// newReorder: vector con la posición nueva de cada bit
	// nBytes: tamaño del buffer en bytes
	/*
		5,4,3,2,1,0
		3,2,5,4,0,1

		1,0,0,0,0,0 -> 0,0,0,0,0,1
		1,0,0,0,0,0 -> 0,0,0,1,0,0

		newBuffer[newReorder[0]] = oldbuffer[oldReorder[0]]
	*/
	inline void applyBitReorder(
		const uint8_t* srcBuffer, uint8_t* dstBuffer,
		const std::vector<uint32_t>& oldReorder,
		const std::vector<uint32_t>& newReorder,
		size_t nBytes)
	{
		// Inicializar buffer destino
		std::memset(dstBuffer, 0, nBytes);

		size_t nBits = oldReorder.size();
		for (size_t i = 0; i < nBits; ++i) {
			uint32_t bitVal = 0;

			// Leemos el bit del srcBuffer
			readFromBuffer(bitVal, 0, oldReorder[i], srcBuffer);

			// Escribimos el bit en dstBuffer 
			writeInBuffer(bitVal, 0, newReorder[i], dstBuffer);
		}
	}


	inline void debugPrintBufferBits(const uint8_t* buffer, size_t size) const
	{
		if (!buffer || size == 0)
		{
			SCBR_DEBUG_LOG("[empty]");

			return;
		}

		std::ostringstream oss;

		for (size_t i = 0; i < size; ++i)
		{
			oss << "[";

			// MSB-first: bit 7 → bit 0
			for (int bit = 7; bit >= 0; --bit)
			{
				uint8_t bitValue = (buffer[i] >> bit) & 1u;
				oss << static_cast<int>(bitValue);

				if (bit != 0)
					oss << ",";
			}

			oss << "]";

			if (i != size - 1) {
				oss << " ";
			}
			else {
				oss << '\n';
			}
		}

		SCBR_DEBUG_LOG(oss.str());

	}



};


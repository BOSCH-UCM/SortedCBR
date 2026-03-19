#pragma once
#include "CaseBase.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <unordered_set>

#include <algorithm>

#include <charconv>  // c++ 17 

#include "flatbuffers/flatbuffers.h"
#include "flatbuffers/reflection.h"
#include "flatbuffers/verifier.h"
#include "flatbuffers/util.h"

#include "flatbuffers/reflection.h"

#include <flatbuffers/reflection_generated.h>


bool CaseBase::init(
	uint32_t serializationFormat,
	const std::string compressionConfigPath,
	const std::string reorderConfigPath,
	const std::string orderDataSchemaPath,
	const std::string unorderDataSchemaPath
)
{
	_serializationFormat = serializationFormat;

	bool ret;

	ret = loadCompressionData(
		_orderDataCompressionInfo,
		_unorderDataCompressionInfo,
		compressionConfigPath);

	if (!ret) {

		SCBR_ERROR_LOG("Error cargando la configuracion de compression");

		return false;
	}

	ret = loadReorderData(_orderDataReorderInfo, reorderConfigPath);

	if (!ret) {

		SCBR_ERROR_LOG("Error cargando la configuracion de reordenacion");
		return false;
	}



	ret = setupBfbs(orderDataSchemaPath,_bfbsFileKey,_schemaKey,_rootTableKey);
	
	if (!ret) {

		SCBR_ERROR_LOG("Error cargando la configuracion de bfbs");
		return false;
	}

	ret = setupBfbs(unorderDataSchemaPath, _bfbsFileValue, _schemaValue, _rootTableValue);

	if (!ret) {

		SCBR_ERROR_LOG("Error cargando la configuracion de bfbs");
		return false;
	}


	//inicializacion del map
	_keyComparer = KeyComparer(_nBytesKey);  // N = cantidad de bytes a comparar
	_map = std::map<uint8_t*, uint8_t*, KeyComparer>(_keyComparer);

	SCBR_INFO_LOG("Inicializacion de la base de casos completada con exito");

	//inicializacion con exito
	return true;
}

bool CaseBase::loadFromFile(const std::string caseBasePath)
{
	std::ifstream in(caseBasePath, std::ios::binary);
	if (!in.is_open()) {
		
		SCBR_ERROR_LOG("No se pudo abrir el archivo de case base");

		return false;
	}

	uint32_t nBytesPerCaseFile = 0;
	uint32_t nBitsKeyFile = 0;
	uint32_t nBitsValueFile = 0;
	uint32_t nCasesFile = 0;

	in.read(reinterpret_cast<char*>(&nBytesPerCaseFile), sizeof(uint32_t));
	in.read(reinterpret_cast<char*>(&nBitsKeyFile), sizeof(uint32_t));
	in.read(reinterpret_cast<char*>(&nBitsValueFile), sizeof(uint32_t));
	in.read(reinterpret_cast<char*>(&nCasesFile), sizeof(uint32_t));

	if (!in) {

		SCBR_ERROR_LOG("Error leyendo cabecera");
		return false;
	}

	if (nBitsKeyFile != _nBitsKey || nBitsValueFile != _nBitsValue) {

		SCBR_ERROR_LOG("nBitsKey / nBitsValue no coinciden con compression config");
		return false;
	}

	uint32_t expectedBytes = _nBytesKey + _nBytesValue;

	if (nBytesPerCaseFile != expectedBytes) {
		SCBR_ERROR_LOG("nBytesPerCase inconsistente");
		return false;
	}

	uint32_t reorderSize = 0;
	in.read(reinterpret_cast<char*>(&reorderSize), sizeof(uint32_t));

	if (reorderSize != _orderDataReorderInfo.size()) {
		SCBR_ERROR_LOG("Reorder config size inconsistente");
		return false;
	}

	std::vector<uint32_t> reorderFile(reorderSize);
	in.read(reinterpret_cast<char*>(reorderFile.data()),
		reorderSize * sizeof(uint32_t));

	if (reorderFile != _orderDataReorderInfo) {
		SCBR_ERROR_LOG("Reorder config no coincide");
		return false;
	}

	_map.clear();

	for (uint32_t i = 0; i < nCasesFile; ++i) {

		//TODO: cambiar reserva aqui por usar la pool
		uint8_t* key = new uint8_t[_nBytesKey];
		uint8_t* value = new uint8_t[_nBytesValue];

		in.read(reinterpret_cast<char*>(key), _nBytesKey);
		in.read(reinterpret_cast<char*>(value), _nBytesValue);

		if (!in) {
			delete[] key;
			delete[] value;

			SCBR_ERROR_LOG("Error leyendo caso " << i);

			return false;
		}

		_map.emplace(key, value);
	}

	return true;
}

bool CaseBase::insertCase(
	const void* key, size_t keySize,
	const void* value, size_t valueSize
)
{
	uint8_t* keyByteBuffer = parseFlatbufferToByteBuffer(
		key,keySize,
		_nBytesKey,
		_orderDataCompressionInfo,
		&_orderDataReorderInfo,
		_rootTableKey,
		_schemaKey
	);

	uint8_t* valueByteBuffer = parseFlatbufferToByteBuffer(
		value, valueSize, 
		_nBytesValue,
		_unorderDataCompressionInfo,
		nullptr,
		_rootTableValue, 
		_schemaValue
	);


	//si ha fallado la creacion de alguno de los byteBuffers, devolvemos false
	if (keyByteBuffer == nullptr || valueByteBuffer == nullptr) {

		return false;
	}


	auto [it, inserted] = _map.emplace( keyByteBuffer, valueByteBuffer );

	if (!inserted) {
		delete[] keyByteBuffer;
		delete[] valueByteBuffer;

		SCBR_WARN_LOG("No se ha podido insertar el caso");

		return false;
	}

	return true;
}

bool CaseBase::deleteCase(const void* key, size_t keySize)
{
	uint8_t* keyByteBuffer = parseFlatbufferToByteBuffer(
		key,keySize,
		_nBytesKey,
		_orderDataCompressionInfo,
		&_orderDataReorderInfo,
		_rootTableKey,
		_schemaKey
	);


	//si ha fallado la creacion del byteBuffer, devolvemos false
	if (keyByteBuffer == nullptr) {
		
		return false;
	}

	auto it = _map.find(keyByteBuffer);

	if (it == _map.end()) {

		SCBR_WARN_LOG("No se ha podido eliminar el caso, key no encontrada");

		delete[] keyByteBuffer;  // liberar el buffer que acabamos de crear
		return false;
	}

	delete[] it->first;   // key
	delete[] it->second;  // value


	_map.erase(it);

	delete[] keyByteBuffer;  // liberar el buffer que acabamos de crear

	return true;
}

void* CaseBase::getKNN(
	const void* key, size_t keySize,
	uint32_t k,
	bool returnKeys
) const 
{
	KNNResult* result = new KNNResult();

	//obtenemos el buffer en bytes de la key
	uint8_t* keyByteBuffer = parseFlatbufferToByteBuffer(
		key,keySize,
		_nBytesKey,
		_orderDataCompressionInfo,
		&_orderDataReorderInfo,
		_rootTableKey,
		_schemaKey
	);


	//si falla la creacion del byteBuffer
	if (keyByteBuffer == nullptr) {

		//devolvemos un result con size = 0, que se interpretara como error 
		return result;
	}

	
	//iteradores para buscar los casos mas cercanos

	//TODO: verificar si esta bien usado lower_bound y upper_bound o si deberia ser al reves
	auto forwardIt = _map.lower_bound(keyByteBuffer);
	auto backwardIt = std::make_reverse_iterator(forwardIt);

	//creamos un set pair<nEqualBits,keyByteBufferPointer> para obtener los casos mas similares 
	//en el set estan ordenados por nEqualBits, y en caso de empate por posicion de memoria pero nos da igual ya que en caso de empate 
	//que elemento conservar o eliminar no nos importa
	std::set<
		std::pair<uint32_t, uint8_t*>, //pair del set (contenido de los valores)
		std::greater<std::pair<uint32_t, uint8_t*>> //operador de ordenacion, (ORDEN DESCENDENTE, queremos primero los que tengan mas nEqualBits)
	> mostSimilars;


	//rellenar el set recorriendo el map con los iteradores
	insertCasesFromIteratorForward(
		keyByteBuffer,
		mostSimilars,
		forwardIt,
		k
	);

	insertCasesFromIteratorBackward(
		keyByteBuffer,
		mostSimilars,
		backwardIt, //aqui usamos el iterador backwards
		k
	);


	//convertir del set a KNN result


	//settear size
	result->size = mostSimilars.size();

	//los elementos en mostSimilars ya estan ordenados segun bits iguales
	for (auto& e : mostSimilars) {

		//settear el nEquealBits
		result->nEqualBits.push_back(e.first);


		uint8_t* elementKey = e.second;

		uint8_t* valueByteBufferPointer = (*(_map.find(elementKey))).second;

		debugPrintBufferBits(valueByteBufferPointer, _nBytesValue);

		flatbuffers::FlatBufferBuilder* valueFlatbufferBuilder = parseByteBufferToFlatbuffer(
			valueByteBufferPointer,
			1024, //size default, TODO: ajustar a un mejor size
			_unorderDataCompressionInfo,
			nullptr,
			_rootTableValue
		);
		void* valueFlatbufferPointer = valueFlatbufferBuilder->GetBufferPointer();

		//settear puntero al valor en un flatbuffer
		result->values.push_back(valueFlatbufferPointer);

		//agregar a la lista de builders para borrarlos despues
		result->builders.push_back(valueFlatbufferBuilder);


		//solo si hemos marcado returnKeys devolvemos tambien las keys
		if (returnKeys) {

			uint8_t* keyByteBufferPointer = (*(_map.find(elementKey))).first;

			debugPrintBufferBits(keyByteBufferPointer, _nBytesKey);


			flatbuffers::FlatBufferBuilder* keyFlatbufferBuilder = parseByteBufferToFlatbuffer(
				keyByteBufferPointer,
				1024, //size default, TODO: ajustar a un mejor size
				_orderDataCompressionInfo,
				&_orderDataReorderInfo,
				_rootTableKey
			);

			void* keyFlatbufferPointer = keyFlatbufferBuilder->GetBufferPointer();

			//settear puntero a la key en un flatbuffer
			result->keys.push_back(keyFlatbufferPointer);

			//agregar a la lista de builders para borrarlos despues
			result->builders.push_back(keyFlatbufferBuilder);
		}
	}


	delete keyByteBuffer;

	//devolvemos el puntero al struct que maneja el resultado del KNN 
	return (void*)result;
}

bool CaseBase::saveToFile(const std::string caseBasePath) const
{
	std::ofstream outputFile(caseBasePath, std::ios::binary);
	if (!outputFile.is_open()) {

		SCBR_ERROR_LOG("No se pudo abrir el archivo para escritura");
		return false;
	}


	uint32_t nBytesPerCase = _nBytesKey + _nBytesValue;

	uint32_t nCases = static_cast<uint32_t>(_map.size());

	outputFile.write(reinterpret_cast<const char*>(&nBytesPerCase), sizeof(uint32_t));
	outputFile.write(reinterpret_cast<const char*>(&_nBitsKey), sizeof(uint32_t));
	outputFile.write(reinterpret_cast<const char*>(&_nBitsValue), sizeof(uint32_t));
	outputFile.write(reinterpret_cast<const char*>(&nCases), sizeof(uint32_t));

	uint32_t reorderSize = static_cast<uint32_t>(_orderDataReorderInfo.size());
	outputFile.write(reinterpret_cast<const char*>(&reorderSize), sizeof(uint32_t));
	outputFile.write(reinterpret_cast<const char*>(_orderDataReorderInfo.data()),
		reorderSize * sizeof(uint32_t));

	for (const auto& [key, value] : _map) {
		outputFile.write(reinterpret_cast<const char*>(key), _nBytesKey);
		outputFile.write(reinterpret_cast<const char*>(value), _nBytesValue);
	}


	return !outputFile.fail();
}

void CaseBase::release()
{
	for (auto& entry : _map) {
		delete[] entry.first;   // key
		delete[] entry.second;  // value
	}

	_map.clear();
}

bool CaseBase::setReorderConfigFromFile(const std::string newReorderConfigPath)
{
	std::vector<uint32_t> newOrderDataReorderInfo;

	if (!loadReorderData(newOrderDataReorderInfo, newReorderConfigPath)) {

		SCBR_ERROR_LOG("Error al leer la configuracion del nuevo archivo de reordenacion");

		return false;
	}

	// Si no hay elementos, no hacemos nada
	if (_map.empty()) {

		SCBR_WARN_LOG("Warning : base de casos vacia, no se ha cambiado ningun elemento");

		_orderDataReorderInfo = std::move(newOrderDataReorderInfo);
		return true;
	}

	//si las configuraciones son iguales, tampoco hacemos nada
	if (_orderDataReorderInfo == newOrderDataReorderInfo) {

		SCBR_WARN_LOG("Warning : la nueva configuracion era igual a la anterior");
		return true;
	}

	// Cada case tiene un buffer de datos de _nBytesKey bytes

	std::map<uint8_t*, uint8_t*, KeyComparer> newMap = std::map<uint8_t*, uint8_t*, KeyComparer>(_keyComparer);

	uint8_t* newKey = new uint8_t[_nBytesKey];

	std::fill(newKey + _nBytesKey - 1, newKey + _nBytesKey, 0x00);


	for (auto& [keyPtr, value] : _map) { // asumiendo _map es std::unordered_map<void*, ValueType>
		uint8_t* keyBuffer = reinterpret_cast<uint8_t*>(keyPtr);


		// Aplicamos la permutación de bits
		applyBitReorder(keyBuffer, newKey,
			_orderDataReorderInfo, newOrderDataReorderInfo,
			_nBytesKey);

		std::memcpy(keyBuffer, newKey, _nBytesKey);

		newMap.emplace(keyPtr, value);
	}

	// Finalmente, actualizamos el reorder info
	_orderDataReorderInfo = std::move(newOrderDataReorderInfo);


	_map.swap(newMap);

	delete[] newKey;

	return true;
}


bool CaseBase::loadCompressionData(
	std::vector<CompressionValueInfo>& compressionDataKey,
	std::vector<CompressionValueInfo>& compressionDataValue,
	std::string compressionConfigPath
)
{
	SCBR_INFO_LOG("Leyendo configuracion del archivo de compresion :" << compressionConfigPath);


	std::ifstream file(compressionConfigPath);

	if (!file) {

		SCBR_ERROR_LOG("No se pudo abrir el archivo de configuracion de compresion, ruta del archivo : " +
			compressionConfigPath);

		
		return false;
	}
	
	std::string line;

	int lineNumber = 0;

	std::string error;

	std::string nBitsKeyExpectedName = "nBitsKey";
	std::string nBitsValueExpectedName = "nBitsValue";

	SCBR_DEBUG_LOG("Leyendo cabecera de configuracion... ");

	// leer la primera linea (nBitsKey)

	if (!std::getline(file, line)) {

		SCBR_ERROR_LOG("Error: archivo incompleto (falta la primera linea)");
		return false;
	}
	++lineNumber;

	if (!parseNbitsLine(line, nBitsKeyExpectedName, _nBitsKey, error)) {

		SCBR_ERROR_LOG("Error en línea " << lineNumber << ": " << error);

		return false;
	}
	else {

		SCBR_DEBUG_LOG("OK: " << nBitsKeyExpectedName << " = " << _nBitsKey);

		_nBytesKey = (_nBitsKey +7 ) / 8;
		
		SCBR_DEBUG_LOG("N Bytes key = " << _nBytesKey);
	}


	// leer la segunda linea (nBitsValue)


	if (!std::getline(file, line)) {

		SCBR_ERROR_LOG("Error: archivo incompleto (falta la segunda linea)");
		return false;
	}
	++lineNumber;

	if (!parseNbitsLine(line, nBitsValueExpectedName, _nBitsValue, error)) {

		SCBR_ERROR_LOG("Error en línea " << lineNumber << ": " << error);

		return false;
	}
	else {

		SCBR_DEBUG_LOG("OK: " << nBitsValueExpectedName << " = " << _nBitsValue);

		_nBytesValue = (_nBitsValue + 7) / 8;

		SCBR_DEBUG_LOG("N Bytes value = " << _nBytesValue);
	}


	//leer el resto de lineas (compression data)

	SCBR_DEBUG_LOG("Leyendo informacion de compression de atributos...");

	uint32_t nBitsKeyCounter = 0;
	uint32_t nBitsValueCounter = 0;
	
	while (std::getline(file, line)) {

		++lineNumber;

		if (line.empty()) continue; // ignorar líneas vacías

		CompressionValueInfo var;

		
		if (!parseCompressionLine(line, var, error)) {
			
			SCBR_ERROR_LOG("Error en línea " << lineNumber << ": " << error);

			return false;
		}
		else {

			SCBR_DEBUG_LOG("OK: " << var.typeName << " " << var.attributeName
				<< " = " << var.nBits);
		}


		//verificacion de que la suma de bits debe ser la indicada

		if (nBitsKeyCounter == _nBitsKey) {
			nBitsValueCounter += var.nBits;

			if (nBitsValueCounter > _nBitsValue) {

				SCBR_ERROR_LOG("Error : el numero de bits de value debe ser EXACTAMENTE IGUAL" << 
					" a la suma de los ultimos atributos del fichero de compression");

				return false;
			}

			//agregamos la informacion al vector correspondiente
			compressionDataValue.push_back(var);
		}
		else {
			nBitsKeyCounter += var.nBits;

			if (nBitsKeyCounter > _nBitsKey) {

				SCBR_ERROR_LOG("Error : el numero de bits de key debe ser EXACTAMENTE IGUAL" << 
					" a la suma de los primeros atributos del fichero de compression"
				);

				return false;
			}

			//agregamos la informacion al vector correspondiente
			compressionDataKey.push_back(var);
		}
		
	
	}

	if (nBitsKeyCounter != _nBitsKey || nBitsValueCounter != _nBitsValue) {

		SCBR_ERROR_LOG("Error, el valor de nBitsKey o de nBitsValue, no se corresponde con la suma de los valores leidos");

		return false;
	}


	return true;
}

bool CaseBase::loadReorderData(std::vector<uint32_t>& reorderData, std::string reorderConfigPath)
{
	SCBR_INFO_LOG("Leyendo configuracion del archivo de reordenacion :" << reorderConfigPath);

	std::ifstream file(reorderConfigPath);

	if (!file.is_open()) {

		SCBR_ERROR_LOG("No se pudo abrir el archivo de configuracion de reordenacion, ruta del archivo : " + reorderConfigPath);

		return false;
	}

	std::string line;
	std::string error;

	uint32_t _reorderNbitsKey;

	std::string nBitsKeyExpectedName = "nBitsKey";


	SCBR_DEBUG_LOG("Leyendo cabecera de reordenacion... ");

	// leer la primera linea (nBitsKey)

	if (!std::getline(file, line)) {

		SCBR_ERROR_LOG("Error: archivo incompleto (falta la primera linea)");

		return false;
	}

	if (!parseNbitsLine(line, nBitsKeyExpectedName, _reorderNbitsKey, error)) {

		SCBR_ERROR_LOG("Error en línea " << 1 << ": " << error);

		return false;
	}
	else {

		SCBR_DEBUG_LOG("OK: " << nBitsKeyExpectedName << " = " << _reorderNbitsKey);


		if (_reorderNbitsKey != _nBitsKey) {

			SCBR_ERROR_LOG("Error el numero de bits leido del archivo de reorder no se corresponde con el leido en el archivo de compression");

			return false;
		}
	}


	SCBR_DEBUG_LOG("Leyendo informacion de reordenacion de atributos...");

	//leer la segunda linea 

	if (!std::getline(file, line)) {

		SCBR_ERROR_LOG("Error: segunda linea del archivo vacia.");
		return false;
	}

	if (line.find(' ') != std::string::npos) {

		SCBR_ERROR_LOG("Error: hay espacios en la línea.");
		return false;
	}


	//TODO: cambiar por vector de booleanos de size adecuado e ir marcando
	std::unordered_set<int> unique;
	std::stringstream ss(line);
	std::string token;

	int maxValue = -1;

	while (std::getline(ss, token, ',')) {

		if (token.empty()) {

			SCBR_ERROR_LOG("Error: hay comas consecutivas o un valor vacío.");
			return false;
		}

		int32_t value = 0;
		auto begin = token.data();
		auto end = begin + token.size();
		auto result = std::from_chars(begin, end, value);

		// Verificar si toda la cadena fue convertida y no hubo errores
		if (result.ec != std::errc() || result.ptr != end) {

			SCBR_ERROR_LOG("Error: valor no numérico o inválido encontrado: " << token);
			return false;
		}

		if (value < 0) {
			SCBR_ERROR_LOG("Error: número negativo encontrado: " << value);
			return false;
		}

		if (!unique.insert(value).second) {
			SCBR_ERROR_LOG("Error: número repetido: " << value);
			return false;
		}

		reorderData.push_back((uint32_t)value);

		if (value > maxValue) {
			maxValue = value;
		}
	}

	int N = static_cast<int>(reorderData.size());
	if (N == 0) {

		SCBR_ERROR_LOG("Error: no hay números en la secuencia.");
		return false;
	}

	if (N != _nBitsKey) {
		SCBR_ERROR_LOG("Error : la secuencia de valores para reordenar no tiene el mismo size que nBitsKey");
		return false;
	}

	if (maxValue != N-1) {
		SCBR_ERROR_LOG("Error: no estan todos los numeros de la secuencia, valor maximo : " << maxValue);
		return false;
	}

	SCBR_DEBUG_LOG("Archivo valido. Contiene una secuencia de 0 a " << (N - 1));

	return true;
}

bool CaseBase::setupBfbs(
	std::string bfbsPath,
	std::string& bfbsFileVar,
	const reflection::Schema*& _schemaVar,
	const reflection::Object*& _rootTableVar
)
{
	SCBR_INFO_LOG("Leyendo archivo .bfbs : " + bfbsPath);


	bool result;

	result = flatbuffers::LoadFile(
		bfbsPath.c_str(), //path to the bfbs file
		true, //open in binary mode
		&bfbsFileVar //buffer que se rellena con la informacion
	);

	if (!result) {

		SCBR_ERROR_LOG("Error al abrir archivo .bfbs : " << bfbsPath);

		return false;
	}


	flatbuffers::Verifier verifier(
		reinterpret_cast<const uint8_t*>(bfbsFileVar.c_str()), bfbsFileVar.length());

	result = reflection::VerifySchemaBuffer(verifier);


	if (!result) {

		SCBR_ERROR_LOG("Error al verificar el schema ");
		return false;
	}

	SCBR_DEBUG_LOG("Archivo .bfbs : " + bfbsPath << " . Leido y verificado correctamente");

	_schemaVar = (reflection::GetSchema(bfbsFileVar.c_str()));

	_rootTableVar = _schemaVar->root_table();

	//_bfbsFile.clear();

	//_bfbsFile.~basic_string();

	return true;
}

bool CaseBase::parseCompressionLine(const std::string& line, CompressionValueInfo& outVar, std::string& errorMsg)
{

	std::istringstream iss(line);
	
	std::string type, name, colon, valueStr;

	if (!(iss >> type >> name >> colon >> valueStr)) {
		errorMsg = "Formato incompleto: '" + line + "'";
		return false;
	}

	// Validar separador
	if (colon != ":") {
		errorMsg = "Falta ':' o está mal posicionado: '" + line + "'";
		return false;
	}

	// Validar tipo y nombre
	if (type.empty() || name.empty()) {
		errorMsg = "Tipo o nombre vacío: '" + line + "'";
		return false;
	}

	// Validar número

	int32_t value = 0;
	const char* begin = valueStr.data();
	const char* end = begin + valueStr.size();
	auto result = std::from_chars(begin, end, value);

	if (result.ec == std::errc::invalid_argument) {
		errorMsg = "Valor no es un entero válido: '" + valueStr + "'";
		return false;
	}
	else if (result.ec == std::errc::result_out_of_range) {
		errorMsg = "Valor fuera del rango de int: '" + valueStr + "'";
		return false;
	}
	else if (result.ptr != end) {
		errorMsg = "Valor con caracteres extra: '" + valueStr + "'";
		return false;
	}

	
	if (value <= 0) {
		errorMsg = "Valor negativo o igual a 0 : '" + valueStr + "'";
		return false;
	}

	outVar = { type, name, (uint32_t)value };//convertimos a uint32_t


	return true;

}

bool CaseBase::parseNbitsLine(
	const std::string& line,
	const std::string& expectedName,
	uint32_t& outValue,
	std::string& errorMsg
)
{
	std::istringstream iss(line);

	std::string name, colon, valueStr;

	if (!(iss  >> name >> colon >> valueStr)) {
		errorMsg = "Formato incompleto: '" + line + "'";
		return false;
	}

	// Validar separador
	if (colon != ":") {
		errorMsg = "Falta ':' o está mal posicionado: '" + line + "'";
		return false;
	}

	// Valida nombre
	if (name != expectedName) {
		errorMsg = "Nombre invalido: '" + line + "'";
		return false;
	}

	// Validar número

	int32_t value = 0;
	const char* begin = valueStr.data();
	const char* end = begin + valueStr.size();
	auto result = std::from_chars(begin, end, value);

	if (result.ec == std::errc::invalid_argument) {
		errorMsg = "Valor no es un entero válido: '" + valueStr + "'";
		return false;
	}
	else if (result.ec == std::errc::result_out_of_range) {
		errorMsg = "Valor fuera del rango de int: '" + valueStr + "'";
		return false;
	}
	else if (result.ptr != end) {
		errorMsg = "Valor con caracteres extra: '" + valueStr + "'";
		return false;
	}

	if (value <= 0) {
		errorMsg = "Valor negativo o igual a 0 : '" + valueStr + "'";
		return false;
	}

	outValue =  (uint32_t)(value);//convertimos a uint32_t

	return true;
}

uint8_t* CaseBase::parseFlatbufferToByteBuffer(
	const void*  flatbufferPointer,size_t flatbufferSize,
	uint32_t byteBufferSize,
	const std::vector<CompressionValueInfo>& compressionInfo,
	const std::vector<uint32_t>* reorderInfoPointer,
	const reflection::Object* rootTable,
	const reflection::Schema* schema
) const
{

	const flatbuffers::Table& bufferRootTable = *flatbuffers::GetAnyRoot(
		reinterpret_cast<const uint8_t*> (flatbufferPointer));


	//verificar que el flatbuffer es valido
	bool verify = flatbuffers::Verify(*schema, *rootTable, (uint8_t*)flatbufferPointer, flatbufferSize);


	//IMPORTANTE: esta verificacion NO comprueba totalmente que el flatbuffer sea valido,
	//solo detecta incoherencias en los limites del buffer y en el alineamiento de tipos con las tablas
	//no sirve en todos los casos, pero en la mayoria si
	if (!verify) {

		SCBR_ERROR_LOG("Error al verificar el flatbuffer con su schema correspondiente, el tipo de flatbuffer no se corresponde con el esperado");

		return nullptr;
	}



	uint8_t* byteBuffer = (uint8_t*)malloc(byteBufferSize);

	//asegurar que el contenido del ultimo byte (el unico que puede no escribirse del todo) esta en 0s
	std::fill(byteBuffer + byteBufferSize - 1,byteBuffer + byteBufferSize, 0x00);

	int reorderIndex = 0;

	for (auto& e : compressionInfo) {

		const reflection::Field* fieldPtr = rootTable->fields()->LookupByKey(e.attributeName);

		const reflection::Field& field = *fieldPtr;


		if (e.typeName == "int") {

			int fieldValue = flatbuffers::GetFieldI<uint32_t>(bufferRootTable, field);

			for (int i = 0; i < e.nBits; i++) {

				int bitPosInBuffer = reorderInfoPointer == nullptr ? reorderIndex : (*reorderInfoPointer)[reorderIndex];

				writeInBuffer(
					fieldValue,
					e.nBits - i - 1,
					bitPosInBuffer,
					byteBuffer
				);

				reorderIndex++;
			}

		}
		else if (e.typeName == "bool") {

			bool fieldValue = flatbuffers::GetFieldI<bool>(bufferRootTable, field);

			int bitPosInBuffer = reorderInfoPointer == nullptr ? reorderIndex : (*reorderInfoPointer)[reorderIndex];


			//escribir en funcion de si el valor es true o false
			writeInBuffer(
				fieldValue,
				0, 
				bitPosInBuffer,
				byteBuffer
			);

			reorderIndex++;


		}
		//... resto de tipos

	}

	debugPrintBufferBits(byteBuffer, byteBufferSize);

	return byteBuffer;
}

flatbuffers::FlatBufferBuilder* CaseBase::parseByteBufferToFlatbuffer(
	const uint8_t* byteBufferPointer,
	uint32_t flatbufferSize,
	const std::vector<CompressionValueInfo>& compressionInfo,
	const std::vector<uint32_t>* reorderInfoPointer,
	const reflection::Object* rootTable
) const
{
	//deberiamos borrar esta memoria, 2 opciones
	//	-copiar el contenido del bufferPointer a otro buffer y devolver la copia y que el usuario se ocupe de la copia
	//	-dar un metodo al usuario para que borre el builder del ultimo caso(u otra politica), y que el usuario lo llame despues de serializar los datos

	flatbuffers::FlatBufferBuilder* builder = new flatbuffers::FlatBufferBuilder(flatbufferSize);


	flatbuffers::uoffset_t tableStart = builder->StartTable();


	int reorderIndex = 0;

	for (auto& e : compressionInfo) {

		const reflection::Field* field = rootTable->fields()->LookupByKey(e.attributeName);

		//importante inicializar a 0
		uint32_t value = 0;

		if (e.typeName == "int") {


			for (int i = 0; i < e.nBits; i++) {

				int bitPosInBuffer = reorderInfoPointer == nullptr ? reorderIndex : (*reorderInfoPointer)[reorderIndex];

				readFromBuffer(
					value,
					e.nBits - i - 1,
					bitPosInBuffer,
					byteBufferPointer
				);

				reorderIndex++;
			}

			// Insertar valores en la tabla
			if (field) {
				builder->AddElement<int32_t>(field->offset(), value, 0);
			}

		}
		else if (e.typeName == "bool") {

			int bitPosInBuffer = reorderInfoPointer == nullptr ? reorderIndex : (*reorderInfoPointer)[reorderIndex];

			readFromBuffer(
				value,
				0,
				bitPosInBuffer,
				byteBufferPointer
			);

			reorderIndex++;


			if (field) {
				builder->AddElement<bool>(field->offset(),(value == 0 ? false : true), 0);
			}
		}


	}


	// Terminar la tabla
	flatbuffers::Offset<flatbuffers::Table> rootOffset = builder->EndTable(tableStart);

	// Finalizar el buffer con el root correcto
	builder->Finish(rootOffset);

	return builder;
}


void CaseBase::insertCasesFromIteratorForward(
	uint8_t* keyByteBuffer,
	std::set<std::pair<uint32_t, uint8_t*>, std::greater<std::pair<uint32_t, uint8_t*>> >& mostSimilars,
	std::map<uint8_t*, uint8_t*, KeyComparer>::const_iterator& iterator,
	uint32_t maxCases
) const
{

	while (iterator != _map.end()) {

		//la key del elemento del map que vamos a comparar con la key original 
		uint8_t* itKey = (*iterator).first;

		bool inserted = tryInsertCase(itKey, keyByteBuffer, mostSimilars,maxCases);

		if (!inserted) {
			//si no hemos podido insertarlo, es porque no era mas similar que el menos similar en el set
			//si no es mas similar, cualquier valor que encontremos despues sera menos similar,
			//por lo tanto no tiene sentido seguir buscando
			break;
		}

		iterator++;
	}
}

void CaseBase::insertCasesFromIteratorBackward(
	uint8_t* keyByteBuffer,
	std::set<std::pair<uint32_t, uint8_t*>, std::greater<std::pair<uint32_t, uint8_t*>> >& mostSimilars,
	std::map<uint8_t*, uint8_t*, KeyComparer>::const_reverse_iterator& iterator,
	uint32_t maxCases
) const
{
	//la unica diferencia con la otra funcion es que aqui usamos _map.rend() en lugar de _map.end()
	while (iterator != _map.rend()) {

		//la key del elemento del map que vamos a comparar con la key original 
		uint8_t* itKey = (*iterator).first;

		bool inserted = tryInsertCase(itKey, keyByteBuffer, mostSimilars,maxCases);

		if (!inserted) {
			//si no hemos podido insertarlo, es porque no era mas similar que el menos similar en el set
			//si no es mas similar, cualquier valor que encontremos despues sera menos similar,
			//por lo tanto no tiene sentido seguir buscando
			break;
		}

		iterator++;
	}
}

bool CaseBase::tryInsertCase(
	uint8_t* newCaseKey,
	uint8_t* originalKeyBufferPointer,
	std::set<std::pair<uint32_t, uint8_t*>, std::greater<std::pair<uint32_t, uint8_t*>> >& mostSimilars,
	uint32_t maxCases
) const
{

	// calcular bits iguales
	uint32_t equalBits = countFirstEqualBits(
		newCaseKey,
		originalKeyBufferPointer,
		_nBytesKey
	);

	std::pair<uint32_t, uint8_t*> candidate{ equalBits, newCaseKey };

	//  si hay hueco, insertar directamente
	if (mostSimilars.size() < maxCases) {
		mostSimilars.insert(candidate);
		return true;
	}

	// obtener el peor (último)
	auto worstIt = std::prev(mostSimilars.end());

	// si no mejora, descartarlo
	if (equalBits <= worstIt->first) {
		return false;
	}

	// si es mejor que el peor, lo sustituimos 
	mostSimilars.erase(worstIt);
	mostSimilars.insert(candidate);

	return true;
}


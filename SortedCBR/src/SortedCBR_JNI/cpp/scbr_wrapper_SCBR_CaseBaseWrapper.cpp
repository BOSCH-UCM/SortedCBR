#include "scbr_wrapper_SCBR_CaseBaseWrapper.h"


#include <cstdint>
#include <string>


//include del API de la libreria (importante comunicarse a traves del API y no de CaseBase u otras clases)
#include "SortedCBR.h"


#pragma region Funciones auxiliares



static std::string JStringToStdString(JNIEnv* env, jstring jstr) {
	if (jstr == nullptr)
		return std::string();

	const char* chars = env->GetStringUTFChars(jstr, nullptr);
	std::string result(chars);
	env->ReleaseStringUTFChars(jstr, chars);
	return result;
}

//le pedimos a Java un puntero al array, nos puede devolver una copia o pinnear el array
static void* JByteArrayToVoidPtr(JNIEnv* env, jbyteArray array, jint size) {
	if (array == nullptr || size <= 0)
		return nullptr;

	return static_cast<void*>(env->GetByteArrayElements(array, nullptr));
}

//obligatorio llamar a release 
// si nos habia dado una copia, la libera y si habia pinneado el array original lo des-pinnea 
static void ReleaseJByteArray(JNIEnv* env, jbyteArray array, void* ptr) {
	if (array != nullptr && ptr != nullptr) {
		env->ReleaseByteArrayElements(
			array,
			static_cast<jbyte*>(ptr),
			JNI_ABORT   // no copiamos de vuelta a Java
		);
	}
}


#pragma endregion



extern "C" {

	JNIEXPORT jlong JNICALL 
		Java_scbr_wrapper_SCBR_1CaseBaseWrapper_nativeCreateCaseBase 
		(
			JNIEnv*,
			jclass
		)
	{
		void* caseBase = SCBR_CreateCaseBase();
		return reinterpret_cast<jlong>(caseBase);
	}

	JNIEXPORT jboolean JNICALL 
		Java_scbr_wrapper_SCBR_1CaseBaseWrapper_nativeInitializeCaseBase
		(
			JNIEnv* env,
			jclass,
			jlong caseBaseHandle,
			jint serializationFormat,
			jstring compressionConfigPath,
			jstring reorderConfigPath,
			jstring orderDataSchemaPath,
			jstring unorderDataSchemaPath
		)
	{
		void* caseBase = reinterpret_cast<void*>(caseBaseHandle);

		std::string compressionPath = JStringToStdString(env, compressionConfigPath);
		std::string reorderPath = JStringToStdString(env, reorderConfigPath);
		std::string orderSchema = JStringToStdString(env, orderDataSchemaPath);
		std::string unorderSchema = JStringToStdString(env, unorderDataSchemaPath);

		bool result = SCBR_InitialiceCaseBase(
			caseBase,
			static_cast<uint32_t>(serializationFormat),
			compressionPath.c_str(),
			reorderPath.c_str(),
			orderSchema.c_str(),
			unorderSchema.c_str()
		);

		return result ? JNI_TRUE : JNI_FALSE;
	}

	JNIEXPORT jboolean JNICALL 
		Java_scbr_wrapper_SCBR_1CaseBaseWrapper_nativeLoadCaseBaseFromFile
		(
			JNIEnv* env,
			jclass,
			jlong caseBaseHandle,
			jstring caseBasePath
		)
	{
		void* caseBase = reinterpret_cast<void*>(caseBaseHandle);
		std::string path = JStringToStdString(env, caseBasePath);

		bool result = SCBR_LoadCaseBaseFromFile(caseBase, path.c_str());
		return result ? JNI_TRUE : JNI_FALSE;
	}

	JNIEXPORT jboolean JNICALL 
		Java_scbr_wrapper_SCBR_1CaseBaseWrapper_nativeInsertCase
		(
			JNIEnv* env,
			jclass,
			jlong caseBaseHandle,
			jbyteArray keyArray,
			jint keySize,
			jbyteArray valueArray,
			jint valueSize
		)
	{
		void* caseBase = reinterpret_cast<void*>(caseBaseHandle);

		void* key = JByteArrayToVoidPtr(env, keyArray, keySize);
		void* value = JByteArrayToVoidPtr(env, valueArray, valueSize);

		bool result = SCBR_InsertCase(
			caseBase,
			key, static_cast<size_t>(keySize),
			value, static_cast<size_t>(valueSize)
		);

		ReleaseJByteArray(env, keyArray, key);
		ReleaseJByteArray(env, valueArray, value);

		return result ? JNI_TRUE : JNI_FALSE;
	}

	JNIEXPORT jboolean JNICALL 
		Java_scbr_wrapper_SCBR_1CaseBaseWrapper_nativeDeleteCase
		(
			JNIEnv* env,
			jclass,
			jlong caseBaseHandle,
			jbyteArray keyArray,
			jint keySize
		)
	{
		void* caseBase = reinterpret_cast<void*>(caseBaseHandle);
		void* key = JByteArrayToVoidPtr(env, keyArray, keySize);

		bool result = SCBR_DeleteCase(
			caseBase,
			key,
			static_cast<size_t>(keySize)
		);

		ReleaseJByteArray(env, keyArray, key);

		return result ? JNI_TRUE : JNI_FALSE;
	}

	JNIEXPORT jlong JNICALL 
		Java_scbr_wrapper_SCBR_1CaseBaseWrapper_nativeGetKNN
		(
			JNIEnv* env,
			jclass,
			jlong caseBaseHandle,
			jbyteArray keyArray,
			jint keySize,
			jint k,
			jboolean returnKeys
		)
	{
		void* caseBase = reinterpret_cast<void*>(caseBaseHandle);
		void* key = JByteArrayToVoidPtr(env, keyArray, keySize);

		void* knnResult = SCBR_GetKNN(
			caseBase,
			key,
			static_cast<size_t>(keySize),
			static_cast<uint32_t>(k),
			returnKeys == JNI_TRUE
		);

		ReleaseJByteArray(env, keyArray, key);

		return reinterpret_cast<jlong>(knnResult);
	}

	JNIEXPORT jboolean JNICALL 
		Java_scbr_wrapper_SCBR_1CaseBaseWrapper_nativeSaveCaseBaseToFile
		(
			JNIEnv* env,
			jclass,
			jlong caseBaseHandle,
			jstring caseBasePath
		)
	{
		void* caseBase = reinterpret_cast<void*>(caseBaseHandle);
		std::string path = JStringToStdString(env, caseBasePath);

		bool result = SCBR_SaveCaseBaseToFile(caseBase, path.c_str());
		return result ? JNI_TRUE : JNI_FALSE;
	}

	JNIEXPORT void JNICALL 
		Java_scbr_wrapper_SCBR_1CaseBaseWrapper_nativeDestroyCaseBase
		(
			JNIEnv*,
			jclass,
			jlong caseBaseHandle
		)
	{
		void* caseBase = reinterpret_cast<void*>(caseBaseHandle);
		SCBR_DestroyCaseBase(caseBase);
	}

	JNIEXPORT jint JNICALL 
		Java_scbr_wrapper_SCBR_1CaseBaseWrapper_nativeGetCaseBaseSize
		(
			JNIEnv*,
			jclass,
			jlong caseBaseHandle
		)
	{
		void* caseBase = reinterpret_cast<void*>(caseBaseHandle);
		return static_cast<jint>(SCBR_GetCaseBaseSize(caseBase));
	}

	JNIEXPORT jboolean JNICALL
		Java_scbr_wrapper_SCBR_1CaseBaseWrapper_nativeSetReorderConfigFromFile(
			JNIEnv* env, jclass, jlong caseBaseHandle, jstring newReorderConfigPath)
	{
		// Convertir jstring a const char*
		const char* pathCStr = env->GetStringUTFChars(newReorderConfigPath, nullptr);
		if (!pathCStr) return JNI_FALSE; // fallo al convertir

		// Llamada a la API de C++
		bool ret = SCBR_SetCaseBaseReorderConfigFromFile(
			reinterpret_cast<void*>(caseBaseHandle),
			pathCStr
		);

		// Liberar el jstring
		env->ReleaseStringUTFChars(newReorderConfigPath, pathCStr);

		return ret ? JNI_TRUE : JNI_FALSE;
	}

} // extern "C"

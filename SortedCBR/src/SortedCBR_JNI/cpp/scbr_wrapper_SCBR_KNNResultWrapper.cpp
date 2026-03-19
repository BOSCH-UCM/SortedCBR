#include "scbr_wrapper_SCBR_KNNResultWrapper.h"


//include del API de la libreria (importante comunicarse a traves del API y no de CaseBase u otras clases)
#include "SortedCBR.h" 

#include <cstdint>

JNIEXPORT jint JNICALL Java_scbr_wrapper_SCBR_1KNNResultWrapper_nativeGetSize
(JNIEnv*, jclass, jlong knnHandle)
{
    const void* knnResult = reinterpret_cast<const void*>(knnHandle);
    return static_cast<jint>(SCBR_KNNResult_GetSize(knnResult));
}

JNIEXPORT jobject JNICALL Java_scbr_wrapper_SCBR_1KNNResultWrapper_nativeGetKey
(JNIEnv* env, jclass, jlong knnHandle, jint index)
{
    const void* knnResult = reinterpret_cast<const void*>(knnHandle);
    const void* keyPtr = SCBR_KNNResult_GetKey(knnResult, static_cast<uint32_t>(index));
    if (!keyPtr) return nullptr;

    // si keyPtr != nullptr, la llamada a consultar su size siempre devolvera un valor correcto
    uint32_t keySize = SCBR_KNNResult_GetKeyBufferSize(knnResult,index);  
    return env->NewDirectByteBuffer(const_cast<void*>(keyPtr), keySize);
}

JNIEXPORT jobject JNICALL Java_scbr_wrapper_SCBR_1KNNResultWrapper_nativeGetValue
(JNIEnv* env, jclass, jlong knnHandle, jint index)
{
    const void* knnResult = reinterpret_cast<const void*>(knnHandle);
    const void* valuePtr = SCBR_KNNResult_GetValue(knnResult, static_cast<uint32_t>(index));
    if (!valuePtr) return nullptr;

    // si valuePtr != nullptr, la llamada a consultar su size siempre devolvera un valor correcto
    uint32_t valueSize = SCBR_KNNResult_GetValueBufferSize(knnResult,index); 

    //la memoria sigue siendo propiedad de C++, NO se copia
    return env->NewDirectByteBuffer(const_cast<void*>(valuePtr), valueSize);
}

JNIEXPORT jint JNICALL Java_scbr_wrapper_SCBR_1KNNResultWrapper_nativeGetEqualBits
(JNIEnv*, jclass, jlong knnHandle, jint index)
{
    const void* knnResult = reinterpret_cast<const void*>(knnHandle);
    return static_cast<jint>(SCBR_KNNResult_GetEqualBits(knnResult, static_cast<uint32_t>(index)));
}

JNIEXPORT void JNICALL Java_scbr_wrapper_SCBR_1KNNResultWrapper_nativeDestroy
(JNIEnv*, jclass, jlong knnHandle)
{
    void* knnResult = reinterpret_cast<void*>(knnHandle);
    SCBR_DestroyKNNResult(knnResult);
}

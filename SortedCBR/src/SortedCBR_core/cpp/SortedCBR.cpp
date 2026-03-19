#include "SortedCBR.h"

#include <iostream>

#include "flatbuffers/reflection.h"


#include "CaseBase.h"



#pragma region API principal

void* SCBR_CreateCaseBase()
{
    return new CaseBase();
}

bool SCBR_InitialiceCaseBase(
    void* caseBase,
    uint32_t serializationFormat,
    const char* compressionConfigPath,
    const char* reorderConfigPath,
    const char* orderDataSchemaPath,
    const char* unorderDataSchemaPath
)
{
    std::string compStr = compressionConfigPath ? compressionConfigPath : "";
    std::string reorderStr = reorderConfigPath ? reorderConfigPath : "";
    std::string orderStr = orderDataSchemaPath ? orderDataSchemaPath : "";
    std::string unorderStr = unorderDataSchemaPath ? unorderDataSchemaPath : "";

    return static_cast<CaseBase*>(caseBase)->init(
        serializationFormat,
        compStr,
        reorderStr,
        orderStr,
        unorderStr
    );
}


bool SCBR_LoadCaseBaseFromFile(
    void* caseBase,
    const char* caseBasePath
)
{
    std::string caseBaseStr = caseBasePath ? caseBasePath : "";

    return static_cast<CaseBase*>(caseBase)->loadFromFile(caseBaseStr);
}

bool SCBR_InsertCase(
    void* caseBase,
    const void* key, size_t keySize,
    const void* value, size_t valueSize
)
{
    return static_cast<CaseBase*>(caseBase)->insertCase(key,keySize,value,valueSize);
}

bool SCBR_DeleteCase(
    void* caseBase,
    const void* key, size_t keySize
)
{
    return  static_cast<CaseBase*>(caseBase)->deleteCase(key,keySize);
}

void* SCBR_GetKNN(
    const void* caseBase,
    const void* key, size_t keySize,
    uint32_t k,
    bool returnKeys
)
{
    return static_cast<const CaseBase*>(caseBase)->getKNN(key,keySize,k,returnKeys);
}

bool SCBR_SaveCaseBaseToFile(
    const void* caseBase,
    const char* caseBasePath
)
{
    std::string caseBaseStr = caseBasePath ? caseBasePath : "";

    return static_cast<const CaseBase*>(caseBase)->saveToFile(caseBaseStr);
}

void SCBR_DestroyCaseBase(void* caseBase)
{
    static_cast<CaseBase*>(caseBase)->release();
    
    delete static_cast<CaseBase*>(caseBase);
}



uint32_t SCBR_GetCaseBaseSize(
    const void* caseBase
)
{
    return static_cast<const CaseBase*>(caseBase)->getSize();
}

bool SCBR_SetCaseBaseReorderConfigFromFile(void* caseBase, const char* newReorderConfigPath)
{
    std::string newReorderConfigPathStr = newReorderConfigPath ? newReorderConfigPath : "";

    return static_cast<CaseBase*>(caseBase)->setReorderConfigFromFile(newReorderConfigPathStr);
}


#pragma region Metodos de KNN result


uint32_t SCBR_KNNResult_GetSize(const void* knnResult)
{
    return static_cast<const CaseBase::KNNResult*>(knnResult)->size;
}

const void* SCBR_KNNResult_GetKey(const void* knnResult, uint32_t index)
{
    const CaseBase::KNNResult* caseBaseKNNResult = static_cast<const CaseBase::KNNResult*>(knnResult);

    return (caseBaseKNNResult->keys.size() <= index) ? nullptr : caseBaseKNNResult->keys[index];
}

const void* SCBR_KNNResult_GetValue(const void* knnResult, uint32_t index)
{
    const CaseBase::KNNResult* caseBaseKNNResult = static_cast<const CaseBase::KNNResult*>(knnResult);

    return (caseBaseKNNResult->values.size() <= index) ? nullptr : caseBaseKNNResult->values[index];
}

uint32_t SCBR_KNNResult_GetEqualBits(const void* knnResult, uint32_t index)
{
    const CaseBase::KNNResult* caseBaseKNNResult = static_cast<const CaseBase::KNNResult*>(knnResult);

    return (caseBaseKNNResult->nEqualBits.size() <= index) ? -1 : caseBaseKNNResult->nEqualBits[index];//devolvemos -1 indicando que hay algun fallo
}

uint32_t SCBR_KNNResult_GetKeyBufferSize(const void* knnResult, uint32_t index)
{
    const CaseBase::KNNResult* caseBaseKnnResult = static_cast<const CaseBase::KNNResult*>(knnResult);

    uint32_t builderIndex = (caseBaseKnnResult->keys.size() > index) ? ((2 * index) + 1) : -1;//-1 porque no existe

    if (builderIndex == -1) {
        return -1;
    }

    flatbuffers::FlatBufferBuilder* flatbufferBuilder = static_cast<flatbuffers::FlatBufferBuilder*>(caseBaseKnnResult->builders[builderIndex]);

    return flatbufferBuilder->GetSize();
}

uint32_t SCBR_KNNResult_GetValueBufferSize(const void* knnResult, uint32_t index)
{
    const CaseBase::KNNResult* caseBaseKnnResult = static_cast<const CaseBase::KNNResult*>(knnResult); 

    uint32_t builderIndex = caseBaseKnnResult->keys.size() > 0 ? ((2 * index)) : index;

    if (builderIndex >= caseBaseKnnResult->builders.size()) 
    {
        return -1;
    }

    flatbuffers::FlatBufferBuilder* flatbufferBuilder = static_cast<flatbuffers::FlatBufferBuilder*>(caseBaseKnnResult->builders[builderIndex]); 

    return flatbufferBuilder->GetSize(); 
}

void SCBR_DestroyKNNResult(void* knnResult)
{
    CaseBase::KNNResult* result = static_cast<CaseBase::KNNResult*>(knnResult);

    for (auto& e : result->builders) {
        delete static_cast<flatbuffers::FlatBufferBuilder*>(e);
    }

    delete result;
}


#pragma endregion


#pragma endregion


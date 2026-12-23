#include "DLEmbedding.h"

#include <random>
#include <stdexcept>
#include <cstring>

DLEmbedding::DLEmbedding(size_t InVocabSize, size_t InEmbedDim, uint32_t InSeed)
    : VocabSize(InVocabSize), EmbedDim(InEmbedDim)
{
    if (InVocabSize == 0 || InEmbedDim == 0)
    {
        throw std::invalid_argument("InVocabSize 또는 InEmbedDim가 잘못됨.");
    }

    std::mt19937 Gen(InSeed);
    std::uniform_real_distribution<float> Dis(-0.1f, 0.1f);
   
    Weight = DLTensor(InVocabSize, InEmbedDim);
    for (auto& Value : Weight.GetData())
    {
        Value = Dis(Gen);
    }
}

void DLEmbedding::SetWeight(const DLTensor& InWeight)
{
    if (Weight.GetCols() != InWeight.GetCols()
        || Weight.GetRows() != InWeight.GetRows())
    {
        throw std::invalid_argument("InWeight가 Weight의 Shape가 다름.");
    }
    
    Weight = InWeight;
}

DLTensor DLEmbedding::Forward(const std::vector<int>& InTokenIds) const
{
    if (InTokenIds.empty())
    {
        throw std::invalid_argument("토큰이 비어 있음.");
    }

    DLTensor Output(InTokenIds.size(), EmbedDim);

    auto& OutputData = Output.GetData();
    const auto& WeightData = Weight.GetData();
   
    for (size_t i = 0; i < InTokenIds.size(); ++i)
    {
        const int TokenId = InTokenIds[i];
        if (TokenId < 0)
        {
            throw std::out_of_range("Token Id < 0");
        }

        const size_t TokenIndex = static_cast<size_t>(TokenId);
        if (VocabSize <= TokenIndex)
        {
            throw std::out_of_range("VocabSize <= TokenIndex");
        }

        std::memcpy(&OutputData[i * EmbedDim], &WeightData[TokenIndex * EmbedDim], EmbedDim * sizeof(float));
    }

    return Output;
}


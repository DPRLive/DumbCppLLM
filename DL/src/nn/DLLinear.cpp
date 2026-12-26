#include "DLLinear.h"

#include <cmath>
#include <random>
#include <stdexcept>

DLLinear::DLLinear(size_t InInputFeatures, size_t InOutputFeatures, uint32_t InSeed)
    : InFeatures(InInputFeatures), OutFeatures(InOutputFeatures)
{
    if (InInputFeatures == 0 || InOutputFeatures == 0)
    {
        throw std::invalid_argument("InInputFeatures 혹은 InOutputFeatures가 0임.");
    }

    // Xavier (Glorot) Uniform 초기화: limit = sqrt(6 / (InFeatures + OutFeatures))
    // - 임베딩(단순 Lookup)과 달리 선형층은 InFeatures개 항을 곱해 합산하므로,
    //   고정 범위([-0.1, 0.1])를 쓰면 차원이 작을 때 신호가 0으로 소실되고 클 때 NaN으로 폭발한다.
    // - 순전파(InFeatures)와 역전파(OutFeatures) 양쪽 모두에서 값의 폭(분산)을 일정하게 유지하기 위해
    //   목표 분산 Var(W) = 2 / (In + Out) 를 맞추며, Uniform(-a, a)의 분산 a^2 / 3 과 같아지도록 a = sqrt(6 / (In + Out)) 사용.
    // - 정수 나눗셈 시 0이 되는 버그를 막기 위해 반드시 float 나눗셈을 사용한다.
    const float Limit = std::sqrt(6.f / static_cast<float>(InFeatures + OutFeatures));
    std::mt19937 Gen(InSeed);
    std::uniform_real_distribution<float> Dis(-Limit, Limit);

    Weight = DLTensor(InFeatures, OutFeatures);
    for (auto& Value : Weight.GetData())
    {
        Value = Dis(Gen);
    }

    Bias = DLTensor(1, OutFeatures, 0.f);
}

void DLLinear::SetWeight(const DLTensor& InWeight)
{
    if (InWeight.GetRows() != InFeatures || InWeight.GetCols() != OutFeatures)
    {
        throw std::invalid_argument("InWeight의 행이 InFeatures 혹은 열이 OutFeatures와 맞지 않음.");
    }

    Weight = InWeight;
}

void DLLinear::SetBias(const DLTensor& InBias)
{
    if (InBias.GetRows() != 1 || InBias.GetCols() != OutFeatures)
    {
        throw std::invalid_argument("InBias의 행이 1이 아니거나 열이 OutFeatures와 맞지 않음.");
    }

    Bias = InBias;
}

DLTensor DLLinear::Forward(const DLTensor& InX) const
{
    if (InX.GetRows() == 0 || InX.GetCols() != InFeatures)
    {
        throw std::invalid_argument("InX의 행이 0이거나 열이 InFeatures와 맞지 않음.");
    }

    DLTensor Result = DLTensor::MatMul(InX, Weight);

    auto& ResultData = Result.GetData();
    const auto& BiasData = Bias.GetData();
    for (size_t i = 0; i < Result.GetRows(); ++i)
    {
        const size_t RowOffset = i * OutFeatures;
        for (size_t j = 0; j < OutFeatures; ++j)
        {
            ResultData[RowOffset + j] += BiasData[j];
        }
    }

    return Result;
}


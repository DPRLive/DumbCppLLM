#pragma once

#include <cstddef>
#include <cstdint>

#include "../tensor/DLTensor.h"

class DLLinear
{
public:
    // Shape (InInputFeatures, InOutputFeatures) 가중치(Weight)와
    // Shape (1, InOutputFeatures) 편향(Bias)을 생성한다.
    // - InInputFeatures == 0 || InOutputFeatures == 0 이면 std::invalid_argument 예외 발생
    // - Weight: InSeed로 고정된 std::mt19937 난수, Xavier Uniform [-limit, +limit] 초기화
    //           limit = sqrt(6.0f / (InFeatures + OutFeatures))
    // - Bias: 0.0f 초기화
    DLLinear(size_t InInputFeatures, size_t InOutputFeatures, uint32_t InSeed = 42);

    // --- 메타데이터 & 읽기 전용 파라미터 조회 ---
    size_t GetInFeatures() const { return InFeatures; }
    size_t GetOutFeatures() const { return OutFeatures; }
    const DLTensor& GetWeight() const { return Weight; }
    const DLTensor& GetBias() const { return Bias; }

    // --- 테스트/외부 로드용 파라미터 주입 ---
    // SetWeight: Shape가 (InFeatures, OutFeatures)와 다르면 std::invalid_argument 예외 발생
    void SetWeight(const DLTensor& InWeight);

    // SetBias: Shape가 (1, OutFeatures)와 다르면 std::invalid_argument 예외 발생
    void SetBias(const DLTensor& InBias);

    // --- 순전파: Y = X * W + b ---
    // 입력: Shape (SeqLen, InFeatures) DLTensor
    // 출력: Shape (SeqLen, OutFeatures) DLTensor
    // - InX.GetRows() == 0 또는 InX.GetCols() != InFeatures 이면 std::invalid_argument 예외 발생
    // - DLTensor::MatMul(InX, Weight) 후 Bias를 (1, OutFeatures) 브로드캐스팅으로 각 행에 덧셈
    DLTensor Forward(const DLTensor& InX) const;

private:
    size_t InFeatures = 0;
    size_t OutFeatures = 0;
    DLTensor Weight;
    DLTensor Bias;
};


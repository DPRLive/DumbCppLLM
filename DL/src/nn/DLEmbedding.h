#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "../tensor/DLTensor.h"

class DLEmbedding
{
public:
    // Shape (InVocabSize, InEmbedDim) 가중치 테이블을 생성하고,
    // InSeed로 고정된 std::mt19937 난수 [-0.1f, 0.1f]로 초기화한다.
    // InVocabSize == 0 || InEmbedDim == 0 이면 std::invalid_argument 예외 발생.
    DLEmbedding(size_t InVocabSize, size_t InEmbedDim, uint32_t InSeed = 42);

    // --- 메타데이터 & 읽기 전용 가중치 조회 ---
    size_t GetVocabSize() const { return VocabSize; }
    size_t GetEmbedDim() const { return EmbedDim; }
    const DLTensor& GetWeight() const { return Weight; }

    // --- 테스트/외부 로드용 가중치 주입 ---
    // Shape가 (VocabSize, EmbedDim)과 다르면 std::invalid_argument 예외 발생.
    void SetWeight(const DLTensor& InWeight);

    // --- 순전파 (Lookup Table 행 복사) ---
    // 입력: Token ID 배열 (길이 = SeqLen)
    // 출력: Shape (SeqLen, EmbedDim) DLTensor
    // - InTokenIds가 비어 있으면 std::invalid_argument 예외 발생
    // - TokenId < 0 또는 TokenId >= VocabSize 이면 std::out_of_range 예외 발생
    DLTensor Forward(const std::vector<int>& InTokenIds) const;

private:
    size_t VocabSize = 0;
    size_t EmbedDim = 0;
    DLTensor Weight;
};


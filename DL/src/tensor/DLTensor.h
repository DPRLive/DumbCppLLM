#pragma once

#include <cstddef>
#include <string>
#include <vector>

class DLTensor
{
public:
    DLTensor() = default;
    DLTensor(size_t InRows, size_t InCols, float InInitValue = 0.0f);
    DLTensor(size_t InRows, size_t InCols, const std::vector<float>& InData);

    // --- 메타데이터 & Raw 버퍼 조회 ---
    size_t GetRows() const { return Rows; }
    size_t GetCols() const { return Cols; }
    size_t GetSize() const { return Data.size(); }

    const std::vector<float>& GetData() const { return Data; }
    std::vector<float>& GetData() { return Data; }

    // --- 2D 인덱싱 (Row-Major: InRow * Cols + InCol) ---
    // InRow >= Rows || InCol >= Cols 이면 std::out_of_range 예외 발생
    float& At(size_t InRow, size_t InCol);
    float At(size_t InRow, size_t InCol) const;

    // --- 기본 텐서 연산 (원본을 수정하지 않고 새 DLTensor 반환) ---

    // 같은 Shape의 두 텐서를 원소별로 덧셈 (Shape 다르면 std::invalid_argument)
    DLTensor Add(const DLTensor& InOther) const;

    // 모든 원소에 스칼라(InScalar) 곱셈
    DLTensor MulScalar(float InScalar) const;

    // 전치: (Rows, Cols) -> (Cols, Rows), Out(Col, Row) = In(Row, Col)
    DLTensor Transpose() const;

    // 행렬 곱셈: (M, K) x (K, N) -> (M, N), 캐시 친화적 i-k-j 루프 순서
    // InA.Cols != InB.Rows 이면 std::invalid_argument
    static DLTensor MatMul(const DLTensor& InA, const DLTensor& InB);

    // (보너스 비교용) 교과서 방식 i-j-k 루프 순서 행렬 곱셈
    // InA.Cols != InB.Rows 이면 std::invalid_argument
    static DLTensor MatMulNaive(const DLTensor& InA, const DLTensor& InB);

    // 디버깅용 출력 도우미
    void Print(const std::string& InLabel = "") const;

private:
    size_t Rows = 0;
    size_t Cols = 0;
    std::vector<float> Data;
};


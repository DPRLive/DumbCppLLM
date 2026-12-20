#include "DLTensor.h"

#include <iomanip>
#include <iostream>
#include <stdexcept>

DLTensor::DLTensor(size_t InRows, size_t InCols, float InInitValue)
    : Rows(InRows), Cols(InCols), Data(InRows * InCols, InInitValue)
{
}

DLTensor::DLTensor(size_t InRows, size_t InCols, const std::vector<float>& InData)
{
    if (InRows * InCols != InData.size())
    {
        throw std::invalid_argument("행 / 열의 개수와 InData의 크기 불일치.");
    }

    Rows = InRows;
    Cols = InCols;
    Data = InData;
}

float& DLTensor::At(size_t InRow, size_t InCol)
{
    if (InRow >= Rows || InCol >= Cols)
    {
        throw std::out_of_range("InRow >= Rows 또는 InCol >= Cols");
    }
    
    return Data[InRow * Cols + InCol];
}

float DLTensor::At(size_t InRow, size_t InCol) const
{
    if (InRow >= Rows || InCol >= Cols)
    {
        throw std::out_of_range("InRow >= Rows 또는 InCol >= Cols");
    }

    return Data[InRow * Cols + InCol];
}

DLTensor DLTensor::Add(const DLTensor& InOther) const
{
    if (Rows != InOther.GetRows() || Cols != InOther.GetCols())
    {
        throw std::invalid_argument("행 또는 열이 서로 다릅니다.");
    }
    
    const std::vector<float>& OtherData = InOther.GetData();
    
    DLTensor NewTensor(*this);
    for (size_t i = 0; i < OtherData.size(); ++i)
    {
        NewTensor.Data[i] += OtherData[i];
    }

    return NewTensor;
}

DLTensor DLTensor::MulScalar(float InScalar) const
{
    DLTensor NewTensor(*this);
    for (size_t i = 0; i < Data.size(); ++i)
    {
        NewTensor.Data[i] *= InScalar;
    }

    return NewTensor;
}

DLTensor DLTensor::Transpose() const
{
    DLTensor NewTensor(Cols, Rows);

    for (size_t i = 0; i < Rows; ++i)
    {
        for (size_t j = 0; j < Cols; ++j)
        {
            // NewTensor.At(j, i) = At(i, j)
            NewTensor.Data[j * Rows + i] = Data[i * Cols + j];
        }
    }

    return NewTensor;
}

DLTensor DLTensor::MatMul(const DLTensor& InA, const DLTensor& InB)
{
    if (InA.GetCols() != InB.GetRows())
    {
        throw std::invalid_argument("A의 열과 B의 행이 서로 다릅니다.");
    }

    const size_t NewRows = InA.GetRows();
    const size_t NewCols = InB.GetCols();
    DLTensor NewTensor(NewRows, NewCols, 0.f);

    for (size_t i = 0; i < InA.GetRows(); ++i)
    {
        for (size_t k = 0; k < InA.GetCols(); ++k)
        {
            const float Aik = InA.Data[i * InA.GetCols() + k];

            for (size_t j = 0; j < InB.GetCols(); ++j)
            {
                // NewTensor.At(i, j) += Aik * InB.At(k, j);
                NewTensor.Data[i * NewCols + j] += Aik * InB.Data[k * InB.GetCols() + j];
            }
        }
    }

    return NewTensor;
}

DLTensor DLTensor::MatMulNaive(const DLTensor& InA, const DLTensor& InB)
{
    if (InA.GetCols() != InB.GetRows())
    {
        throw std::invalid_argument("A의 열과 B의 행이 서로 다릅니다.");
    }

    DLTensor NewTensor(InA.GetRows(), InB.GetCols(), 0.f);

    for (size_t i = 0; i < InA.GetRows(); ++i)
    {
        for (size_t j = 0; j < InB.GetCols(); ++j)
        {
            for (size_t k = 0; k < InA.GetCols(); ++k)
            {
                NewTensor.At(i, j) += InA.At(i, k) * InB.At(k, j);
            }
        }
    }

    return NewTensor;
}

void DLTensor::Print(const std::string& InLabel) const
{
    if (!InLabel.empty())
    {
        std::cout << InLabel << " ";
    }
    std::cout << "Shape(" << Rows << ", " << Cols << "):\n";

    for (size_t Row = 0; Row < Rows; ++Row)
    {
        std::cout << "  [";
        for (size_t Col = 0; Col < Cols; ++Col)
        {
            std::cout << std::setw(8) << std::fixed << std::setprecision(2) << At(Row, Col);
            if (Col + 1 < Cols)
            {
                std::cout << ", ";
            }
        }
        std::cout << " ]\n";
    }
}

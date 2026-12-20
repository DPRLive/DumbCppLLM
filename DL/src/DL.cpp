#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <Windows.h>
#endif

#include "tensor/DLTensor.h"
#include "tokenizer/DLSimpleTokenizer.h"

namespace
{
    int PassCount = 0;
    int FailCount = 0;

    void Check(const std::string& InTestName, bool bInCondition)
    {
        if (bInCondition)
        {
            ++PassCount;
            std::cout << "[PASS] " << InTestName << "\n";
        }
        else
        {
            ++FailCount;
            std::cout << "[FAIL] " << InTestName << "\n";
        }
    }

    template <typename TFunc>
    void RunSafely(const std::string& InSectionName, TFunc&& InFunc)
    {
        try
        {
            InFunc();
        }
        catch (const std::exception& Exception)
        {
            ++FailCount;
            std::cout << "[FAIL] " << InSectionName << " (미구현 또는 예외: " << Exception.what() << ")\n";
        }
    }

    bool AlmostEqual(float InA, float InB, float InEpsilon = 1e-4f)
    {
        return std::fabs(InA - InB) < InEpsilon;
    }

    bool TensorAlmostEqual(const DLTensor& InA, const DLTensor& InB, float InEpsilon = 1e-4f)
    {
        if (InA.GetRows() != InB.GetRows() || InA.GetCols() != InB.GetCols())
        {
            return false;
        }

        const std::vector<float>& DataA = InA.GetData();
        const std::vector<float>& DataB = InB.GetData();
        if (DataA.size() != DataB.size())
        {
            return false;
        }

        for (size_t i = 0; i < DataA.size(); ++i)
        {
            if (!AlmostEqual(DataA[i], DataB[i], InEpsilon))
            {
                return false;
            }
        }
        return true;
    }

    void PrintIds(const std::string& InLabel, const std::vector<int>& InIds)
    {
        std::cout << "  " << InLabel << " -> [";
        for (size_t Index = 0; Index < InIds.size(); ++Index)
        {
            std::cout << InIds[Index];
            if (Index + 1 < InIds.size())
            {
                std::cout << ", ";
            }
        }
        std::cout << "]\n";
    }

    void RunTokenizerTests()
    {
        std::cout << "=== [1-1] DLSimpleTokenizer 테스트 시작 ===\n\n";

        // ------------------------------------------------------------------
        // 1. 기본 왕복(Round-trip) & 중복 단어 ID 유지 테스트
        // ------------------------------------------------------------------
        std::cout << "[Test 1 & 2] 기본 왕복 + 중복 단어 ID 유지\n";
        {
            DLSimpleTokenizer Tokenizer;
            Tokenizer.BuildVocab("i like game and i like cpp");

            std::cout << "  VocabSize = " << Tokenizer.GetVocabSize() << " (기대값: 6)\n";
            Check("VocabSize는 <unk> 포함 6개", Tokenizer.GetVocabSize() == 6);

            const std::vector<int> Encoded = Tokenizer.Encode("i like cpp");
            PrintIds("Encode(\"i like cpp\")", Encoded);
            Check("Encode 결과 길이 == 3", Encoded.size() == 3);

            const std::string Decoded = Tokenizer.Decode(Encoded);
            std::cout << "  Decode -> \"" << Decoded << "\"\n";
            Check("Decode 왕복 일치 (끝 공백 없음)", Decoded == "i like cpp");

            const std::vector<int> DupIds = Tokenizer.Encode("i i like");
            PrintIds("Encode(\"i i like\")", DupIds);
            Check(
                "중복 단어 동일 ID 유지",
                DupIds.size() == 3 && DupIds[0] == DupIds[1] && DupIds[0] != DupIds[2]
            );
        }

        // ------------------------------------------------------------------
        // 3. OOV (<unk>) 처리 테스트
        // ------------------------------------------------------------------
        std::cout << "\n[Test 3] OOV (<unk>) 처리\n";
        {
            DLSimpleTokenizer Tokenizer;
            Tokenizer.BuildVocab("i like game and i like cpp");

            const std::vector<int> OovIds = Tokenizer.Encode("i like pizza");
            PrintIds("Encode(\"i like pizza\")", OovIds);
            Check("사전에 없는 단어 'pizza' -> ID 0(<unk>)", OovIds.size() == 3 && OovIds[2] == 0);

            const std::string Decoded = Tokenizer.Decode(OovIds);
            std::cout << "  Decode -> \"" << Decoded << "\"\n";
            Check("OOV Decode 결과 == \"i like <unk>\"", Decoded == "i like <unk>");
        }

        // ------------------------------------------------------------------
        // 4. 엣지 케이스 테스트
        // ------------------------------------------------------------------
        std::cout << "\n[Test 4] 엣지 케이스\n";
        {
            DLSimpleTokenizer Tokenizer;
            Tokenizer.BuildVocab("hello world");

            Check("빈 문자열 Encode -> 빈 벡터", Tokenizer.Encode("").empty());
            Check("공백만 있는 문자열 Encode -> 빈 벡터", Tokenizer.Encode("   \t\n  ").empty());
            Check("빈 벡터 Decode -> 빈 문자열", Tokenizer.Decode({}).empty());

            const std::string InvalidDecoded = Tokenizer.Decode({ 9999 });
            std::cout << "  Decode({9999}) -> \"" << InvalidDecoded << "\"\n";
            Check("없는 ID Decode -> \"<unk>\"", InvalidDecoded == "<unk>");
        }

        // ------------------------------------------------------------------
        // 5. 문장부호 한계 확인 & 한글 UTF-8 테스트
        // ------------------------------------------------------------------
        std::cout << "\n[Test 5] 문장부호 한계 & 한글 UTF-8 확인\n";
        {
            DLSimpleTokenizer Tokenizer;
            Tokenizer.BuildVocab("hello world");

            const std::vector<int> CleanIds = Tokenizer.Encode("hello world");
            const std::vector<int> PunctIds = Tokenizer.Encode("hello, world!");
            PrintIds("Encode(\"hello world\")", CleanIds);
            PrintIds("Encode(\"hello, world!\")", PunctIds);
            std::cout << "  Decode(\"hello, world!\") -> \"" << Tokenizer.Decode(PunctIds) << "\"\n";
            Check(
                "공백 기준 한계: 문장부호 붙으면 OOV(<unk>) 처리됨",
                PunctIds.size() == 2 && PunctIds[0] == 0 && PunctIds[1] == 0
            );

            DLSimpleTokenizer KoreanTokenizer;
            KoreanTokenizer.BuildVocab("안녕 나는 게임 개발자야");
            const std::vector<int> KorIds = KoreanTokenizer.Encode("안녕 나는 요리사야");
            const std::string KorDecoded = KoreanTokenizer.Decode(KorIds);
            PrintIds("Encode(\"안녕 나는 요리사야\")", KorIds);
            std::cout << "  Decode -> \"" << KorDecoded << "\"\n";
            Check("한글 왕복 + OOV 정상 동작", KorDecoded == "안녕 나는 <unk>");
        }

        // ------------------------------------------------------------------
        // BONUS: 샘플 텍스트 파일 읽기 테스트 (파일이 있을 때만 실행)
        // ------------------------------------------------------------------
        std::cout << "\n[Bonus] 샘플 파일 테스트\n";
        {
            const std::vector<std::string> CandidatePaths = {
                "../data/samples/sample.txt",
                "data/samples/sample.txt"
            };

            std::ifstream File;
            std::string FoundPath;
            for (const std::string& Path : CandidatePaths)
            {
                File.open(Path);
                if (File.is_open())
                {
                    FoundPath = Path;
                    break;
                }
            }

            if (File.is_open())
            {
                std::ostringstream Buffer;
                Buffer << File.rdbuf();
                const std::string Content = Buffer.str();

                DLSimpleTokenizer FileTokenizer;
                FileTokenizer.BuildVocab(Content);
                const std::vector<int> Ids = FileTokenizer.Encode(Content);
                std::cout << "  파일 로드 성공: " << FoundPath << "\n";
                std::cout << "  VocabSize = " << FileTokenizer.GetVocabSize()
                          << ", TokenCount = " << Ids.size() << "\n";
                Check("샘플 파일 Encode 성공", !Ids.empty());
            }
            else
            {
                std::cout << "  (스킵) data/samples/sample.txt 파일이 아직 없어서 건너뜀\n";
            }
        }
    }

    void RunTensorTests()
    {
        std::cout << "\n=== [1-2] DLTensor & MatMul 테스트 시작 ===\n\n";

        // ------------------------------------------------------------------
        // 1. 생성자 & 메타데이터 & 2D 인덱싱 (At) & 범위 방어 테스트
        // ------------------------------------------------------------------
        std::cout << "[Tensor Test 1] 생성자, 2D 인덱싱(Row-Major), 범위 방어\n";
        RunSafely("Tensor Test 1", []()
        {
            const DLTensor Zeros(2, 3);
            Check(
                "0 초기화 생성자 Shape(2, 3) & Size == 6",
                Zeros.GetRows() == 2 && Zeros.GetCols() == 3 && Zeros.GetSize() == 6 && AlmostEqual(Zeros.At(1, 2), 0.0f)
            );

            DLTensor Mat(2, 3, {
                1.0f, 2.0f, 3.0f,
                4.0f, 5.0f, 6.0f
            });
            Check(
                "Row-Major At() 읽기: (0,2)==3, (1,0)==4, (1,2)==6",
                AlmostEqual(Mat.At(0, 2), 3.0f) && AlmostEqual(Mat.At(1, 0), 4.0f) && AlmostEqual(Mat.At(1, 2), 6.0f)
            );

            Mat.At(1, 1) = 99.0f;
            Check("At(1, 1) 쓰기 반영 확인", AlmostEqual(Mat.At(1, 1), 99.0f));

            bool bThrewBadSize = false;
            try
            {
                DLTensor BadTensor(2, 3, { 1.0f, 2.0f, 3.0f });
            }
            catch (const std::invalid_argument&)
            {
                bThrewBadSize = true;
            }
            Check("초기 데이터 크기 불일치 시 invalid_argument 예외", bThrewBadSize);

            bool bThrewSilentColOverflow = false;
            try
            {
                (void)Mat.At(0, 3); // (0, 3)이 (1, 0)을 훔쳐 읽으면 안 됨!
            }
            catch (const std::out_of_range&)
            {
                bThrewSilentColOverflow = true;
            }
            Check("사일런트 버그 방어: At(0, 3) 시 out_of_range 예외", bThrewSilentColOverflow);

            bool bThrewRowOverflow = false;
            try
            {
                (void)Mat.At(2, 0);
            }
            catch (const std::out_of_range&)
            {
                bThrewRowOverflow = true;
            }
            Check("행 범위 초과: At(2, 0) 시 out_of_range 예외", bThrewRowOverflow);
        });

        // ------------------------------------------------------------------
        // 2. Add & MulScalar 테스트
        // ------------------------------------------------------------------
        std::cout << "\n[Tensor Test 2] Add & MulScalar\n";
        RunSafely("Tensor Test 2", []()
        {
            const DLTensor A(2, 3, {
                1.0f, 2.0f, 3.0f,
                4.0f, 5.0f, 6.0f
            });
            const DLTensor B(2, 3, {
                10.0f, 20.0f, 30.0f,
                40.0f, 50.0f, 60.0f
            });
            const DLTensor ExpectedSum(2, 3, {
                11.0f, 22.0f, 33.0f,
                44.0f, 55.0f, 66.0f
            });

            const DLTensor Sum = A.Add(B);
            Check("Add: 같은 Shape(2, 3) 원소별 덧셈 일치", TensorAlmostEqual(Sum, ExpectedSum));

            const DLTensor WrongShape(3, 2, 1.0f);
            bool bThrewAddMismatch = false;
            try
            {
                (void)A.Add(WrongShape);
            }
            catch (const std::invalid_argument&)
            {
                bThrewAddMismatch = true;
            }
            Check("Add: 다른 Shape 덧셈 시 invalid_argument 예외", bThrewAddMismatch);

            const DLTensor Scaled = A.MulScalar(2.5f);
            const DLTensor ExpectedScaled(2, 3, {
                2.5f, 5.0f, 7.5f,
                10.0f, 12.5f, 15.0f
            });
            Check(
                "MulScalar(2.5f) 결과 일치 & 원본 불변",
                TensorAlmostEqual(Scaled, ExpectedScaled) && AlmostEqual(A.At(0, 0), 1.0f)
            );
        });

        // ------------------------------------------------------------------
        // 3. Transpose 테스트
        // ------------------------------------------------------------------
        std::cout << "\n[Tensor Test 3] Transpose\n";
        RunSafely("Tensor Test 3", []()
        {
            const DLTensor A(2, 3, {
                1.0f, 2.0f, 3.0f,
                4.0f, 5.0f, 6.0f
            });
            const DLTensor ExpectedT(3, 2, {
                1.0f, 4.0f,
                2.0f, 5.0f,
                3.0f, 6.0f
            });

            const DLTensor AT = A.Transpose();
            Check("Transpose: (2, 3) -> (3, 2) 값 일치", TensorAlmostEqual(AT, ExpectedT));
            Check("이중 Transpose: (A^T)^T == A", TensorAlmostEqual(AT.Transpose(), A));
        });

        // ------------------------------------------------------------------
        // 4. MatMul 핵심 테스트 (손계산, 단위행렬, 예외, Q*K^T 맛보기)
        // ------------------------------------------------------------------
        std::cout << "\n[Tensor Test 4] MatMul 핵심 검증\n";
        RunSafely("Tensor Test 4", []()
        {
            const DLTensor A(2, 3, {
                1.0f, 2.0f, 3.0f,
                4.0f, 5.0f, 6.0f
            });
            const DLTensor B(3, 2, {
                7.0f,  8.0f,
                9.0f,  10.0f,
                11.0f, 12.0f
            });
            const DLTensor ExpectedC(2, 2, {
                58.0f,  64.0f,
                139.0f, 154.0f
            });

            const DLTensor FastC = DLTensor::MatMul(A, B);
            Check("MatMul(i-k-j): (2,3) x (3,2) == [58,64 / 139,154]", TensorAlmostEqual(FastC, ExpectedC));

            const DLTensor NaiveC = DLTensor::MatMulNaive(A, B);
            Check("MatMulNaive(i-j-k): 동일 결과 확인", TensorAlmostEqual(NaiveC, ExpectedC));

            const DLTensor Identity(3, 3, {
                1.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 1.0f
            });
            Check("단위 행렬 곱셈: A x I == A", TensorAlmostEqual(DLTensor::MatMul(A, Identity), A));

            bool bThrewMatMulMismatch = false;
            try
            {
                (void)DLTensor::MatMul(A, A); // (2, 3) x (2, 3) 불가!
            }
            catch (const std::invalid_argument&)
            {
                bThrewMatMulMismatch = true;
            }
            Check("MatMul 차원 불일치 시 invalid_argument 예외", bThrewMatMulMismatch);

            // 어텐션 Q * K^T 맛보기: ["나는", "사과를", "먹었다"]
            const DLTensor Q(3, 2, {
                0.1f, 0.2f,
                0.9f, 0.1f,
                0.8f, 0.9f
            });
            const DLTensor K = Q;
            const DLTensor Scores = DLTensor::MatMul(Q, K.Transpose());
            Check(
                "어텐션 맛보기 Q x K^T: Shape(3, 3) & '사과를'-'먹었다' 점수 0.81",
                Scores.GetRows() == 3 && Scores.GetCols() == 3 && AlmostEqual(Scores.At(1, 2), 0.81f)
            );
        });

        // ------------------------------------------------------------------
        // BONUS: i-j-k vs i-k-j 캐시 루프 순서 벤치마크
        // ------------------------------------------------------------------
        std::cout << "\n[Tensor Bonus] i-j-k vs i-k-j 속도 벤치마크\n";
        RunSafely("Tensor Bonus Benchmark", []()
        {
#ifdef _DEBUG
            constexpr size_t BenchSize = 256;
            std::cout << "  (Debug 빌드라 " << BenchSize << "x" << BenchSize
                      << "로 측정 — Release x64로 돌리면 512x512로 체감 폭증!)\n";
#else
            constexpr size_t BenchSize = 512;
            std::cout << "  (Release 빌드: " << BenchSize << "x" << BenchSize << " 측정)\n";
#endif
            DLTensor BigA(BenchSize, BenchSize);
            DLTensor BigB(BenchSize, BenchSize);
            for (size_t r = 0; r < BenchSize; ++r)
            {
                for (size_t c = 0; c < BenchSize; ++c)
                {
                    BigA.At(r, c) = static_cast<float>((r + c) % 7) * 0.1f;
                    BigB.At(r, c) = static_cast<float>((r * 3 + c) % 5) * 0.1f;
                }
            }

            const auto StartNaive = std::chrono::steady_clock::now();
            const DLTensor ResultNaive = DLTensor::MatMulNaive(BigA, BigB);
            const auto EndNaive = std::chrono::steady_clock::now();

            const auto StartFast = std::chrono::steady_clock::now();
            const DLTensor ResultFast = DLTensor::MatMul(BigA, BigB);
            const auto EndFast = std::chrono::steady_clock::now();

            const double NaiveMs = std::chrono::duration<double, std::milli>(EndNaive - StartNaive).count();
            const double FastMs = std::chrono::duration<double, std::milli>(EndFast - StartFast).count();

            std::cout << std::fixed << std::setprecision(2)
                      << "  MatMulNaive (i-j-k): " << NaiveMs << " ms\n"
                      << "  MatMul      (i-k-j): " << FastMs << " ms\n";
            if (FastMs > 0.0)
            {
                std::cout << "  속도 향상 배율: " << (NaiveMs / FastMs) << "x\n";
            }

            Check("벤치마크 결과 일치 (허용 오차 1e-3)", TensorAlmostEqual(ResultNaive, ResultFast, 1e-3f));
        });
    }
}

int main()
{
#ifdef _WIN32
    // Windows 콘솔에서 /utf-8 한글이 깨지지 않도록 UTF-8 코드페이지 설정
    SetConsoleOutputCP(CP_UTF8);
#endif

    RunTokenizerTests();
    RunTensorTests();

    std::cout << "\n=== 전체 결과: PASS " << PassCount << " / FAIL " << FailCount << " ===\n";
    return FailCount == 0 ? 0 : 1;
}

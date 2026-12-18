#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <Windows.h>
#endif

#include "tokenizer/DLSimpleTokenizer.h"

namespace
{
    int PassCount = 0;
    int FailCount = 0;

    void Check(const std::string& TestName, bool bCondition)
    {
        if (bCondition)
        {
            ++PassCount;
            std::cout << "[PASS] " << TestName << "\n";
        }
        else
        {
            ++FailCount;
            std::cout << "[FAIL] " << TestName << "\n";
        }
    }

    void PrintIds(const std::string& Label, const std::vector<int>& Ids)
    {
        std::cout << "  " << Label << " -> [";
        for (size_t Index = 0; Index < Ids.size(); ++Index)
        {
            std::cout << Ids[Index];
            if (Index + 1 < Ids.size())
            {
                std::cout << ", ";
            }
        }
        std::cout << "]\n";
    }
}

int main()
{
#ifdef _WIN32
    // Windows 콘솔에서 /utf-8 한글이 깨지지 않도록 UTF-8 코드페이지 설정
    SetConsoleOutputCP(CP_UTF8);
#endif

    std::cout << "=== DumbCppLLM : DLSimpleTokenizer 테스트 시작 ===\n\n";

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

    std::cout << "\n=== 결과: PASS " << PassCount << " / FAIL " << FailCount << " ===\n";
    return FailCount == 0 ? 0 : 1;
}

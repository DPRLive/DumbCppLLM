#pragma once

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

class DLSimpleTokenizer
{
public:
    DLSimpleTokenizer();

    // 텍스트를 공백 기준으로 쪼개서 사전에 없는 단어만 새 ID 부여
    void BuildVocab(const std::string& InText);

    // 문자열 -> 토큰 ID 배열
    std::vector<int> Encode(const std::string& InText) const;

    // 토큰 ID 배열 -> 문자열
    std::string Decode(const std::vector<int>& InIds) const;

    // 현재 사전에 등록된 총 토큰 수 반환
    int GetVocabSize() const;

private:
    std::unordered_map<std::string, int> WordToId;
    std::unordered_map<int, std::string> IdToWord;
    int NextId = 1;

    constexpr static int UNKNOWN_TOKEN_ID = 0;
    constexpr static std::string_view UNKNOWN_TOKEN_STR = "<unk>";
};

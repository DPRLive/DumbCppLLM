#include "DLSimpleTokenizer.h"

#include <sstream>

DLSimpleTokenizer::DLSimpleTokenizer()
{
    WordToId.emplace(std::string(UNKNOWN_TOKEN_STR), UNKNOWN_TOKEN_ID);
    IdToWord.emplace(UNKNOWN_TOKEN_ID, std::string(UNKNOWN_TOKEN_STR));
}

void DLSimpleTokenizer::BuildVocab(const std::string& InText)
{
    std::istringstream InputStream(InText);
    std::string Token = "";
    while (InputStream >> Token)
    {
        if (WordToId.contains(Token))
        {
            continue;
        }

        WordToId.emplace(Token, NextId);
        IdToWord.emplace(NextId, Token);
        ++NextId;
    }
}

std::vector<int> DLSimpleTokenizer::Encode(const std::string& InText) const
{
    std::vector<int> Result;

    std::istringstream InputStream(InText);
    std::string Token = "";
    while (InputStream >> Token)
    {
        const auto It = WordToId.find(Token);
        if (It != std::cend(WordToId))
        {
            Result.emplace_back(It->second);
        }
        else
        {
            Result.emplace_back(UNKNOWN_TOKEN_ID);
        }
    }

    return Result;
}

std::string DLSimpleTokenizer::Decode(const std::vector<int>& InIds) const
{
    std::string Result = "";

    for (size_t i = 0; i < InIds.size(); ++i)
    {
        // 처음만 빼고
        if (i > 0)
        {
            Result += ' ';
        }

        const auto FoundIt = IdToWord.find(InIds[i]);
        if (FoundIt != std::cend(IdToWord))
        {
            Result += FoundIt->second;
        }
        else
        {
            Result += UNKNOWN_TOKEN_STR;
        }

    }
    
    return Result;
}

int DLSimpleTokenizer::GetVocabSize() const
{
    return NextId;
}

#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

namespace edge_llm_rag
{
    // 存放原始特征数据结构体
    struct QueryFeatures
    {
        // 从用户问题中命中的关键词集合。
        std::vector<std::string> keywords;
        // 下列分数都由关键词规则计算，不是模型输出。
        float urgency_score;               
        float complexity_score;            
        float factual_score;               
        float creative_score;              
        int query_length;                
        bool contains_question_words;      
        bool contains_emergency_words;     
        bool contains_technical_words;   
    };
    // 存放分类结果的结构体
    struct QueryClassification
    {
        enum QueryType
        {
            FACTUAL_QUERY,   // 事实/车辆功能类：优先知识库直答。
            COMPLEX_QUERY,   // 复杂解释类：检索知识库后交给 LLM 生成。
            CREATIVE_QUERY,  // 创意/开放类：直接 LLM。
            EMERGENCY_QUERY, // 故障/危险类：优先知识库直答，追求可靠和快速。
            UNKNOWN_QUERY    // 未知类：默认走 RAG+LLM。
        };

        QueryType query_type;               // 查询类型
        float confidence;                   // 分类置信度
        std::string reasoning;              // 分类理由
        bool requires_immediate_response;   // 是否需要立即响应,
    };

    // 查询分类器类（功能函数类）
    class QueryClassifier
    {
    public:
        explicit QueryClassifier();

        // 抽取关键词并计算各类规则分数。
        QueryFeatures analyze_query_features(const std::string &query);

        // 分类主函数：根据分数阈值输出 QueryType。
        QueryClassification classify_query(const std::string &query);

        std::vector<std::string> extract_keywords(const std::string &query);
        std::string determine_domain(const std::string &query,
                                     const std::vector<std::string> &keywords);

    private:
        std::unordered_map<std::string, std::vector<std::string>> keyword_dict_;

        void initialize_keyword_dictionary();

        float calculate_urgency_score(const std::vector<std::string> &keywords);

        float calculate_complexity_score(const std::string &query,
                                         const std::vector<std::string> &keywords);

        float calculate_factual_score(const std::vector<std::string> &keywords);

        float calculate_creative_score(const std::vector<std::string> &keywords);

        bool detect_question_words(const std::string &query);

        bool detect_emergency_words(const std::string &query);

        bool detect_technical_words(const std::string &query);

    };

  
} // namespace edge_llm_rag

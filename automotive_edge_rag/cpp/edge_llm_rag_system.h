#pragma once

#include <Python.h>
#include <pybind11/embed.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <vector>
#include <memory>
#include <filesystem>

#include <unordered_map>
#include <atomic>
#include "query_classifier.h"
#include "ZmqServer.h"
#include "ZmqClient.h"

namespace fs = std::filesystem;

namespace py = pybind11;

namespace edge_llm_rag
{

    class EdgeLLMRAGSystem
    {
    public:
        explicit EdgeLLMRAGSystem();
        ~EdgeLLMRAGSystem();

        // 初始化查询分类器和缓存。构造函数负责加载 Python 检索模块，
        // initialize() 负责准备 C++ 侧运行状态。
        bool initialize();

        // 系统主入口：输入一句用户问题，输出当前路径的响应文本。
        // 注意：响应文本不一定都由 LLM 生成，知识库直答路径会直接返回检索片段。
        std::string process_query(const std::string &query,
                                  const std::string &user_id = "",
                                  const std::string &context = "");

        // 关键词规则分类，决定后续走知识库直答、LLM 直答还是 RAG+LLM。
        QueryClassification classify_query(const std::string &query);

        // 知识库直答：向量检索出相关车载手册片段，直接分段送给 TTS。
        std::string rag_only_response(const std::string &query, bool preload = false);

        // LLM 直答：不检索知识库，直接把问题发给 DeepSeek 服务。
        std::string llm_only_response(const std::string &query);

        // RAG+LLM：先检索知识片段，再通过 <rag> 标签交给 LLM 生成回答。
        std::string hybrid_response(const std::string &query);

        bool cleanup_cache();

    private:
        bool is_initialized_;

        // pybind11 嵌入 Python：C++ 主控逻辑复用 Python 里的 SentenceTransformer 检索能力。
        py::object searcher;
        py::scoped_interpreter guard{};

        // TTS 服务监听 7777，LLM 服务监听 8899。RAG 模块作为客户端主动请求它们。
        zmq_component::ZmqClient tts_client_{"tcp://localhost:7777"};
        zmq_component::ZmqClient llm_client_{"tcp://localhost:8899"};
        
        std::unique_ptr<QueryClassifier>
            query_classifier_;

        // 简单查询缓存：相同问题直接复用上次结果，减少重复检索/推理。
        std::unordered_map<std::string, std::string> query_cache_;

        bool add_to_cache(const std::string &query, const std::string &response);
        std::string get_from_cache(const std::string &query);
        bool is_cache_valid(const std::string &query);

        void rag_message_worker(const std::string &rag_text);
        bool preload_common_queries();
    };

} // namespace edge_llm_rag

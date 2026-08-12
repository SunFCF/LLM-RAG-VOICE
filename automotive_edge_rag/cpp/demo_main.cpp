#pragma once

#include <Python.h>
#include <csignal>

#include <pybind11/embed.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <iostream>
#include <string>
#include <vector>
#include <chrono>
#include <thread>
#include "edge_llm_rag_system.h"
#include "ZmqServer.h"
#include "ZmqClient.h"

using namespace edge_llm_rag;

// RAG 模块的入口服务。
// 默认构造的 ZmqServer 会使用封装里约定的服务地址，接收 ASR/语音模块转来的文本。
zmq_component::ZmqServer server;


void process_query(EdgeLLMRAGSystem &system, const std::string &query)
{
    std::cout << "\n 处理查询: " << query << std::endl;

    auto start_time = std::chrono::high_resolution_clock::now();

    // 这里进入整个 RAG 调度核心：
    // 1. 先做关键词规则分类；
    // 2. 再选择知识库直答、LLM 直答或 RAG+LLM 混合路径；
    // 3. 对需要播报的内容转发给 TTS。
    std::string response = system.process_query(query);

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    std::cout << "\n系统响应:" << std::endl;
    std::cout << response << std::endl;
    std::cout << "\n响应时间: " << duration.count() << "ms" << std::endl;
}

void exit_handler(int signal)
{
    {
        std::cout << "程序即将退出" << std::endl;
    }

    exit(signal);
}

void receive_asr_data_and_process(EdgeLLMRAGSystem &system)
{
    while (true)
    {
        std::string input_str;

        // 主循环阻塞等待 ASR 模块发送识别后的文本。
        // 收到文本后立刻回复 ACK，避免上游模块一直等待。
        input_str = server.receive();
        std::cout << "[voice -> RAG] received: " << input_str << std::endl;
        server.send("RAG success reply !!!");
        process_query(system, input_str);
    }
}

int main()
{
    signal(SIGINT, exit_handler);

    std::cout << "初始化车载边缘LLM+RAG系统..." << std::endl;
    // EdgeLLMRAGSystem 会在构造阶段初始化 Python 解释器，
    // 加载 vehicle_vector_search.py，并把本地向量库 searcher 常驻在内存里。
    EdgeLLMRAGSystem system;

    if (!system.initialize())
    {
        std::cerr << "系统初始化失败" << std::endl;
        return 1;
    }

    std::cout << "系统初始化成功" << std::endl;

    receive_asr_data_and_process(system);

    return 0;
}

// Copyright (c) 2024 by Rockchip Electronics Co., Ltd. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <string.h>
#include <unistd.h>
#include <string>
#include "rkllm.h"
#include <fstream>
#include <iostream>
#include <csignal>
#include <vector>
#include <set>
#include "ZmqServer.h"
#include "ZmqClient.h"
#include <cwchar>
#include <locale>
#include <clocale>
#include <cstdlib>
#include <codecvt>

using namespace std;
// RKLLM 推理句柄，全局保存后供回调、退出清理和主循环使用。
LLMHandle llmHandle = nullptr;

// LLM 服务监听 8899：接收来自 RAG 主控模块的用户问题或“问题 + <rag> + 检索上下文”。
zmq_component::ZmqServer server("tcp://*:8899");
// LLM 作为客户端连接 TTS 服务 7777：把流式生成的文本分段转发给 TTS 合成。
zmq_component::ZmqClient client("tcp://localhost:7777");

// RKLLM 回调是 token/片段级输出，这里用 buffer_ 暂存直到遇到标点再发送给 TTS。
std::wstring buffer_;
static const std::set<wchar_t> split_chars = {
    L'：',
    L'，',
    L'。',
    L'\n',
    L'；',
    L'！',
    L'？'};

bool is_valid_utf8_continuation(uint8_t c)
{
    // 判断某个字节是否是 UTF-8 后续字节；当前主流程未直接使用，保留给编码处理扩展。
    return (c & 0xC0) == 0x80;
}

std::wstring extract_after_think(const std::wstring &input)
{
    // TTS 不适合直接播放模型输出中的控制符、标点或格式符号，这里做一次轻量过滤。
    // 定义要过滤的字符（宽字符版本）
    const std::wstring punct = L" \t\n\r*#@$%^&，。：、；！？【】（）“”‘’";

    // 过滤处理
    std::wstring filtered;
    for (wchar_t c : input)
    {
        if (punct.find(c) == std::wstring::npos)
        {
            filtered += c;
        }
    }

    return filtered;
}

std::wstring utf8_to_wstring(const std::string &str)
{
    // RKLLM/TTS 通信使用 UTF-8 字符串，分句时需要转成宽字符逐字判断中文标点。
    std::wstring_convert<std::codecvt_utf8<wchar_t>> converter;
    return converter.from_bytes(str);
}

std::string wstring_to_utf8(const std::wstring &str)
{
    // 分段结束后再转回 UTF-8，保持 ZeroMQ 传输和 TTS 输入格式一致。
    std::wstring_convert<std::codecvt_utf8<wchar_t>> converter;
    return converter.to_bytes(str);
}
void exit_handler(int signal)
{
    // Ctrl+C 或异常退出时释放 RKLLM 资源，避免 NPU/内存句柄残留。
    if (llmHandle != nullptr)
    {
        {
            cout << "程序即将退出" << endl;
            LLMHandle _tmp = llmHandle;
            llmHandle = nullptr;
            rkllm_destroy(_tmp);
        }
    }
    exit(signal);
}

void send_response(const std::wstring &text)
{
    // 将当前分段文本发送给 TTS，TTS 回复后再继续；这是 LLM -> TTS 的请求响应链路。
    std::string response_str = wstring_to_utf8(extract_after_think(text));
    auto response = client.request(response_str);
    std::cout << "[tts -> llm] received : " << response << std::endl;
}

void callback(RKLLMResult *result, void *userdata, LLMCallState state)
{

    if (state == RKLLM_RUN_FINISH)
    {
        // 本轮生成结束：把 buffer_ 中尚未发送的尾段文本补发给 TTS，并附带 END 标记。
        // TTS 端用 END 判断这一轮语音合成/播放是否可以进入结束同步。
        if (!buffer_.empty())
        {
            std::string response_str = wstring_to_utf8(extract_after_think(buffer_)) + " END";
            auto response = client.request(response_str);
            std::cout << "[tts -> llm] received: " << response << std::endl;
            buffer_.clear();
        }
        else
        {
            auto response = client.request("END");
            std::cout << "[tts -> llm] received: " << response << std::endl;
        }

        printf("\n");
    }
    else if (state == RKLLM_RUN_ERROR)
    {
        printf("\\run error\n");
    }
    else if (state == RKLLM_RUN_NORMAL)
    {
        // RKLLM 正常流式输出，每次 result->text 可能只是几个 token。
        // 这里不等整段回答结束，而是按标点分段发送，降低 TTS 首段等待时间。
        /* ================================================================================================================
        若使用GET_LAST_HIDDEN_LAYER功能,callback接口会回传内存指针:last_hidden_layer,token数量:num_tokens与隐藏层大小:embd_size
        通过这三个参数可以取得last_hidden_layer中的数据
        注:需要在当前callback中获取,若未及时获取,下一次callback会将该指针释放
        ===============================================================================================================*/
        if (result->last_hidden_layer.embd_size != 0 && result->last_hidden_layer.num_tokens != 0)
        {
            int data_size = result->last_hidden_layer.embd_size * result->last_hidden_layer.num_tokens * sizeof(float);
            printf("\ndata_size:%d", data_size);
            std::ofstream outFile("last_hidden_layer.bin", std::ios::binary);
            if (outFile.is_open())
            {
                outFile.write(reinterpret_cast<const char *>(result->last_hidden_layer.hidden_states), data_size);
                outFile.close();
                std::cout << "Data saved to output.bin successfully!" << std::endl;
            }
            else
            {
                std::cerr << "Failed to open the file for writing!" << std::endl;
            }
        }

        printf("%s", result->text);

        // std::wstring wide_text = utf8_to_wstring(result->text);
        // buffer_ += wide_text;

        // if (split_chars.count(wide_text))
        // {
        //     std::cout << "split_chars"<< wstring_to_utf8(wide_text)<<std::endl;
        //     if (!buffer_.empty())
        //     {
        //         auto response = client.request(wstring_to_utf8(buffer_));
        //         std::cout << "Client received: " << response << std::endl;

        //         buffer_.clear();
        //     }
        // }
        std::wstring wide_text = utf8_to_wstring(result->text);

        for (wchar_t c : wide_text)
        {
            buffer_ += c;

            if (split_chars.count(c))
            {
                // 命中句末标点后立即发送给 TTS，实现“边生成边合成边播放”。
                if (!buffer_.empty())
                {
                    send_response(buffer_);
                    buffer_.clear();
                }
            }
        }
    }
}

void Init(const string &model_path)
{

    // RKLLM 推理参数配置：包括采样参数、上下文长度、特殊 token 处理和 CPU 绑定。
    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = model_path.c_str();

    param.top_k = 1;
    param.top_p = 0.95;
    param.temperature = 0.8;
    param.repeat_penalty = 1.1;
    param.frequency_penalty = 0.0;
    param.presence_penalty = 0.0;

    param.max_new_tokens = 100;
    param.max_context_len = 256;
    param.skip_special_token = true;
    param.extend_param.base_domain_id = 0;
    param.extend_param.embed_flash = 1;
    param.extend_param.enabled_cpus_num = 2;
    param.extend_param.enabled_cpus_mask = CPU0 | CPU2;

    int ret = rkllm_init(&llmHandle, &param, callback);
    if (ret == 0)
    {
        printf("rkllm init success\n");
    }
    else
    {
        printf("rkllm init failed\n");
        exit_handler(-1);
    }
}

std::string build_prompt_with_rag(const std::string &rag_context)
{
    // 当输入中携带 <rag> 上下文时，把检索到的车辆手册内容注入 system prompt。
    // 这就是项目里的 RAG+LLM：LLM 基于外部知识片段生成回答。
    const std::string PLACEHOLDER = "{rag_context}";
    std::string prompt =
        "你是一款智能座舱AI助手：\n"
        "1. 使用口语化表达\n"
        "# 知识检索规范\n"
        "回答必须基于：\n"
        "{rag_context}"; // 预留占位符

    size_t pos = prompt.find(PLACEHOLDER);
    if (pos != std::string::npos)
    {
        prompt.replace(pos, PLACEHOLDER.length(), rag_context);
    }
    return prompt;
}

std::pair<std::string, std::string> split_rag_tag(const std::string &llm_query)
{
    // RAG 主控模块把“用户问题”和“检索上下文”用 <rag> 拼在一起发给 LLM。
    // 没有 <rag> 时就是普通 LLM-only 问答。
    const std::string TAG = "<rag>";
    size_t tag_pos = llm_query.find(TAG);

    if (tag_pos == std::string::npos)
    {
        return {llm_query, ""};
    }

    return {
        llm_query.substr(0, tag_pos),
        llm_query.substr(tag_pos + TAG.length())};
}
void receive_asr_data_and_process()
{
    // LLM 服务主循环：接收请求、识别是否带 RAG 上下文、设置 prompt，然后调用 rkllm_run。
    RKLLMInferParam rkllm_infer_params;
    memset(&rkllm_infer_params, 0, sizeof(RKLLMInferParam));

    rkllm_infer_params.mode = RKLLM_INFER_GENERATE;

    rkllm_infer_params.keep_history = 0;

    RKLLMInput rkllm_input;

    while (true)
    {
        std::string input_str;

        rkllm_input.input_type = RKLLM_INPUT_PROMPT;
        // REQ/REP 模式下，每次 receive 后必须 send 一次确认，调用方才能继续下一次请求。
        input_str = server.receive();
        std::cout << "[voice -> llm] received: " << input_str << std::endl;
        server.send("llm sucess reply !!!");

        auto [user_query, rag_context] = split_rag_tag(input_str);
        rkllm_input.prompt_input = (char *)user_query.c_str();
        if (!rag_context.empty()){
            // 有检索上下文时，使用带知识约束的 system prompt。
            std::string system_prompt = build_prompt_with_rag(rag_context);

            rkllm_set_chat_template(llmHandle, system_prompt.c_str(), "<｜User｜>", "<｜Assistant｜><think>\n</think>");
        }else{
            // 无检索上下文时，走普通 LLM-only 推理。
            rkllm_set_chat_template(llmHandle, "", "<｜User｜>", "<｜Assistant｜><think>\n</think>");
        }
        

        // 若要使用普通推理功能,则配置rkllm_infer_mode为RKLLM_INFER_GENERATE或不配置参数
        rkllm_run(llmHandle, &rkllm_input, &rkllm_infer_params, NULL);
    }
}

int main(int argc, char **argv)
{
    setlocale(LC_ALL, "en_US.UTF-8");

    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0] << " model_path\n";
        return 1;
    }

    signal(SIGINT, exit_handler);
    printf("rkllm init start\n");

    Init(argv[1]);

    receive_asr_data_and_process();

    rkllm_destroy(llmHandle);

    return 0;
}

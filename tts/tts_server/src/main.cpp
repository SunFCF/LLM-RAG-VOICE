#include "TTSModel.h"
#include "MessageQueue.h"
#include "AudioPlayer.h"
#include "TextProcessor.h"
#include "Utils.h"
#include "ZmqServer.h"

#include <thread>
#include <iostream>
#include <atomic>
#include <memory>

// TTS 主服务监听 7777：接收 LLM/RAG 分段文本并返回确认。
zmq_component::ZmqServer server("tcp://*:7777");
// 状态服务监听 6677：用于和上游语音链路同步“上一轮播放是否结束”。
zmq_component::ZmqServer status_server("tcp://*:6677");
// 表示当前轮次是否处在首段(新一轮回答开始前，需要先接收 ASR 发来的阻塞请求)/结束同步阶段(END到达后会重新置true)
std::atomic<bool> first_msg(true);

void synthesis_worker(DoubleMessageQueue &queue, TTSModel &model) {
    // 文本合成线程：从 text_queue 取文本，调用 TTSModel 推理生成 PCM 音频，再放入 audio_queue。
    while (true) {
        std::string text = queue.pop_text();
        if (text.empty()) break;

        if (text.find("END") != std::string::npos) {
            // END 表示当前回答的最后一段文本。触发播放线程向Voice 模块发送播放完成信号
            first_msg = true;
            size_t end_pos = text.find("END");
            text = text.substr(0, end_pos);
        }

        int32_t audio_len = 0;
        if (!text.empty()) {
            std::cout << "[TTS infer] Inferring text: " << text << std::endl;
            int16_t* wavData = model.infer(text, audio_len);
            
            if (wavData && audio_len > 0) {
                // 将 TTS 库返回的音频复制到队列托管内存中，随后释放模型侧分配的数据。
                auto audio_data = std::make_unique<int16_t[]>(audio_len);// 智能指针，离开作用域时自动释放内存
                memcpy(audio_data.get(), wavData, audio_len * sizeof(int16_t));
                queue.push_audio(std::move(audio_data), audio_len, first_msg);
                model.free_data(wavData);   // 释放分配给模型侧的资源
            }
        } else {
            // 如果文本为空（内容被过滤），仍然需要推送一个空的音频消息，以保持播放状态的一致性。
            auto empty_audio = std::make_unique<int16_t[]>(0);
            queue.push_audio(std::move(empty_audio), 0, first_msg);
        }
    }
}

void playback_worker(DoubleMessageQueue &queue, AudioPlayer &player) {
    // 音频播放线程：从 audio_queue 取合成后的 PCM 数据并调用 ALSA 播放。
    // 它和 synthesis_worker 解耦，形成“文本队列 + 音频队列”的生产者-消费者模型。
    while (true) {
        auto msg = queue.pop_audio();
        if (msg.data == nullptr) break;
        
        player.play(msg.data.get(), msg.length * sizeof(int16_t), 1.0f);
        
        if (msg.is_last) {
            // 播放到当前轮次最后一段后，通知状态服务播放完成。
            status_server.send("[tts -> voice]play end success");
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model_path>" << std::endl;
        return 1;
    }

    try {
    
        TTSModel model(argv[1]);
        AudioPlayer player;
        DoubleMessageQueue queue;

        // 启动两个后台线程：一个负责文本转语音，一个负责音频播放。
        std::thread synthesis_thread(synthesis_worker, std::ref(queue), std::ref(model));
        std::thread playback_thread(playback_worker, std::ref(queue), std::ref(player));

        while (true) {
            if (first_msg) {
                // 新一轮语音响应开始前，先等待上游状态请求(ASR发送block)，保证播放状态被同步。
                std::string req = status_server.receive();
                std::cout << "[voice -> tts] received: " << req << std::endl;
            }
            first_msg = false;
            
            std::string text = server.receive();
            server.send("Echo: received");
            std::cout << "[llm -> tts] received: " << text << std::endl;

            if (!text.empty() && text.find("<think>") == std::string::npos) {
                // 过滤模型思考标记相关内容如果文本包含 <think>，当前代码会将整个片段丢弃，避免将 DeepSeek 的思考内容合成为语音
                queue.push_text(text);
            }
        }

        // 清理
        queue.stop();
        synthesis_thread.join();
        playback_thread.join();
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}

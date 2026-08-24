#include "MessageQueue.h"

void DoubleMessageQueue::push_text(const std::string &msg)
{
    // LLM/RAG 分段文本进入 text_queue，等待合成线程消费。
    {   // 使用 lock_guard 拿到的互斥锁，会在作用域结束时自动释放
        std::lock_guard<std::mutex> lock(text_mutex_);
        text_queue_.push(msg);
    }
    text_cond_.notify_one();
}

std::string DoubleMessageQueue::pop_text()
{
    // 合成线程阻塞等待文本；stop_ 被置位时返回空字符串，用于结束线程。
    // 使用 unique_lock 拿到的互斥锁，会在作用域结束时自动释放，并且休眠时会自动释放，唤醒后在获取
    std::unique_lock<std::mutex> lock(text_mutex_);
    text_cond_.wait(lock, [this]
                    { return !text_queue_.empty() || stop_; });

    if (stop_)
        return "";

    std::string msg = std::move(text_queue_.front());
    text_queue_.pop();
    return msg;
}

void DoubleMessageQueue::push_audio(std::unique_ptr<int16_t[]> data, size_t length, bool is_last)
{
    // TTS 合成出的 PCM 音频进入 audio_queue，等待播放线程消费。
    // is_last 用来告诉播放线程：播完这一段后可以回传“播放完成”状态。
    AudioMessage msg{std::move(data), length, is_last};
    {   
        std::lock_guard<std::mutex> lock(audio_mutex_);
        audio_queue_.push(std::move(msg));
    }
    // 唤醒等待的播放线程
    audio_cond_.notify_one();
}

AudioMessage DoubleMessageQueue::pop_audio()
{
    // 播放线程阻塞等待音频数据；收到 stop_ 时返回空消息用于退出。
    std::unique_lock<std::mutex> lock(audio_mutex_);
    audio_cond_.wait(lock, [this]
                     { return !audio_queue_.empty() || stop_; });

    if (stop_)
        return {nullptr, 0, true};

    AudioMessage msg = std::move(audio_queue_.front());
    audio_queue_.pop();
    return msg;
}

void DoubleMessageQueue::stop()
{
    // 统一停止两个队列，唤醒正在等待的合成线程和播放线程。
    {
        std::lock_guard<std::mutex> lock1(text_mutex_);
        std::lock_guard<std::mutex> lock2(audio_mutex_);
        stop_ = true;
    }
    text_cond_.notify_all();
    audio_cond_.notify_all();
}

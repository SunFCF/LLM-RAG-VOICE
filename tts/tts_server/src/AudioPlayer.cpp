#include "AudioPlayer.h"
#include <iostream>

AudioPlayer::AudioPlayer()
{
    // 创建播放器时初始化 ALSA PCM 设备。
    initialize();
}

AudioPlayer::~AudioPlayer()
{
    // 析构时关闭 ALSA 设备句柄。
    cleanup();
}

bool AudioPlayer::initialize()
{
    // 打开默认播放设备。当前项目使用 ALSA 直接播放 TTS 生成的 PCM 数据。
    if (initialized_)
        return true;
    // 打开默认播放设备（保存打开后的ALSA设备句柄 | 使用系统默认播放设备 | 打开播放流 | 使用阻塞模式）
    int err = snd_pcm_open(&pcm_handle_, "default", SND_PCM_STREAM_PLAYBACK, 0);
    if (err < 0)
    {
        std::cerr << "ALSA Error: Cannot open PCM device: " << snd_strerror(err) << std::endl;
        return false;
    }

    initialized_ = true;
    return true;
}
// 播放音频数据
void AudioPlayer::play(const int16_t *audioData, int audio_len, float speed)
{
    // 播放 16-bit 单声道 PCM 数据；speed 会影响实际设置的采样率。
    if (!initialized_ || !pcm_handle_)
        return;
    // 采样率会决定播放速度
    unsigned int sample_rate = static_cast<unsigned int>(16000 * speed);
    // 设置 ALSA 播放参数：S16_LE、交错访问、单声道、16kHz 基准采样率、允许重采样、延迟
    int err = snd_pcm_set_params(pcm_handle_,
                                 SND_PCM_FORMAT_S16_LE,
                                 SND_PCM_ACCESS_RW_INTERLEAVED,
                                 1,
                                 sample_rate,
                                 1,
                                 50000);
    if (err < 0)
    {
        std::cerr << "ALSA Error: Cannot set parameters: " << snd_strerror(err) << std::endl;
        return;
    }

    const snd_pcm_uframes_t frames = audio_len / 2; // 计算帧数
    const int max_retries = 3;
    int retry_count = 0;

    while (true)
    {
        // 写入 PCM 帧,执行播放
        err = snd_pcm_writei(pcm_handle_, audioData, frames);
        if (err == -EPIPE)
        {   // 播放欠载（声卡按照固定速度消费 PCM 数据），ALSA缓冲区数据被读完，合成线程没有写入足够数据、
            // 允许重试三次，让应用程序继续写入音频
            if (++retry_count >= max_retries)
                break;
            snd_pcm_prepare(pcm_handle_);
        }
        else if (err < 0)
        {
            break;
        }
        else
        {
            break;
        }
    }
    // 等待音频播放完成
    if (snd_pcm_state(pcm_handle_) == SND_PCM_STATE_RUNNING)
    {
        // drain 会等待缓冲区中的音频播放完成，确保本段语音完整输出。
        snd_pcm_drain(pcm_handle_);
    }
}

void AudioPlayer::cleanup()
{
    // 关闭 PCM 设备并重置状态。
    if (pcm_handle_)
    {
        snd_pcm_close(pcm_handle_);
        pcm_handle_ = nullptr;
    }
    initialized_ = false;
}

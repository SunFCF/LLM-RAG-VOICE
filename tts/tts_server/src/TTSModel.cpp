#include "TTSModel.h"
#include "SynthesizerTrn.h"
#include "utils.h"


TTSModel::TTSModel(const std::string &model_path)
{
    // 构造时直接加载 TTS 模型，后续每段文本只需要调用 infer。
    load_model(model_path);
}

TTSModel::~TTSModel()
{
    // 释放模型权重数据，和 ttsLoadModel 分配的资源成对管理。
    if (dataW_)
    {
        tts_free_data(reinterpret_cast<int16_t *>(dataW_));
    }
}

bool TTSModel::load_model(const std::string &model_path)
{
    // ttsLoadModel 需要可写的 char*，这里复制一份以适配底层 C/C++ 接口。
    std::vector<char> model_path_copy(model_path.begin(), model_path.end());
    model_path_copy.push_back('\0');

    modelSize_ = ttsLoadModel(model_path_copy.data(), &dataW_);
    if (modelSize_ <= 0 || !dataW_)
    {
        return false;
    }
    // SynthesizerTrn 封装真正的语音合成推理逻辑。
    synthesizer_ = std::make_unique<SynthesizerTrn>(dataW_, modelSize_);
    return true;
}

int16_t *TTSModel::infer(const std::string &text, int32_t &audio_len)
{
    // 输入一段文本，输出 16-bit PCM 音频指针和样本长度。
    // 调用方需要在复制音频数据后通过 free_data 释放返回指针。
    if (!synthesizer_)
        return nullptr;
    return synthesizer_->infer(text, 0, 1.0, audio_len);
}

void TTSModel::free_data(int16_t *data)
{
    // 释放 infer 返回的音频数据。
    tts_free_data(data);
}

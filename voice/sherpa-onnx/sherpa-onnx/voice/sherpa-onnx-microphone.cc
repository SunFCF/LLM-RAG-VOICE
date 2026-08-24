// sherpa-onnx/csrc/sherpa-onnx-microphone.cc
//
// Copyright (c)  2022-2023  Xiaomi Corporation

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <clocale>
#include <cwctype>

#include "ZmqClient.h"
#include "portaudio.h"  // NOLINT
#include "sherpa-onnx/csrc/display.h"
#include "sherpa-onnx/csrc/microphone.h"
#include "sherpa-onnx/csrc/online-recognizer.h"

// Ctrl+C 后由信号处理函数置为 true，通知音频回调和主循环结束。
bool stop = false;

// 送给 Sherpa-ONNX 的音频采样率。Zipformer 模型默认使用 16 kHz 音频。
float mic_sample_rate = 16000;

// TTS 播放期间暂停向 ASR 流写入麦克风数据，避免系统把扬声器播放的回答
// 再次识别成新的用户问题，形成回声触发。
bool wait = false;

// PortAudio 音频采集回调。
// 声卡每准备好一批麦克风采样就会调用该函数，因此这里只负责快速地把
// float32 PCM 数据写入 OnlineStream，实际解码工作留给下面的主循环完成。
static int32_t RecordCallback(const void *input_buffer,
                              void * /*output_buffer*/,
                              unsigned long frames_per_buffer,  // NOLINT
                              const PaStreamCallbackTimeInfo * /*time_info*/,
                              PaStreamCallbackFlags /*status_flags*/,
                              void *user_data) {
  // TTS 播放阶段不接收麦克风数据，实现最简单的“半双工”交互控制。
  if (!wait) {
    // Pa_OpenStream() 最后一个参数（s.get()）传入了 OnlineStream 指针，这里将其取回。
    auto stream = reinterpret_cast<sherpa_onnx::OnlineStream *>(user_data);

    // 把本批 PCM 采样送入 Sherpa-ONNX 的流式特征提取和识别缓存。
    stream->AcceptWaveform(mic_sample_rate,
                           reinterpret_cast<const float *>(input_buffer),
                           frames_per_buffer);
  }

  // paContinue 表示继续采集；收到 Ctrl+C 后返回 paComplete 结束音频流。
  return stop ? paComplete : paContinue;
}

// SIGINT（Ctrl+C）处理函数。这里只设置退出标志，资源清理由主流程完成。
static void Handler(int32_t /*sig*/) {
  stop = true;
  fprintf(stderr, "\nCaught Ctrl + C. Exiting...\n");
}

// 将识别结果中的大写字符转换为小写，主要用于统一终端展示格式。
// 中文字符没有大小写，转换过程中会保持不变。
static std::string tolowerUnicode(const std::string &input_str) {
  // Use system locale
  std::setlocale(LC_ALL, "");

  // From char string to wchar string
  std::wstring input_wstr(input_str.size() + 1, '\0');
  std::mbstowcs(&input_wstr[0], input_str.c_str(), input_str.size());
  std::wstring lowercase_wstr;

  for (wchar_t wc : input_wstr) {
    if (std::iswupper(wc)) {
      lowercase_wstr += std::towlower(wc);
    } else {
      lowercase_wstr += wc;
    }
  }

  // Back to char string
  std::string lowercase_str(input_str.size() + 1, '\0');
  std::wcstombs(&lowercase_str[0], lowercase_wstr.c_str(),
                lowercase_wstr.size());

  return lowercase_str;
}

int32_t main(int32_t argc, char *argv[]) {
  // 注册退出信号，保证用户按 Ctrl+C 后能够跳出识别循环并关闭音频流。
  signal(SIGINT, Handler);

  // 默认客户端向 RAG 主控服务发送最终 ASR 文本，默认地址由 ZmqClient
  // 的构造函数配置（当前通信组件默认为 tcp://localhost:6666）。
  zmq_component::ZmqClient client;

  // TTS 状态客户端：发送 "block" 后等待播放完成响应。在等待期间 wait
  // 为 true，麦克风回调不会继续把声音送入识别器。
  zmq_component::ZmqClient block_client("tcp://localhost:6677");
  
  //指定参数
  const char *kUsageMessage = R"usage(
This program uses streaming models with microphone for speech recognition.
Usage:

  ./bin/sherpa-onnx-microphone \
    --tokens=/path/to/tokens.txt \
    --encoder=/path/to/encoder.onnx \
    --decoder=/path/to/decoder.onnx \
    --joiner=/path/to/joiner.onnx \
    --provider=cpu \
    --num-threads=1 \
    --decoding-method=greedy_search

Please refer to
https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html
for a list of pre-trained models to download.
)usage";

  // Sherpa-ONNX 的命令行配置系统。启动参数会指定 tokens、Zipformer 的
  // encoder/decoder/joiner ONNX 文件、推理线程数及解码方式等。
  sherpa_onnx::ParseOptions po(kUsageMessage);
  sherpa_onnx::OnlineRecognizerConfig config;

  // 将 OnlineRecognizerConfig 的参数注册到解析器后读取命令行。
  config.Register(&po);
  po.Read(argc, argv);
  if (po.NumArgs() != 0) {
    po.PrintUsage();
    exit(EXIT_FAILURE);
  }

  fprintf(stderr, "%s\n", config.ToString().c_str());

  // 校验模型路径、解码参数等配置，避免带着无效配置创建识别器。
  if (!config.Validate()) {
    fprintf(stderr, "Errors in config!\n");
    return -1;
  }

  // OnlineRecognizer 是 Sherpa-ONNX 的流式识别器；OnlineStream 保存
  // 当前一轮语音的音频、特征、解码状态及增量识别结果（一条语音流）。
  sherpa_onnx::OnlineRecognizer recognizer(config);
  auto s = recognizer.CreateStream();   // 创建一条 OnlineStream 语音流

  // 构造该对象会初始化 PortAudio；对象析构时会自动终止 PortAudio。
  sherpa_onnx::Microphone mic;

  // 枚举 PortAudio 能看到的录音/播放设备，便于部署时确认设备编号。
  PaDeviceIndex num_devices = Pa_GetDeviceCount();
  fprintf(stderr, "Num devices: %d\n", num_devices);

  // 默认使用系统的默认录音设备。
  int32_t device_index = Pa_GetDefaultInputDevice();

  if (device_index == paNoDevice) {
    fprintf(stderr, "No default input device found\n");
    fprintf(stderr, "If you are using Linux, please switch to \n");
    fprintf(stderr, " ./bin/sherpa-onnx-alsa \n");
    exit(EXIT_FAILURE);
  }

  // 如设置 SHERPA_ONNX_MIC_DEVICE，可覆盖默认设备并指定 PortAudio
  // 设备编号，例如在板卡同时连接多个 USB/板载声卡时进行选择。
  const char *pDeviceIndex = std::getenv("SHERPA_ONNX_MIC_DEVICE");
  if (pDeviceIndex) {
    fprintf(stderr, "Use specified device: %s\n", pDeviceIndex);
    device_index = atoi(pDeviceIndex);
  }

  // 打印全部设备，星号标记本次实际选中的设备。
  for (int32_t i = 0; i != num_devices; ++i) {
    const PaDeviceInfo *info = Pa_GetDeviceInfo(i);
    fprintf(stderr, " %s %d %s\n", (i == device_index) ? "*" : " ", i,
            info->name);
  }

  PaStreamParameters param;
  param.device = device_index;

  fprintf(stderr, "Use device: %d\n", param.device);

  const PaDeviceInfo *info = Pa_GetDeviceInfo(param.device);
  fprintf(stderr, "  Name: %s\n", info->name);
  fprintf(stderr, "  Max input channels: %d\n", info->maxInputChannels);

  // ASR 输入格式：单声道、32 位浮点 PCM。PortAudio 负责从底层声卡格式
  // 转换或按该格式向回调提供 input_buffer。
  param.channelCount = 1;
  param.sampleFormat = paFloat32;

  // 采用设备建议的低输入延迟；不传递 ALSA 等后端的专用配置结构。
  param.suggestedLatency = info->defaultLowInputLatency;
  param.hostApiSpecificStreamInfo = nullptr;

  // 可通过环境变量修改送入识别器时声明的采样率。
  // 注意：下面 Pa_OpenStream() 当前仍固定以 16000 Hz 打开设备；若要真正
  // 使用其他采样率，需要同步修改 sample_rate，避免采样率解释不一致。
  const char *pSampleRateStr = std::getenv("SHERPA_ONNX_MIC_SAMPLE_RATE");
  if (pSampleRateStr) {
    fprintf(stderr, "Use sample rate %f for mic\n", mic_sample_rate);
    mic_sample_rate = atof(pSampleRateStr);
  }
  float sample_rate = 16000;

  // 创建仅输入的 PortAudio 流：
  //   &param       表示启用麦克风输入；
  //   nullptr      表示不使用 PortAudio 输出；
  //   0            让 PortAudio 自动选择每次回调的帧数；
  //   RecordCallback 负责接收音频；
  //   s.get()      作为 user_data 传给回调，用于写入 ASR 流。
  PaStream *stream;
  PaError err =
      Pa_OpenStream(&stream, &param, nullptr, /* &outputParameters, */
                    sample_rate,
                    0,          // frames per buffer
                    paClipOff,  // we won't output out of range samples
                                // so don't bother clipping them
                    RecordCallback, s.get());
  if (err != paNoError) {
    fprintf(stderr, "portaudio error: %s\n", Pa_GetErrorText(err));
    exit(EXIT_FAILURE);
  }

  // 启动音频流后，PortAudio 会在自己的回调线程中持续调用 RecordCallback。
  err = Pa_StartStream(stream);
  fprintf(stderr, "Started 111111111\n");

  if (err != paNoError) {
    fprintf(stderr, "portaudio error: %s\n", Pa_GetErrorText(err));
    exit(EXIT_FAILURE);
  }

  std::string last_text;
  int32_t segment_index = 0;
  sherpa_onnx::Display display(30);

  // ASR 主循环：消费回调写入的音频、更新增量结果，并在端点处发送整句文本。
  while (!stop) {
    // 当 OnlineStream 中积累了足够特征帧时持续解码，直到暂时没有可处理数据。
    while (recognizer.IsReady(s.get())) {
      recognizer.DecodeStream(s.get());
    }

    // text 是当前语音段的增量识别结果；endpoint 表示识别器判断一句话结束。
    auto text = recognizer.GetResult(s.get()).text;
    bool is_endpoint = recognizer.IsEndpoint(s.get());

    // Paraformer 的右侧上下文较大，端点出现时补 1 秒静音，让模型有机会
    // 解码音频末尾字符。当前 Zipformer 模型不会进入该分支。
    if (is_endpoint && !config.model_config.paraformer.encoder.empty()) {
      // For streaming paraformer models, since it has a large right chunk size
      // we need to pad it on endpointing so that the last character
      // can be recognized
      std::vector<float> tail_paddings(static_cast<int>(1.0 * mic_sample_rate));
      s->AcceptWaveform(mic_sample_rate, tail_paddings.data(),
                        tail_paddings.size());
      while (recognizer.IsReady(s.get())) {
        recognizer.DecodeStream(s.get());
      }
      text = recognizer.GetResult(s.get()).text;
    }

    // 识别文本发生变化时刷新终端，便于观察流式识别的中间结果。
    if (!text.empty() && last_text != text) {
      last_text = text;

      display.Print(segment_index, tolowerUnicode(text));
      fflush(stderr);
    }

    // endpoint 将连续音频划分成一次完整用户请求。
    if (is_endpoint) {
      if (!text.empty()) {
        // 1. 将最终识别文本发送给 RAG 主控模块。
        // request() 使用 ZeroMQ REQ/REP：发送后等待服务端确认响应。
        auto response = client.request(text);
        std::cout << "[llm -> voice] received: " << response << std::endl;

        // 2. 暂停向 ASR 输入音频，并等待 TTS 完成整段回答播放。
        // 这样下一轮识别不会收录当前扬声器输出。
        wait = true;
        auto block_response = block_client.request("block");
        std::cout << "[tts -> voice] received: " << block_response << std::endl;
        wait = false;

        ++segment_index;
      }

      // 清空本轮音频和解码状态，复用同一个 OnlineStream 开始下一轮对话。
      recognizer.Reset(s.get());
    }

    // 降低没有待解码数据时的 CPU 空转占用；不影响 PortAudio 回调采集。
    Pa_Sleep(20);  // sleep for 20ms
  }

  // 主循环退出后关闭 PortAudio 流。随后 Microphone 析构并终止 PortAudio。
  err = Pa_CloseStream(stream);
  if (err != paNoError) {
    fprintf(stderr, "portaudio error: %s\n", Pa_GetErrorText(err));
    exit(EXIT_FAILURE);
  }

  return 0;
}

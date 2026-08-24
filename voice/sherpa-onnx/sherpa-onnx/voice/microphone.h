// sherpa-onnx/csrc/microphone.h
//
// Copyright (c)  2022-2023  Xiaomi Corporation

#ifndef SHERPA_ONNX_CSRC_MICROPHONE_H_
#define SHERPA_ONNX_CSRC_MICROPHONE_H_

namespace sherpa_onnx {

// PortAudio 生命周期的 RAII 封装。
//
// 创建对象时初始化 PortAudio，离开作用域时自动释放。这样主程序只需
// 保证 Microphone 对象在音频流使用期间一直存活，不必手动配对调用
// Pa_Initialize() 和 Pa_Terminate()。
class Microphone {
 public:
  // 初始化 PortAudio。Linux/RK3576 环境中，PortAudio 通常继续通过
  // ALSA host API 访问实际的麦克风设备。
  Microphone();

  // 终止 PortAudio，释放其持有的音频系统资源。
  ~Microphone();
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_MICROPHONE_H_

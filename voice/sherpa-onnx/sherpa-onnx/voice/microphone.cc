// sherpa-onnx/csrc/microphone.cc
//
// Copyright (c)  2022-2023  Xiaomi Corporation

#include "sherpa-onnx/csrc/microphone.h"

#include <stdio.h>
#include <stdlib.h>

#include "portaudio.h"  // NOLINT

namespace sherpa_onnx {

Microphone::Microphone() {
  // PortAudio 的所有设备枚举、音频流创建操作都必须在初始化成功后进行。
  // PortAudio 是本文件直接调用的接口；在 Linux 上，它通常以 ALSA
  // 作为底层 host API，最终访问内核声卡驱动。
  PaError err = Pa_Initialize();
  if (err != paNoError) {
    // 初始化失败后无法继续采集音频，输出 PortAudio 提供的错误信息并退出。
    fprintf(stderr, "portaudio error: %s\n", Pa_GetErrorText(err));
    exit(-1);
  }
}

Microphone::~Microphone() {
  // 与 Pa_Initialize() 配对，释放 PortAudio 的全局资源。
  // 主程序中的 Microphone 对象析构前，应先关闭已经打开的 PaStream。
  PaError err = Pa_Terminate();
  if (err != paNoError) {
    fprintf(stderr, "portaudio error: %s\n", Pa_GetErrorText(err));
    exit(-1);
  }
}

}  // namespace sherpa_onnx

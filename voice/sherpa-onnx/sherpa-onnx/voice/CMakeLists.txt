# 将 sherpa-onnx 项目根目录加入头文件搜索路径，供下面的源码引用
# sherpa-onnx/csrc 下的识别器、显示及麦克风封装头文件。
include_directories(${PROJECT_SOURCE_DIR} 


)


# 生成项目实际启动的麦克风流式识别程序：
#   sherpa-onnx-microphone.cc 负责 ASR 主流程和 ZeroMQ 通信；
#   microphone.cc 负责初始化和释放 PortAudio。
 add_executable(sherpa-onnx-microphone-test1
    sherpa-onnx-microphone.cc
    microphone.cc
  )


# 主要依赖说明：
#   portaudio_static：跨平台麦克风采集接口，Linux 上通常使用 ALSA 后端；
#   sherpa-onnx-core：加载并运行 Zipformer 等 ONNX 语音识别模型；
#   zmq / libzmq_component.so：将识别文本发送给后续 RAG 主控模块；
#   pthread：支持音频回调及相关并发任务。
target_link_libraries(sherpa-onnx-microphone-test1 portaudio_static sherpa-onnx-core  zmq   /usr/local/lib/libzmq_component.so  ${ZeroMQ_LIBRARIES}    pthread  
)


# 写入运行时动态库搜索路径，使安装后的可执行文件能够找到
# sherpa-onnx 及项目依赖的共享库。
target_link_libraries(sherpa-onnx-microphone-test1 "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../lib")
target_link_libraries(sherpa-onnx-microphone-test1 "-Wl,-rpath,${SHERPA_ONNX_RPATH_ORIGIN}/../../../sherpa_onnx/lib")

# 将编译产物安装到 bin 目录，部署后可从该目录启动 ASR 程序。
install(
    TARGETS sherpa-onnx-microphone-test1 
    DESTINATION
      bin

  )

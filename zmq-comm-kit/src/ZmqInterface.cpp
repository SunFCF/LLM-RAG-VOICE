#include "ZmqInterface.h"

namespace zmq_component {

ZmqCommunicationError::ZmqCommunicationError(const std::string& what)
    : std::runtime_error("ZMQ Error: " + what) {}

void ZmqInterface::setupSocket(int socket_type, const std::string& address) {
    // 公共 socket 初始化逻辑：Client/Server 只传入 REQ 或 REP 类型即可复用。
    try {
        context_ = std::make_unique<zmq::context_t>(1);// 创建 ZeroMQ 上下文(创建一个 ZeroMQ I/O 线程)
        socket_ = std::make_unique<zmq::socket_t>(*context_, socket_type);// 创建 ZeroMQ socket
        
        // 设置收发超时，避免某个模块异常时整个链路永久阻塞。
        socket_->set(zmq::sockopt::rcvtimeo, timeout_ms_);
        socket_->set(zmq::sockopt::sndtimeo, timeout_ms_);

        // REP 服务端 bind 绑定监听地址，REQ 客户端 connect 创建链接地址。
        (socket_type == ZMQ_REP) ? socket_->bind(address) 
                                  : socket_->connect(address);
    } catch (const zmq::error_t& e) {
        throw ZmqCommunicationError(e.what());
    }
}

ZmqInterface::~ZmqInterface() {
    // 统一关闭 socket/context，释放 ZeroMQ 资源。
    if (socket_) socket_->close();
    if (context_) context_->close();
}

void ZmqInterface::setTimeout(int milliseconds) {
    // 支持运行时调整收发超时时间，已创建 socket 时同步更新选项。
    timeout_ms_ = milliseconds;
    if (socket_) {
        socket_->set(zmq::sockopt::rcvtimeo, timeout_ms_);
        socket_->set(zmq::sockopt::sndtimeo, timeout_ms_);
    }
}

} // namespace zmq_component

#include "ZmqClient.h"

namespace zmq_component {

ZmqClient::ZmqClient(const std::string& address) {
    // 客户端使用 ZMQ_REQ：主动 connect 到服务端，发送请求后必须等待一次回复。
    setupSocket(ZMQ_REQ, address);
}

void ZmqClient::sendRequest(const std::string& message) {
    // 将 std::string 拷贝进 zmq::message_t 后发送。
    zmq::message_t request(message.size()); 
    memcpy(request.data(), message.data(), message.size());
    if (!socket_->send(request, zmq::send_flags::none)) {
        throw ZmqCommunicationError("Send timeout");
    }
}

std::string ZmqClient::receiveResponse() {
    // REQ 模式要求 send/recv 交替执行；这里等待服务端确认或返回结果（阻塞等待回复）。
    zmq::message_t reply;
    if (!socket_->recv(reply)) {
        throw ZmqCommunicationError("Receive timeout");
    }
    return {static_cast<char*>(reply.data()), reply.size()};
}

std::string ZmqClient::request(const std::string& message) {
    // 对外提供同步请求接口，调用方只需要关心“发消息并拿到回复”。
    sendRequest(message);
    return receiveResponse();
}

} // namespace zmq_component

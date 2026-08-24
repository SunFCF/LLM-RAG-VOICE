#include "ZmqServer.h"

namespace zmq_component
{

    ZmqServer::ZmqServer(const std::string &address)
    {
        // 服务端使用 ZMQ_REP：bind 到端口，等待客户端请求并返回响应。
        setupSocket(ZMQ_REP, address);
    }

    std::string ZmqServer::receive()
    {
        // 阻塞等待一条请求消息，超时会抛出 ZmqCommunicationError。
        zmq::message_t request;
        if (!socket_->recv(request))
        {
            throw ZmqCommunicationError("Receive timeout");
        }
        // 返回接受到的消息的内容
        return {static_cast<char *>(request.data()), request.size()};
    }

    void ZmqServer::send(const std::string &response)
    {
        // REP 模式服务端在 receive 之后必须 send 一次，否则下一轮请求无法继续。
        zmq::message_t reply(response.size());
        memcpy(reply.data(), response.data(), response.size());
        if (!socket_->send(reply, zmq::send_flags::none))
        {
            throw ZmqCommunicationError("Send timeout");
        }
    }

} // namespace zmq_component

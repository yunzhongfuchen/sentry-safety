#pragma once

// 检测结果回传：把 SoC 侧每帧的检测框以 JSON POST 到配置的 HTTP 端点。
// 端点通过环境变量 DET_POST_URL 指定，例如：
//   DET_POST_URL=http://192.168.99.101:8111/api/corerain/detections
// 未设置时本模块完全不启用，行为与官方示例一致。

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "httplib.h"
#include "yolo_postprocess/postprocess_types.hpp"

class DetReporter {
public:
    static DetReporter& instance()
    {
        static DetReporter inst;
        return inst;
    }

    // 从环境变量读取上报地址；未设置则保持关闭
    void enableFromEnv(const char* env_name = "DET_POST_URL")
    {
        if (enabled_.load()) {
            return;
        }
        const char* url = std::getenv(env_name);
        if (!url || !url[0]) {
            return;
        }
        std::string rest(url);
        if (rest.rfind("http://", 0) == 0) {
            rest = rest.substr(7);
        } else if (rest.rfind("https://", 0) == 0) {
            // 只支持明文 HTTP
            return;
        }
        const size_t slash = rest.find('/');
        const std::string hostport = (slash == std::string::npos) ? rest : rest.substr(0, slash);
        path_ = (slash == std::string::npos) ? "/" : rest.substr(slash);
        const size_t colon = hostport.find(':');
        if (colon == std::string::npos) {
            host_ = hostport;
            port_ = 80;
        } else {
            host_ = hostport.substr(0, colon);
            port_ = std::atoi(hostport.substr(colon + 1).c_str());
        }
        if (host_.empty() || port_ <= 0) {
            return;
        }
        enabled_.store(true);
        thread_ = std::thread(&DetReporter::loop, this);
    }

    bool enabled() const { return enabled_.load(); }

    // 推理线程调用：只做入队，绝不阻塞
    void push(const std::string& stream_id, uint64_t seq,
              const std::vector<YolovxBoxOutput>& boxes)
    {
        if (!enabled_.load()) {
            return;
        }
        char head[160];
        const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::system_clock::now().time_since_epoch())
                                .count();
        std::snprintf(head, sizeof(head),
                      "{\"stream_id\":\"%s\",\"seq\":%llu,\"ts_ms\":%lld,\"boxes\":[",
                      stream_id.c_str(), static_cast<unsigned long long>(seq),
                      static_cast<long long>(now_ms));

        std::string payload(head);
        payload.reserve(128 + boxes.size() * 96);
        char item[192];
        for (size_t i = 0; i < boxes.size(); ++i) {
            const auto& b = boxes[i];
            std::snprintf(item, sizeof(item),
                          "%s{\"label\":\"%s\",\"score\":%.4f,\"x\":%.5f,\"y\":%.5f,"
                          "\"w\":%.5f,\"h\":%.5f}",
                          (i == 0 ? "" : ","), b.label.c_str(),
                          static_cast<double>(b.confidence),
                          static_cast<double>(b.x), static_cast<double>(b.y),
                          static_cast<double>(b.w), static_cast<double>(b.h));
            payload += item;
        }
        payload += "]}";

        std::lock_guard<std::mutex> lock(mtx_);
        if (queue_.size() >= kMaxQueue) {
            queue_.pop_front();
            dropped_.fetch_add(1);
        }
        queue_.emplace_back(std::move(payload));
        cv_.notify_one();
    }

    void stop()
    {
        if (!enabled_.load()) {
            return;
        }
        enabled_.store(false);
        cv_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    uint64_t dropped() const { return dropped_.load(); }
    uint64_t sent() const { return sent_.load(); }
    uint64_t failed() const { return failed_.load(); }

private:
    static constexpr size_t kMaxQueue = 128;

    DetReporter() = default;

    void loop()
    {
        httplib::Client cli(host_, port_);
        cli.set_connection_timeout(1, 0);
        cli.set_read_timeout(1, 0);
        cli.set_write_timeout(1, 0);
        cli.set_keep_alive(true);

        while (enabled_.load()) {
            std::string payload;
            {
                std::unique_lock<std::mutex> lock(mtx_);
                cv_.wait_for(lock, std::chrono::milliseconds(200), [this]() {
                    return !queue_.empty() || !enabled_.load();
                });
                if (queue_.empty()) {
                    continue;
                }
                payload = std::move(queue_.front());
                queue_.pop_front();
            }
            auto res = cli.Post(path_.c_str(), payload, "application/json");
            if (res && res->status >= 200 && res->status < 300) {
                sent_.fetch_add(1);
            } else {
                failed_.fetch_add(1);
            }
        }
    }

    std::string host_;
    std::string path_ = "/";
    int port_ = 80;
    std::atomic<bool> enabled_{false};
    std::atomic<uint64_t> dropped_{0};
    std::atomic<uint64_t> sent_{0};
    std::atomic<uint64_t> failed_{0};
    std::deque<std::string> queue_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::thread thread_;
};

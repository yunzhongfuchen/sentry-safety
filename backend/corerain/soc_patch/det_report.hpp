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
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "httplib.h"
#include "nv12_frame.hpp"
#include "yolo_postprocess/postprocess_types.hpp"

#include <libyuv.h>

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
    }

    bool enabled() const { return enabled_.load(); }

    // 推理线程调用：只做入队，绝不阻塞
    // frame 非空时按 kThumbIntervalMs 限频附带一张缩略图（NV12 原始字节，
    // base64），后端用它作为该帧的证据图 —— 这样才能保证「判定用的框」与
    // 「证据帧」来自同一帧，不受 RTSP 管道延迟影响。
    void push(const std::string& stream_id, uint64_t seq,
              const std::vector<YolovxBoxOutput>& boxes,
              const Nv12Frame* frame = nullptr)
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

        std::string base(head);
        base.reserve(128 + boxes.size() * 96);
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
            base += item;
        }
        base += "]";

        // 框走主通道：小包高频（几十毫秒一封），必须畅通
        publish(stream_id, base + "}");

        // 缩略图走独立通道：640 宽 NV12 base64 约 1.4MB，在卡到主机这条
        // 往返约 50ms 的链路上要占用几百毫秒（TCP 窗口限制）。混在框通道里
        // 会把整条通道堵住，密框场景下上报频率直接掉到 1/3（实测戴口罩
        // 那路 12Hz 掉到 5.8Hz，最长间隔 811ms，主画面框就一跳一跳的）。
        if (frame != nullptr && frame->valid() && !boxes.empty()) {
            Channel& tch = channelFor(stream_id + "#thumb");
            long long last = tch.last_thumb_ms.load();
            if (now_ms - last >= kThumbIntervalMs &&
                tch.last_thumb_ms.compare_exchange_strong(last, now_ms)) {
                int thumb_w = 0;
                int thumb_h = 0;
                std::string thumb = makeThumb(*frame, thumb_w, thumb_h);
                if (!thumb.empty()) {
                    char meta[80];
                    std::snprintf(meta, sizeof(meta), ",\"thumb_w\":%d,\"thumb_h\":%d,\"thumb\":\"",
                                  thumb_w, thumb_h);
                    // 带上同一帧的框，后端判告警时框与证据图仍然同帧
                    std::string with_thumb = base;
                    with_thumb += meta;
                    with_thumb += thumb;
                    with_thumb += "\"}";
                    publish(stream_id + "#thumb", std::move(with_thumb));
                }
            }
        }
    }

    void stop()
    {
        if (!enabled_.exchange(false)) {
            return;
        }
        std::vector<Channel*> all;
        {
            std::lock_guard<std::mutex> lock(chans_mtx_);
            for (auto& kv : chans_) {
                all.push_back(kv.second.get());
            }
        }
        for (Channel* ch : all) {
            {
                std::lock_guard<std::mutex> lock(ch->mtx);
                ch->stop_flag = true;
            }
            ch->cv.notify_all();
        }
        for (Channel* ch : all) {
            if (ch->th.joinable()) {
                ch->th.join();
            }
        }
    }

    uint64_t dropped() const { return dropped_.load(); }

    uint64_t sent() const
    {
        uint64_t total = 0;
        std::lock_guard<std::mutex> lock(chans_mtx_);
        for (const auto& kv : chans_) {
            total += kv.second->sent.load();
        }
        return total;
    }

    uint64_t failed() const
    {
        uint64_t total = 0;
        std::lock_guard<std::mutex> lock(chans_mtx_);
        for (const auto& kv : chans_) {
            total += kv.second->failed.load();
        }
        return total;
    }

private:
    // 单路发送通道：每路一条长连接，互不阻塞
    struct Channel {
        std::mutex mtx;
        std::condition_variable cv;
        std::string payload;
        bool has = false;
        bool stop_flag = false;
        std::thread th;
        std::atomic<uint64_t> sent{0};
        std::atomic<uint64_t> failed{0};
        // 本路缩略图限频（多路各自计时，否则四路抢一个全局时间戳）
        std::atomic<long long> last_thumb_ms{0};
    };

    // 缩略图限频：证据帧按告警使用，1 秒一张足够。
    // 缩略图单独走一条通道（stream_id 加 "#thumb" 后缀），后端按前缀匹配
    // 仍归到该路名下，所以不影响取框逻辑。
    static constexpr long long kThumbIntervalMs = 1000;
    static constexpr int kThumbWidth = 640;

    static std::string base64Encode(const uint8_t* data, size_t len)
    {
        static const char kTable[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        out.reserve((len + 2) / 3 * 4);
        size_t i = 0;
        for (; i + 2 < len; i += 3) {
            const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                               (static_cast<uint32_t>(data[i + 1]) << 8) |
                               static_cast<uint32_t>(data[i + 2]);
            out.push_back(kTable[(v >> 18) & 63]);
            out.push_back(kTable[(v >> 12) & 63]);
            out.push_back(kTable[(v >> 6) & 63]);
            out.push_back(kTable[v & 63]);
        }
        if (i < len) {
            uint32_t v = static_cast<uint32_t>(data[i]) << 16;
            if (i + 1 < len) {
                v |= static_cast<uint32_t>(data[i + 1]) << 8;
            }
            out.push_back(kTable[(v >> 18) & 63]);
            out.push_back(kTable[(v >> 12) & 63]);
            out.push_back(i + 1 < len ? kTable[(v >> 6) & 63] : '=');
            out.push_back('=');
        }
        return out;
    }

    // NV12 等比缩到 kThumbWidth 宽，返回 base64
    static std::string makeThumb(const Nv12Frame& frame, int& out_w, int& out_h)
    {
        if (frame.width <= 0 || frame.height <= 0) {
            return {};
        }
        int dst_w = frame.width < kThumbWidth ? frame.width : kThumbWidth;
        dst_w &= ~1;
        int dst_h = static_cast<int>(frame.height * (static_cast<double>(dst_w) / frame.width));
        dst_h &= ~1;
        if (dst_w <= 0 || dst_h <= 0) {
            return {};
        }
        std::vector<uint8_t> buf(static_cast<size_t>(dst_w) * dst_h * 3 / 2);
        uint8_t* dst_y = buf.data();
        uint8_t* dst_uv = dst_y + static_cast<size_t>(dst_w) * dst_h;
        const int ret = libyuv::NV12Scale(
            frame.yPlane(), frame.y_stride, frame.uvPlane(), frame.uv_stride,
            frame.width, frame.height,
            dst_y, dst_w, dst_uv, dst_w,
            dst_w, dst_h, libyuv::kFilterBox);
        if (ret != 0) {
            return {};
        }
        out_w = dst_w;
        out_h = dst_h;
        return base64Encode(buf.data(), buf.size());
    }

    DetReporter() = default;

    Channel& channelFor(const std::string& stream_id)
    {
        std::lock_guard<std::mutex> lock(chans_mtx_);
        auto it = chans_.find(stream_id);
        if (it != chans_.end()) {
            return *it->second;
        }
        auto ch = std::make_unique<Channel>();
        Channel* raw = ch.get();
        ch->th = std::thread(&DetReporter::sendLoop, this, raw);
        chans_.emplace(stream_id, std::move(ch));
        return *raw;
    }

    // 写入指定通道：只保留最新一封，发送跟不上时丢弃中间帧。后端只需要
    // 最新结果，积压只会让几秒前的框被当成当前的框。
    void publish(const std::string& channel_key, std::string payload)
    {
        Channel& ch = channelFor(channel_key);
        {
            std::lock_guard<std::mutex> lock(ch.mtx);
            if (ch.has) {
                dropped_.fetch_add(1);
            }
            ch.payload = std::move(payload);
            ch.has = true;
        }
        ch.cv.notify_one();
    }

    void sendLoop(Channel* ch)
    {
        httplib::Client cli(host_, port_);
        cli.set_connection_timeout(1, 0);
        cli.set_read_timeout(1, 0);
        cli.set_write_timeout(1, 0);
        cli.set_keep_alive(true);

        while (enabled_.load()) {
            std::string payload;
            {
                std::unique_lock<std::mutex> lock(ch->mtx);
                ch->cv.wait_for(lock, std::chrono::milliseconds(500),
                                [ch]() { return ch->has || ch->stop_flag; });
                if (ch->stop_flag) {
                    return;
                }
                if (!ch->has) {
                    continue;
                }
                payload = std::move(ch->payload);
                ch->has = false;
            }
            auto res = cli.Post(path_.c_str(), payload, "application/json");
            if (res && res->status >= 200 && res->status < 300) {
                ch->sent.fetch_add(1);
            } else {
                ch->failed.fetch_add(1);
            }
        }
    }

    std::string host_;
    std::string path_ = "/";
    int port_ = 80;
    std::atomic<bool> enabled_{false};
    std::atomic<uint64_t> dropped_{0};
    // sent()/failed() 是 const 方法但需要统计各通道，故声明为 mutable
    mutable std::mutex chans_mtx_;
    std::map<std::string, std::unique_ptr<Channel>> chans_;
};

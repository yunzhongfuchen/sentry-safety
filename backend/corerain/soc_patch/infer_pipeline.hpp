#pragma once

extern "C" {
#include <libavcodec/avcodec.h>
#include <rbmpp/rbmpp_common.h>
}

#include "yolo_infer.hpp"
#include "mmz_helper.hpp"
#include "nv12_frame.hpp"
#include <glog/logging.h>
#include <libyuv.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef ENABLE_NV12_DMA_COPY
#define ENABLE_NV12_DMA_COPY 0
#endif

class InferPipeline {
public:
    InferPipeline() = default;
    ~InferPipeline() { release(); }

    InferPipeline(const InferPipeline&) = delete;
    InferPipeline& operator=(const InferPipeline&) = delete;

private:
    static constexpr int kPoolSizeMb = 240;
    static constexpr size_t kDefaultMaxQueue = 24;
    static constexpr int kMaxThreads = 6;

    using Clock = std::chrono::steady_clock;

    struct InferTask {
        std::string stream_id;
        Nv12Frame nv12;
        Clock::time_point enqueued_at{};
        std::function<void(const std::vector<YolovxBoxOutput>& boxes,
                           const Nv12Frame& nv12)> on_complete;
    };

    struct WorkerSlot {
        RboRunner yolo;
        CR_DeviceMem rgb_buf_ping = {};
        CR_DeviceMem rgb_buf_pong = {};
        CR_DeviceMem codec0_rgb = {};
        CR_DeviceMem codec0_scaled_nv12 = {};
    };

    MmzPoolHelper pool_;
    int eng_id_ = 0;
    int in_w_ = 0;
    int in_h_ = 0;
    float confidence_ = 0.3f;
    int thread_count_ = 1;
    bool ready_ = false;
    std::string yolo_model_;

    std::vector<std::unique_ptr<WorkerSlot>> workers_;
    std::vector<std::thread> worker_threads_;
    std::atomic<bool> workers_running_{false};
    std::atomic<int> busy_workers_{0};

    std::deque<InferTask> task_queue_;
    mutable std::mutex queue_mtx_;
    std::condition_variable queue_cv_;
    size_t max_queue_tasks_ = kDefaultMaxQueue;
    std::atomic<uint64_t> dropped_infer_tasks_total_{0};

    mutable std::mutex state_mtx_;
    std::unordered_map<std::string, int32_t> frame_counter_;
    std::atomic<uint64_t> win_submitted_{0};
    std::atomic<uint64_t> win_skipped_interval_{0};
    std::atomic<uint64_t> win_submit_copy_us_{0};
    std::atomic<uint64_t> win_completed_{0};
    std::atomic<uint64_t> win_failed_{0};
    std::atomic<uint64_t> win_dropped_{0};
    std::atomic<uint64_t> win_queue_wait_us_{0};
    std::atomic<uint64_t> win_nv12_rgb_us_{0};
    std::atomic<uint64_t> win_preprocess_us_{0};
    std::atomic<uint64_t> win_npu_us_{0};
    std::atomic<uint64_t> win_callback_us_{0};

    static uint64_t elapsedUs(Clock::time_point start)
    {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            Clock::now() - start).count());
    }

    static constexpr const char* kCodec0Zone = "CODEC0";

    static const rbmppFrame* getRbmppFrame(const AVFrame* frame)
    {
        if (!frame || !frame->buf[0] || !frame->buf[0]->data ||
            frame->buf[0]->size < sizeof(rbmppFrame)) {
            return nullptr;
        }
        return reinterpret_cast<const rbmppFrame*>(frame->buf[0]->data);
    }

    bool prepareDetectorInput(WorkerSlot& slot, CR_DeviceMem& prep_buf, const Nv12Frame& nv12)
    {
        if (!nv12.valid() || prep_buf.vir_address == 0 || prep_buf.phy_address == 0 ||
            slot.codec0_rgb.vir_address == 0 || slot.codec0_rgb.phy_address == 0 ||
            in_w_ <= 0 || in_h_ <= 0) {
            return false;
        }

        const int src_w = nv12.width;
        const int src_h = nv12.height;
        const size_t rgb_bytes = static_cast<size_t>(in_w_) * static_cast<size_t>(in_h_) * 3;
        auto* dst_rgb = reinterpret_cast<uint8_t*>(slot.codec0_rgb.vir_address);
        const int dst_stride = in_w_ * 3;

        const auto t_nv12_rgb = Clock::now();
        int ret = -1;
        if (src_w == in_w_ && src_h == in_h_) {
            ret = libyuv::NV12ToRAW(
                nv12.yPlane(), nv12.y_stride,
                nv12.uvPlane(), nv12.uv_stride,
                dst_rgb, dst_stride,
                in_w_, in_h_);
        } else {
            if (slot.codec0_scaled_nv12.vir_address == 0) {
                return false;
            }
            // letterbox：等比缩放到 in_w_ x in_h_ 内并居中留边（114 灰），
            // 与训练时的预处理一致；直接拉伸会让 16:9 画面里的人变形，导致漏检和类别错乱
            const float s = std::min(static_cast<float>(in_w_) / static_cast<float>(src_w),
                                     static_cast<float>(in_h_) / static_cast<float>(src_h));
            int nw = static_cast<int>(src_w * s) & ~1;
            int nh = static_cast<int>(src_h * s) & ~1;
            if (nw < 2) nw = 2;
            if (nh < 2) nh = 2;
            if (nw > in_w_) nw = in_w_ & ~1;
            if (nh > in_h_) nh = in_h_ & ~1;
            const int pad_x = (in_w_ - nw) / 2;
            const int pad_y = (in_h_ - nh) / 2;

            std::memset(dst_rgb, 114, rgb_bytes);

            auto* scaled_y = reinterpret_cast<uint8_t*>(slot.codec0_scaled_nv12.vir_address);
            uint8_t* scaled_uv = scaled_y + static_cast<size_t>(nw) * static_cast<size_t>(nh);
            ret = libyuv::NV12Scale(
                nv12.yPlane(), nv12.y_stride,
                nv12.uvPlane(), nv12.uv_stride,
                src_w, src_h,
                scaled_y, nw,
                scaled_uv, nw,
                nw, nh,
                libyuv::kFilterBox);
            if (ret != 0) {
                return false;
            }
            ret = libyuv::NV12ToRAW(
                scaled_y, nw,
                scaled_uv, nw,
                dst_rgb + static_cast<size_t>(pad_y) * dst_stride + static_cast<size_t>(pad_x) * 3,
                dst_stride,
                nw, nh);
        }
        win_nv12_rgb_us_.fetch_add(elapsedUs(t_nv12_rgb), std::memory_order_relaxed);
        if (ret != 0) {
            return false;
        }

        const auto t_preprocess = Clock::now();
        const bool ok = pool_.CopyD2D(
            prep_buf.phy_address, slot.codec0_rgb.phy_address, rgb_bytes);
        if (!ok) {
            LOG_EVERY_N(ERROR, 30) << "rgb d2d copy fail"
                                   << " src_phy=0x" << std::hex << slot.codec0_rgb.phy_address
                                   << " dst_phy=0x" << prep_buf.phy_address
                                   << " size=" << std::dec << rgb_bytes;
        }
        win_preprocess_us_.fetch_add(elapsedUs(t_preprocess), std::memory_order_relaxed);
        return ok;
    }

    void releaseNv12Frame(Nv12Frame& frame)
    {
        if (frame.buf.phy_address != 0) {
            pool_.FreeBlock(frame.buf);
        }
        frame = {};
    }

    bool copyFrameNv12(const AVFrame* frame, Nv12Frame& out)
    {
        if (!frame || frame->width <= 0 || frame->height <= 0) {
            return false;
        }

        if (frame->format != AV_PIX_FMT_NV12 || !frame->data[0] || !frame->data[1]) {
            return false;
        }
        const int y_stride = frame->linesize[0] > 0 ? frame->linesize[0] : frame->width;
        const int uv_stride = frame->linesize[1] > 0 ? frame->linesize[1] : y_stride;
        const size_t chroma_offset = static_cast<size_t>(frame->data[1] - frame->data[0]);
        if (chroma_offset == 0) {
            return false;
        }
        size_t block_size = chroma_offset + static_cast<size_t>(uv_stride) *
                                            static_cast<size_t>((frame->height + 1) / 2);

#if ENABLE_NV12_DMA_COPY
        const rbmppFrame* mpp_frame = getRbmppFrame(frame);
        if (!mpp_frame || mpp_frame->phyAddr[0] == 0 || mpp_frame->blockSize == 0) {
            LOG_EVERY_N(ERROR, 30) << "invalid rbmpp frame info, stream frame cannot be copied";
            return false;
        }
        block_size = static_cast<size_t>(mpp_frame->blockSize);
#endif
        if (block_size > static_cast<size_t>(std::numeric_limits<unsigned int>::max())) {
            LOG_EVERY_N(ERROR, 30) << "invalid nv12 block size"
                                   << " block_size=" << block_size;
            return false;
        }

        CR_DeviceMem dst = pool_.AllocFromPool(static_cast<unsigned int>(block_size));
        if (dst.vir_address == 0 || dst.phy_address == 0) {
            LOG_EVERY_N(ERROR, 30) << "alloc nv12 mmz buffer fail, size=" << block_size;
            return false;
        }

#if ENABLE_NV12_DMA_COPY
        pool_.InvalidBlock(dst);
        if (!pool_.CopyD2D(dst.phy_address, mpp_frame->phyAddr[0], block_size)) {
            LOG_EVERY_N(ERROR, 30) << "copy nv12 by dma fail"
                                   << " src_phy=0x" << std::hex << mpp_frame->phyAddr[0]
                                   << " dst_phy=0x" << dst.phy_address
                                   << " size=" << std::dec << block_size;
            pool_.FreeBlock(dst);
            return false;
        }
#else
        std::memcpy(reinterpret_cast<void*>(dst.vir_address), frame->data[0], block_size);
        pool_.FlushBlock(dst);
#endif

        out.buf = dst;
        out.width = frame->width;
        out.height = frame->height;
        out.y_stride = y_stride;
        out.uv_stride = uv_stride;
        out.chroma_offset = chroma_offset;
        out.block_size = block_size;
        return true;
    }

    static CR_DeviceMem& pickRgbBuf(WorkerSlot& slot, int idx)
    {
        return idx == 0 ? slot.rgb_buf_ping : slot.rgb_buf_pong;
    }

    void releaseWorkerSlots()
    {
        auto* mmz = Singleton<MmzHelper>::getInstance();
        for (auto& slot : workers_) {
            if (!slot) {
                continue;
            }
            if (slot->rgb_buf_ping.vir_address != 0) {
                pool_.FreeBlock(slot->rgb_buf_ping);
                slot->rgb_buf_ping = {};
            }
            if (slot->rgb_buf_pong.vir_address != 0) {
                pool_.FreeBlock(slot->rgb_buf_pong);
                slot->rgb_buf_pong = {};
            }
            if (slot->codec0_rgb.phy_address != 0 && mmz) {
                mmz->DeviceMemUnmap(slot->codec0_rgb);
                mmz->DeviceMemFree(slot->codec0_rgb);
                slot->codec0_rgb = {};
            }
            if (slot->codec0_scaled_nv12.phy_address != 0 && mmz) {
                mmz->DeviceMemUnmap(slot->codec0_scaled_nv12);
                mmz->DeviceMemFree(slot->codec0_scaled_nv12);
                slot->codec0_scaled_nv12 = {};
            }
            slot->yolo.release();
        }
        workers_.clear();
    }

    void workerLoop(int worker_id)
    {
        WorkerSlot& slot = *workers_[static_cast<size_t>(worker_id)];
        bool has_pending = false;
        int infer_buf_idx = 0;
        InferTask pending_task;

        auto finishPending = [&]() -> bool {
            if (!has_pending) {
                return true;
            }
            std::vector<YolovxBoxOutput> boxes;
            const auto t_npu = Clock::now();
            // letterbox 反算需要原始帧尺寸
            if (!slot.yolo.finishDetector(boxes, confidence_,
                                          pending_task.nv12.width, pending_task.nv12.height)) {
                releaseNv12Frame(pending_task.nv12);
                win_failed_.fetch_add(1, std::memory_order_relaxed);
                has_pending = false;
                return false;
            }
            win_npu_us_.fetch_add(elapsedUs(t_npu), std::memory_order_relaxed);
            win_completed_.fetch_add(1, std::memory_order_relaxed);
            if (pending_task.on_complete && workers_running_.load()) {
                const auto t_cb = Clock::now();
                pending_task.on_complete(boxes, pending_task.nv12);
                win_callback_us_.fetch_add(elapsedUs(t_cb), std::memory_order_relaxed);
            }
            releaseNv12Frame(pending_task.nv12);
            has_pending = false;
            return true;
        };

        while (true) {
            InferTask task;
            uint64_t queue_wait_us = 0;
            {
                std::unique_lock<std::mutex> lock(queue_mtx_);
                queue_cv_.wait(lock, [this]() {
                    return !task_queue_.empty() || !workers_running_.load();
                });
                if (!workers_running_.load()) {
                    break;
                }
                if (task_queue_.empty()) {
                    continue;
                }
                task = std::move(task_queue_.front());
                task_queue_.pop_front();
                if (task.enqueued_at != Clock::time_point{}) {
                    queue_wait_us = elapsedUs(task.enqueued_at);
                }
            }
            win_queue_wait_us_.fetch_add(queue_wait_us, std::memory_order_relaxed);
            busy_workers_.fetch_add(1, std::memory_order_relaxed);

            if (!workers_running_.load()) {
                releaseNv12Frame(task.nv12);
                busy_workers_.fetch_sub(1, std::memory_order_relaxed);
                break;
            }

            const int prep_buf_idx = has_pending ? (1 - infer_buf_idx) : infer_buf_idx;
            CR_DeviceMem& prep_buf = pickRgbBuf(slot, prep_buf_idx);

            if (!prepareDetectorInput(slot, prep_buf, task.nv12)) {
                win_failed_.fetch_add(1, std::memory_order_relaxed);
                releaseNv12Frame(task.nv12);
                busy_workers_.fetch_sub(1, std::memory_order_relaxed);
                LOG_EVERY_N(ERROR, 30) << "preprocess fail, stream_id=" << task.stream_id;
                continue;
            }

            if (!workers_running_.load()) {
                releaseNv12Frame(task.nv12);
                busy_workers_.fetch_sub(1, std::memory_order_relaxed);
                break;
            }

            if (has_pending) {
                if (!finishPending()) {
                    releaseNv12Frame(task.nv12);
                    busy_workers_.fetch_sub(1, std::memory_order_relaxed);
                    continue;
                }
            }

            if (!workers_running_.load()) {
                releaseNv12Frame(task.nv12);
                busy_workers_.fetch_sub(1, std::memory_order_relaxed);
                break;
            }

            if (!slot.yolo.startDetector(prep_buf)) {
                win_failed_.fetch_add(1, std::memory_order_relaxed);
                releaseNv12Frame(task.nv12);
                busy_workers_.fetch_sub(1, std::memory_order_relaxed);
                LOG_EVERY_N(ERROR, 30) << "yolo infer start fail, stream_id=" << task.stream_id;
                continue;
            }
            pending_task = std::move(task);
            has_pending = true;
            infer_buf_idx = prep_buf_idx;
            busy_workers_.fetch_sub(1, std::memory_order_relaxed);
        }

        busy_workers_.fetch_add(1, std::memory_order_relaxed);
        finishPending();
        busy_workers_.fetch_sub(1, std::memory_order_relaxed);
    }

    void stopWorkers()
    {
        abort();
        for (auto& th : worker_threads_) {
            if (th.joinable()) {
                th.join();
            }
        }
        worker_threads_.clear();
        busy_workers_.store(0);
    }

    bool startWorkers(int thread_count, std::string* err = nullptr)
    {
        stopWorkers();
        thread_count_ = thread_count;
        workers_running_.store(true);
        worker_threads_.reserve(static_cast<size_t>(thread_count_));
        try {
            for (int i = 0; i < thread_count_; ++i) {
                worker_threads_.emplace_back(&InferPipeline::workerLoop, this, i);
            }
        } catch (const std::exception& e) {
            stopWorkers();
            const std::string msg = std::string("start infer threads fail: ") + e.what();
            if (err) {
                *err = msg;
            }
            LOG(ERROR) << msg;
            return false;
        }
        return true;
    }

    bool initWorkers(int thread_count, const std::string& yolo_model, std::string* err = nullptr)
    {
        auto fail = [&](const std::string& msg) {
            if (err) {
                *err = msg;
            }
            LOG(ERROR) << msg;
            releaseWorkerSlots();
            return false;
        };

        releaseWorkerSlots();
        workers_.reserve(static_cast<size_t>(thread_count));
        for (int i = 0; i < thread_count; ++i) {
            auto slot = std::make_unique<WorkerSlot>();
            std::string load_err;
            if (!slot->yolo.loadRbo(eng_id_, yolo_model, &load_err)) {
                return fail("infer worker " + std::to_string(i) + " " +
                            (load_err.empty() ? ("load model fail, model=" + yolo_model)
                                              : load_err));
            }
            slot->rgb_buf_ping = pool_.AllocFromPool(static_cast<unsigned int>(in_w_ * in_h_ * 3));
            if (slot->rgb_buf_ping.vir_address == 0) {
                return fail("infer worker " + std::to_string(i) +
                            ": alloc rgb mmz buffer fail");
            }
            slot->rgb_buf_pong = pool_.AllocFromPool(static_cast<unsigned int>(in_w_ * in_h_ * 3));
            if (slot->rgb_buf_pong.vir_address == 0) {
                return fail("infer worker " + std::to_string(i) +
                            ": alloc rgb mmz alt buffer fail");
            }
            auto* mmz = Singleton<MmzHelper>::getInstance();
            if (!mmz) {
                return fail("infer worker " + std::to_string(i) + ": mmz helper empty");
            }
            mmz->InitDeviceMemResource();
            const uint64_t rgb_bytes =
                static_cast<uint64_t>(in_w_) * static_cast<uint64_t>(in_h_) * 3;
            const uint64_t nv12_bytes = rgb_bytes / 2;
            slot->codec0_rgb = mmz->DeviceMemCreateZone(rgb_bytes, kCodec0Zone);
            if (slot->codec0_rgb.phy_address == 0 || slot->codec0_rgb.vir_address == 0) {
                return fail("infer worker " + std::to_string(i) + ": alloc CODEC0 rgb fail");
            }
            slot->codec0_scaled_nv12 = mmz->DeviceMemCreateZone(nv12_bytes, kCodec0Zone);
            if (slot->codec0_scaled_nv12.phy_address == 0 ||
                slot->codec0_scaled_nv12.vir_address == 0) {
                return fail("infer worker " + std::to_string(i) +
                            ": alloc CODEC0 scaled nv12 fail");
            }
            workers_.push_back(std::move(slot));
        }
        return startWorkers(thread_count, err);
    }

public:
    struct ProfileSnap {
        uint64_t submitted = 0;
        uint64_t skipped_interval = 0;
        uint64_t submit_copy_us = 0;
        uint64_t completed = 0;
        uint64_t failed = 0;
        uint64_t dropped = 0;
        uint64_t queue_wait_us = 0;
        uint64_t nv12_rgb_us = 0;
        uint64_t preprocess_us = 0;
        uint64_t npu_us = 0;
        uint64_t callback_us = 0;
        size_t queue_size = 0;
        int busy_workers = 0;
        int thread_count = 0;
        int eng_id = 0;
    };

    bool init(int eng_id, const std::string& yolo_model, float confidence,
              int thread_count = 2, std::string* err = nullptr)
    {
        auto fail = [&](const std::string& msg) {
            if (err) {
                *err = msg;
            }
            LOG(ERROR) << msg;
            return false;
        };

        release();
        eng_id_ = eng_id;
        confidence_ = confidence > 0.f ? confidence : 0.3f;
        yolo_model_ = yolo_model;
        const int tc = std::max(1, std::min(thread_count, kMaxThreads));
        if (thread_count > kMaxThreads) {
            LOG(WARNING) << "infer_threads capped from " << thread_count
                         << " to " << kMaxThreads;
        }

        RboRunner probe;
        std::string load_err;
        if (!probe.loadRbo(eng_id_, yolo_model, &load_err)) {
            return fail(load_err.empty()
                            ? ("load model fail: " + yolo_model)
                            : load_err);
        }
        in_w_ = probe.getInW();
        in_h_ = probe.getInH();
        const char* postprocess = probe.detectorKindName();
        probe.release();
        if (in_w_ <= 0 || in_h_ <= 0) {
            return fail("load model fail: invalid yolo input size " +
                        std::to_string(in_w_) + "x" + std::to_string(in_h_) +
                        ", model=" + yolo_model);
        }

        const size_t pool_bytes = static_cast<size_t>(kPoolSizeMb) * 1024 * 1024;
        if (!pool_.InitPool(eng_id_, pool_bytes)) {
            return fail("infer init fail: init mmz pool fail, eng_id=" +
                        std::to_string(eng_id_));
        }

        if (!initWorkers(tc, yolo_model, err)) {
            pool_.DestroyPool();
            if (err && err->empty()) {
                *err = "infer init fail: start workers fail, model=" + yolo_model;
            }
            return false;
        }

        ready_ = true;
        LOG(INFO) << "infer pipeline ready, model=" << yolo_model
                  << " postprocess=" << postprocess
                  << " input=" << in_w_ << "x" << in_h_
                  << " confidence=" << confidence_
                  << " infer_threads=" << tc;
        return true;
    }

    using InferCompleteFn = std::function<void(const std::vector<YolovxBoxOutput>& boxes,
                                               const Nv12Frame& nv12)>;

    bool submitFrame(const std::string& stream_id,
                     AVFrame* frame,
                     int det_interval,
                     const InferCompleteFn& on_complete = nullptr)
    {
        if (!frame || frame->width <= 0 || frame->height <= 0 || !ready_) {
            return false;
        }

        const int interval = det_interval > 0 ? det_interval : 5;
        {
            std::lock_guard<std::mutex> lock(state_mtx_);
            int32_t& frame_num = frame_counter_[stream_id];
            frame_num++;
            if (interval > 1 && (frame_num % interval != 0)) {
                win_skipped_interval_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        }

        {
            std::lock_guard<std::mutex> lock(queue_mtx_);
            if (task_queue_.size() >= max_queue_tasks_) {
                win_dropped_.fetch_add(1, std::memory_order_relaxed);
                dropped_infer_tasks_total_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        }

        InferTask task;
        task.stream_id = stream_id;
        task.on_complete = on_complete;
        const auto t_copy = Clock::now();
        if (!copyFrameNv12(frame, task.nv12)) {
            LOG_EVERY_N(ERROR, 30) << "copy nv12 fail, stream_id=" << stream_id;
            return false;
        }
        win_submit_copy_us_.fetch_add(elapsedUs(t_copy), std::memory_order_relaxed);

        task.enqueued_at = Clock::now();
        {
            std::lock_guard<std::mutex> lock(queue_mtx_);
            if (task_queue_.size() >= max_queue_tasks_) {
                releaseNv12Frame(task.nv12);
                win_dropped_.fetch_add(1, std::memory_order_relaxed);
                dropped_infer_tasks_total_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            task_queue_.push_back(std::move(task));
        }
        win_submitted_.fetch_add(1, std::memory_order_relaxed);
        queue_cv_.notify_one();
        return true;
    }

    ProfileSnap snapshotAndResetProfile()
    {
        ProfileSnap snap;
        snap.submitted = win_submitted_.exchange(0);
        snap.skipped_interval = win_skipped_interval_.exchange(0);
        snap.submit_copy_us = win_submit_copy_us_.exchange(0);
        snap.completed = win_completed_.exchange(0);
        snap.failed = win_failed_.exchange(0);
        snap.dropped = win_dropped_.exchange(0);
        snap.queue_wait_us = win_queue_wait_us_.exchange(0);
        snap.nv12_rgb_us = win_nv12_rgb_us_.exchange(0);
        snap.preprocess_us = win_preprocess_us_.exchange(0);
        snap.npu_us = win_npu_us_.exchange(0);
        snap.callback_us = win_callback_us_.exchange(0);
        snap.queue_size = queueSize();
        snap.busy_workers = busy_workers_.load();
        snap.thread_count = thread_count_;
        snap.eng_id = eng_id_;
        return snap;
    }

    void removeStream(const std::string& stream_id)
    {
        {
            std::lock_guard<std::mutex> lock(state_mtx_);
            frame_counter_.erase(stream_id);
        }
        std::lock_guard<std::mutex> lock(queue_mtx_);
        for (auto it = task_queue_.begin(); it != task_queue_.end();) {
            if (it->stream_id == stream_id) {
                releaseNv12Frame(it->nv12);
                it = task_queue_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void abort()
    {
        ready_ = false;
        workers_running_.store(false);
        {
            std::lock_guard<std::mutex> lock(queue_mtx_);
            for (auto& task : task_queue_) {
                releaseNv12Frame(task.nv12);
            }
            task_queue_.clear();
        }
        queue_cv_.notify_all();
    }

    void release()
    {
        stopWorkers();
        releaseWorkerSlots();
        pool_.DestroyPool();
        {
            std::lock_guard<std::mutex> lock(state_mtx_);
            frame_counter_.clear();
        }
        win_submitted_.store(0);
        win_skipped_interval_.store(0);
        win_submit_copy_us_.store(0);
        win_completed_.store(0);
        win_failed_.store(0);
        win_dropped_.store(0);
        win_queue_wait_us_.store(0);
        win_nv12_rgb_us_.store(0);
        win_preprocess_us_.store(0);
        win_npu_us_.store(0);
        win_callback_us_.store(0);
        dropped_infer_tasks_total_.store(0);
        ready_ = false;
        in_w_ = 0;
        in_h_ = 0;
        thread_count_ = 1;
        yolo_model_.clear();
    }

    size_t queueSize() const
    {
        std::lock_guard<std::mutex> lock(queue_mtx_);
        return task_queue_.size();
    }

    int busyWorkers() const
    {
        return busy_workers_.load(std::memory_order_relaxed);
    }

    size_t backlog() const
    {
        return queueSize() + static_cast<size_t>(std::max(0, busyWorkers()));
    }

    bool ready() const { return ready_; }
    int engId() const { return eng_id_; }
    int threadCount() const { return thread_count_; }
    uint64_t droppedInferTasks() const { return dropped_infer_tasks_total_.load(); }
};

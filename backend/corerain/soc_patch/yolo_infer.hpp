#pragma once

#include "graph/Graph.h"
#include "graph/Context.h"
#include "rbmem/rbmem_api.h"
#include "mmz_helper.hpp"
#include "yolo_postprocess/postprocess_types.hpp"
#include "yolo_postprocess/postprocess_registry.hpp"
#include "yolo_postprocess/yolov5_postprocess.hpp"
#include "yolo_postprocess/yolov8_postprocess.hpp"
#include "yolo_postprocess/yolov8_pose_postprocess.hpp"
#include "yolo_postprocess/yolov11_postprocess.hpp"
#include "yolo_postprocess/yolov11_joint9_postprocess.hpp"
#include "yolo_postprocess/yolov26_postprocess.hpp"

#include <opencv2/opencv.hpp>
#include "glog/logging.h"

#include <atomic>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

class RboRunner {
    int eng_id_ = 0;

    cr_rt::Graph graph_;
    cr_rt::Model* model_ = nullptr;
    cr_rt::Context *context_ = nullptr;
    cr_rt::ModelIOInfo ioinfo_;
    std::string rbo_file_;
    MmzHelper *mmzOpPtr_ = nullptr;
    std::atomic_bool inited_ = false;
    std::unique_ptr<YoloPostBase> active_post_;
    bool async_pending_ = false;
    int32_t async_job_id_ = -1;
    int post_src_w_ = 0;   // 原始帧宽（letterbox 反算用）
    int post_src_h_ = 0;   // 原始帧高

    std::vector<cr_rt::Tensor> output_tensors_;
    std::unordered_map<std::string, cr_rt::Tensor> output_name_to_tensor_;
    std::vector<std::vector<cr_rt::Tensor>> run_inputs_;
    std::vector<std::vector<cr_rt::Tensor>> run_outputs_;
    cr_rt::Value pending_run_info_;

public:
    RboRunner() = default;
    ~RboRunner() { release(); }

    RboRunner(const RboRunner&) = delete;
    RboRunner& operator=(const RboRunner&) = delete;

private:
    void releaseOutputTensors()
    {
        for (auto& tensor : output_tensors_) {
            mmzOpPtr_->DeviceMemFree(tensor.DeviceMem());
        }
        output_tensors_.clear();
        output_name_to_tensor_.clear();
        run_inputs_.clear();
        run_outputs_.clear();
    }

    bool initOutputTensors()
    {
        releaseOutputTensors();
        if (!mmzOpPtr_ || ioinfo_.output_names.empty()) {
            return false;
        }

        run_inputs_.assign(1, {});
        run_outputs_.assign(1, {});
        for (std::size_t i = 0; i < ioinfo_.output_names.size(); ++i) {
            const std::string& output_name = ioinfo_.output_names[i];
            if (output_name_to_tensor_.find(output_name) == output_name_to_tensor_.end()) {
                const auto dev_mem = mmzOpPtr_->DeviceMemCreate(eng_id_, ioinfo_.output_bytes[i]);
                if (dev_mem.phy_address == 0) {
                    LOG(ERROR) << "Failed to allocate detector output buffer.";
                    releaseOutputTensors();
                    return false;
                }
                output_name_to_tensor_[output_name] = cr_rt::Tensor(
                    dev_mem, ioinfo_.output_shapes[i], ioinfo_.output_types[i]);
                output_tensors_.push_back(output_name_to_tensor_.at(output_name));
                run_outputs_[0].push_back(output_name_to_tensor_.at(output_name));
            } else {
                run_outputs_[0].push_back(Share(output_name_to_tensor_.at(output_name)));
            }
        }
        return true;
    }

    bool buildInputs(CR_DeviceMem dev_mem)
    {
        if (!inited_ || ioinfo_.input_shapes.empty() || ioinfo_.input_types.empty()) {
            return false;
        }
        run_inputs_[0].clear();
        run_inputs_[0].push_back(cr_rt::Tensor(
            dev_mem, ioinfo_.input_shapes[0], ioinfo_.input_types[0]));
        return true;
    }

    static std::string shapeString(const std::vector<int64_t>& shape)
    {
        std::string value = "[";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i != 0) {
                value += ",";
            }
            value += std::to_string(shape[i]);
        }
        value += "]";
        return value;
    }

    static void logModelIoInfo(const std::string& model,
                               const cr_rt::ModelIOInfo& ioinfo,
                               const char* reason)
    {
        LOG(ERROR) << "detector load fail: " << reason << " model=" << model
                   << " inputs=" << ioinfo.input_names.size()
                   << " outputs=" << ioinfo.output_names.size()
                   << " (rbo basename must match a registered yolo post handler)";
    }

    YoloPostprocessContext makePostprocessContext()
    {
        YoloPostprocessContext ctx{
            mmzOpPtr_,
            &run_outputs_,
            getInW(),
            getInH(),
        };
        // 原始帧尺寸：letterbox 反算需要（为 0 时后处理按拉伸处理）
        ctx.src_w = post_src_w_;
        ctx.src_h = post_src_h_;
        return ctx;
    }

    bool resolveDetectorKind(const std::string& model_path)
    {
        active_post_.reset();
        active_post_ = YoloPostRegistry::createByRboName(model_path);
        return static_cast<bool>(active_post_);
    }

    bool parseDetectorOutputs(std::vector<YolovxBoxOutput>& out_box, float confidence_threshold)
    {
        if (!active_post_) {
            out_box.clear();
            return true;
        }
        YoloPostprocessContext ctx = makePostprocessContext();
        return active_post_->parse(ctx, out_box, confidence_threshold);
    }

public:
    bool loadRbo(int dev_id, const std::string &rbo_file__path, std::string* err = nullptr)
    {
        auto fail = [&](const std::string& msg) {
            if (err) {
                *err = msg;
            }
            LOG(ERROR) << msg;
            return false;
        };

        release();
        eng_id_ = dev_id;
        rbo_file_ = rbo_file__path;

        mmzOpPtr_ = Singleton<MmzHelper>::getInstance();
        if (!mmzOpPtr_) {
            return fail("load model fail: mmz helper empty, model=" + rbo_file__path);
        }

        int32_t status = graph_.ParserRboConfig(rbo_file__path);
        if (status != CR_SUCCESS) {
            return fail("load model fail: parse rbo error, ret=" + std::to_string(status) +
                        ", model=" + rbo_file__path);
        }

        auto model_info = graph_.GetModelInfo("main_graph");
        graph_.LoadModel(model_info, dev_id, &model_);
        if (!model_) {
            release();
            return fail("load model fail: LoadModel returned null, model=" + rbo_file__path);
        }
        ioinfo_ = model_->GetIOInfo();
        if (DebugLogControl::enabled()) {
            for (size_t i = 0; i < ioinfo_.input_shapes.size(); ++i) {
                const CR_DataType type = i < ioinfo_.input_types.size()
                    ? ioinfo_.input_types[i] : CR_Unknown;
                const int64_t bytes = i < ioinfo_.input_bytes.size()
                    ? ioinfo_.input_bytes[i] : 0;
                LOG(INFO) << "detector input[" << i << "]"
                          << " shape=" << shapeString(ioinfo_.input_shapes[i])
                          << " type=" << static_cast<int>(type)
                          << " bytes=" << bytes;
            }
            for (size_t i = 0; i < ioinfo_.output_shapes.size(); ++i) {
                const CR_DataType type = i < ioinfo_.output_types.size()
                    ? ioinfo_.output_types[i] : CR_Unknown;
                const int64_t bytes = i < ioinfo_.output_bytes.size()
                    ? ioinfo_.output_bytes[i] : 0;
                LOG(INFO) << "detector output[" << i << "]"
                          << " shape=" << shapeString(ioinfo_.output_shapes[i])
                          << " type=" << static_cast<int>(type)
                          << " bytes=" << bytes;
            }
        }
        if (!resolveDetectorKind(rbo_file__path)) {
            LOG(WARNING) << "detector postprocess disabled: unsupported model name model="
                         << rbo_file__path
                         << " inputs=" << ioinfo_.input_names.size()
                         << " outputs=" << ioinfo_.output_names.size()
                         << " (rbo basename does not match a registered yolo post handler)";
        }
        context_ = new cr_rt::Context(model_);

        if (!initOutputTensors()) {
            logModelIoInfo(rbo_file__path, ioinfo_, "allocate detector output buffer failed");
            release();
            return fail("load model fail: allocate detector output buffer fail, model=" +
                        rbo_file__path);
        }

        inited_ = true;
        LOG(INFO) << "load rbo done, engid: " << eng_id_
                  << " outputs=" << output_tensors_.size()
                  << " postprocess=" << detectorKindName()
                  << " model=" << rbo_file__path;
        return true;
    }

    const char* detectorKindName() const
    {
        return active_post_ ? active_post_->name() : "unknown";
    }

    bool startDetector(CR_DeviceMem dev_mem)
    {
        if (!inited_ || async_pending_) {
            return false;
        }
        if (!buildInputs(dev_mem)) {
            return false;
        }
        pending_run_info_ = cr_rt::Value();
        async_job_id_ = context_->AsyncRun(run_inputs_, run_outputs_, pending_run_info_);
        async_pending_ = true;
        return true;
    }

    // src_w/src_h：原始帧尺寸，供 letterbox 反算；传 0 表示按拉伸处理
    bool finishDetector(std::vector<YolovxBoxOutput>& out_box, float confidence_threshold = 0.3f,
                        int src_w = 0, int src_h = 0)
    {
        if (!inited_ || !async_pending_) {
            return false;
        }
        post_src_w_ = src_w;
        post_src_h_ = src_h;
        if (context_->AsyncWait(async_job_id_) != CR_SUCCESS) {
            async_pending_ = false;
            async_job_id_ = -1;
            LOG(ERROR) << "Detector async wait failed.";
            return false;
        }
        async_pending_ = false;
        async_job_id_ = -1;
        return parseDetectorOutputs(out_box, confidence_threshold);
    }

    bool runAsDetector(CR_DeviceMem dev_mem, std::vector<YolovxBoxOutput> &out_box,
                       float confidence_threshold = 0.3f)
    {
        if (!startDetector(dev_mem)) {
            return false;
        }
        return finishDetector(out_box, confidence_threshold);
    }

    int getInW() const {
        if (ioinfo_.input_shapes.empty()) {
            return 0;
        }
        return ioinfo_.input_shapes[0][2];
    }

    int getInH() const {
        if (ioinfo_.input_shapes.empty()) {
            return 0;
        }
        return ioinfo_.input_shapes[0][1];
    }

    CR_DataType getInputType() const {
        if (ioinfo_.input_types.empty()) {
            return CR_Unknown;
        }
        return ioinfo_.input_types[0];
    }

    void release() {
        if (async_pending_ && context_) {
            context_->AsyncWait(async_job_id_);
        }
        async_pending_ = false;
        async_job_id_ = -1;
        if (mmzOpPtr_) {
            releaseOutputTensors();
        } else {
            output_tensors_.clear();
            output_name_to_tensor_.clear();
            run_inputs_.clear();
            run_outputs_.clear();
        }
        if (context_) {
            delete context_;
            context_ = nullptr;
        }
        if (model_) {
            graph_.ReleaseModel(model_);
            model_ = nullptr;
        }
        active_post_.reset();
        inited_ = false;
    }
};

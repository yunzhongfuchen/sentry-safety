#pragma once

// sentry-safety 九类安全检测后处理：helmet / no_helmet / mask / no_mask /
// vest / no_vest / fire / smoke / cigarette。
// 与官方 yolov11 后处理逻辑完全一致，仅类别表与注册键不同，
// 因此模型文件需命名为 yolov11s_joint9.rbo。

#include "postprocess_registry.hpp"
#include "postprocess_types.hpp"

#include "glog/logging.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

// 是否保留正类（0 helmet / 2 mask / 4 vest）的输出。
// 默认关闭：只输出负类与单类，画面与回传都不含"已合规"的框。
inline bool keepPositiveClass()
{
    static const bool keep = []() {
        const char* v = std::getenv("CORERAIN_KEEP_POSITIVE");
        return v != nullptr && std::string(v) == "1";
    }();
    return keep;
}

class YoloV11Joint9Post : public YoloPostBase {
public:
    const char* name() const override { return "yolov11-joint9"; }

    bool parse(YoloPostprocessContext& ctx,
               std::vector<YolovxBoxOutput>& out_box,
               float confidence_threshold) override
    {
        out_box.clear();
        if (!ctx.mmz || !ctx.run_outputs || ctx.run_outputs->empty() ||
            (*ctx.run_outputs)[0].empty() || ctx.input_w <= 0 || ctx.input_h <= 0) {
            return false;
        }

        auto output = (*ctx.run_outputs)[0][0];
        const auto shape = output.Shape();
        if (shape.size() != 3 || shape[0] != 1 || shape[1] <= 4 || shape[2] <= 0) {
            LOG(ERROR) << "invalid yolov11-joint9 output shape";
            return false;
        }

        const int64_t num_boxes = shape[2];
        const int64_t num_classes = shape[1] - 4;
        size_t label_count = 0;
        const char* const* labels = classLabels(label_count);
        if (num_classes != static_cast<int64_t>(label_count)) {
            LOG(ERROR) << "unexpected yolov11-joint9 class count: " << num_classes
                       << ", expected=" << label_count;
            return false;
        }

        auto handle = output.DeviceMem();
        if (!ctx.mmz->DeviceMemMap(handle)) {
            LOG(ERROR) << "failed to map yolov11-joint9 output";
            return false;
        }

        const float* out_data = reinterpret_cast<const float*>(handle.vir_address);
        std::vector<Detection> candidates;
        candidates.reserve(static_cast<size_t>(num_boxes));

        for (int64_t box_idx = 0; box_idx < num_boxes; ++box_idx) {
            float max_score = 0.0f;
            int32_t max_class = -1;
            for (int64_t cls_idx = 0; cls_idx < num_classes; ++cls_idx) {
                const float score = out_data[(cls_idx + 4) * num_boxes + box_idx];
                if (score > max_score) {
                    max_score = score;
                    max_class = static_cast<int32_t>(cls_idx);
                }
            }
            if (max_score <= confidence_threshold || max_class < 0) {
                continue;
            }
            // 9 类里 0/2/4 是正类（戴了安全帽 / 戴了口罩 / 穿了反光背心），
            // 属于合规状态，不需要上报也不需要画框；默认只保留负类 1/3/5
            // 与单类 6/7/8。需要连正类一起看时置 CORERAIN_KEEP_POSITIVE=1。
            if (!keepPositiveClass() &&
                (max_class == 0 || max_class == 2 || max_class == 4)) {
                continue;
            }

            const float cx = out_data[0 * num_boxes + box_idx];
            const float cy = out_data[1 * num_boxes + box_idx];
            const float half_w = out_data[2 * num_boxes + box_idx] * 0.5f;
            const float half_h = out_data[3 * num_boxes + box_idx] * 0.5f;
            candidates.push_back({
                cx - half_w, cy - half_h, cx + half_w, cy + half_h,
                max_score, max_class
            });
        }
        ctx.mmz->DeviceMemUnmap(handle);

        std::sort(candidates.begin(), candidates.end(),
                  [](const Detection& a, const Detection& b) {
                      return a.score > b.score;
                  });

        std::vector<size_t> keep;
        keep.reserve(std::min(candidates.size(), static_cast<size_t>(kMaxDet)));
        std::vector<uint8_t> suppressed(candidates.size(), 0);
        const size_t max_nms_num = std::min(candidates.size(), kMaxNmsNum);

        for (size_t i = 0; i < max_nms_num; ++i) {
            if (suppressed[i]) {
                continue;
            }
            keep.push_back(i);
            if (keep.size() >= static_cast<size_t>(kMaxDet)) {
                break;
            }
            for (size_t j = i + 1; j < candidates.size(); ++j) {
                if (!suppressed[j] && iou(candidates[i], candidates[j]) > kIouThreshold) {
                    suppressed[j] = 1;
                }
            }
        }

        out_box.reserve(keep.size());
        for (size_t idx : keep) {
            const Detection& det = candidates[idx];
            const float x1 = clamp(det.x1, 0.0f, static_cast<float>(ctx.input_w));
            const float y1 = clamp(det.y1, 0.0f, static_cast<float>(ctx.input_h));
            const float x2 = clamp(det.x2, 0.0f, static_cast<float>(ctx.input_w));
            const float y2 = clamp(det.y2, 0.0f, static_cast<float>(ctx.input_h));
            if (x2 <= x1 || y2 <= y1) {
                continue;
            }
            // 预处理为 letterbox，坐标需先减去留边再归一化
            YoloPostHelper::pushNormBoxCtx(
                out_box, x1, y1, x2, y2, det.score, det.class_id,
                ctx, labels, label_count);
        }

        if (DebugLogControl::enabled()) {
            LOG_EVERY_N(INFO, 30) << "yolov11-joint9 shape=[" << shape[0] << ","
                                  << shape[1] << "," << shape[2] << "]"
                                  << " candidates=" << candidates.size()
                                  << " detections=" << out_box.size()
                                  << " conf=" << confidence_threshold;
            if (!out_box.empty()) {
                const auto& top = out_box.front();
                LOG_EVERY_N(INFO, 30) << "yolov11-joint9 top1 label=" << top.label
                                      << " confidence=" << top.confidence
                                      << " norm_xywh=[" << top.x << "," << top.y << ","
                                      << top.w << "," << top.h << "]";
            }
        }
        return true;
    }

private:
    struct Detection {
        float x1;
        float y1;
        float x2;
        float y2;
        float score;
        int32_t class_id;
    };

    static constexpr float kIouThreshold = 0.65f;
    static constexpr int64_t kMaxDet = 300;
    static constexpr size_t kMaxNmsNum = 30000;

    static float clamp(float value, float low, float high)
    {
        return std::min(std::max(value, low), high);
    }

    static float iou(const Detection& a, const Detection& b)
    {
        const float x1 = std::max(a.x1, b.x1);
        const float y1 = std::max(a.y1, b.y1);
        const float x2 = std::min(a.x2, b.x2);
        const float y2 = std::min(a.y2, b.y2);
        const float width = std::max(0.0f, x2 - x1 + 1.0f);
        const float height = std::max(0.0f, y2 - y1 + 1.0f);
        const float intersection = width * height;
        const float area_a = std::max(0.0f, a.x2 - a.x1 + 1.0f) *
                             std::max(0.0f, a.y2 - a.y1 + 1.0f);
        const float area_b = std::max(0.0f, b.x2 - b.x1 + 1.0f) *
                             std::max(0.0f, b.y2 - b.y1 + 1.0f);
        const float denominator = area_a + area_b - intersection;
        return denominator > 0.0f ? intersection / denominator : 0.0f;
    }

    // 顺序必须与模型训练时的 class_id 一致（yolo11s_joint9v3）
    static const char* const* classLabels(size_t& count)
    {
        static const char* kLabels[] = {
            "helmet", "no_helmet", "mask", "no_mask", "vest",
            "no_vest", "fire", "smoke", "cigarette"
        };
        count = sizeof(kLabels) / sizeof(kLabels[0]);
        return kLabels;
    }
};

REGISTER_YOLO_POST("yolov11s_joint9.rbo", YoloV11Joint9Post)

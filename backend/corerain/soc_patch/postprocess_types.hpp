#pragma once

#include "graph/Graph.h"
#include "mmz_helper.hpp"
#include "debug_log.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>

struct YoloPoseKeypoint {
    float x;
    float y;
    float confidence;
};

struct YolovxBoxOutput {
    float x;
    float y;
    float w;
    float h;
    float confidence;
    std::string label;
    std::vector<YoloPoseKeypoint> keypoints;
};

struct YoloPostprocessContext {
    MmzHelper* mmz = nullptr;
    const std::vector<std::vector<cr_rt::Tensor>>* run_outputs = nullptr;
    int input_w = 0;
    int input_h = 0;
    // 原始帧尺寸（letterbox 反算用）；为 0 表示按“直接拉伸”处理
    int src_w = 0;
    int src_h = 0;
};

class YoloPostHelper {
public:
    static float sigmoid(float x)
    {
        if (x >= 0.0f) {
            const float z = std::exp(-x);
            return 1.0f / (1.0f + z);
        }
        const float z = std::exp(x);
        return z / (1.0f + z);
    }

    static bool labelFromClassId(int32_t class_id,
                                 const char* const* labels,
                                 size_t label_count,
                                 std::string& label)
    {
        if (!labels || class_id < 0 || static_cast<size_t>(class_id) >= label_count) {
            return false;
        }
        label = labels[class_id];
        return true;
    }

    static void pushNormBox(std::vector<YolovxBoxOutput>& out_box,
                            float x1, float y1, float x2, float y2,
                            float score, int32_t class_id,
                            int w, int h,
                            const char* const* labels,
                            size_t label_count)
    {
        if (w <= 0 || h <= 0) {
            return;
        }
        std::string label;
        if (!labelFromClassId(class_id, labels, label_count, label)) {
            return;
        }
        out_box.push_back({
            x1 / static_cast<float>(w),
            y1 / static_cast<float>(h),
            (x2 - x1) / static_cast<float>(w),
            (y2 - y1) / static_cast<float>(h),
            score,
            std::move(label)
        });
    }

    // 与 letterbox 预处理配套：把模型输入坐标（含居中留边）映射回原始帧后再归一化。
    // ctx.src_w/src_h 为 0 时退化为按输入尺寸直接归一化（等价于拉伸缩放）。
    struct LetterboxMap {
        int norm_w = 0;
        int norm_h = 0;
        float pad_x = 0.0f;
        float pad_y = 0.0f;
    };

    static LetterboxMap makeLetterboxMap(const YoloPostprocessContext& ctx)
    {
        LetterboxMap m;
        m.norm_w = ctx.input_w;
        m.norm_h = ctx.input_h;
        if (ctx.input_w <= 0 || ctx.input_h <= 0) {
            return m;
        }
        if (ctx.src_w <= 0 || ctx.src_h <= 0) {
            return m;
        }
        const float s = std::min(static_cast<float>(ctx.input_w) / static_cast<float>(ctx.src_w),
                                 static_cast<float>(ctx.input_h) / static_cast<float>(ctx.src_h));
        int nw = static_cast<int>(static_cast<float>(ctx.src_w) * s) & ~1;
        int nh = static_cast<int>(static_cast<float>(ctx.src_h) * s) & ~1;
        if (nw < 2) nw = 2;
        if (nh < 2) nh = 2;
        if (nw > ctx.input_w) nw = ctx.input_w & ~1;
        if (nh > ctx.input_h) nh = ctx.input_h & ~1;
        m.norm_w = nw;
        m.norm_h = nh;
        m.pad_x = static_cast<float>((ctx.input_w - nw) / 2);
        m.pad_y = static_cast<float>((ctx.input_h - nh) / 2);
        return m;
    }

    static void pushNormBoxCtx(std::vector<YolovxBoxOutput>& out_box,
                               float x1, float y1, float x2, float y2,
                               float score, int32_t class_id,
                               const YoloPostprocessContext& ctx,
                               const char* const* labels,
                               size_t label_count)
    {
        const LetterboxMap m = makeLetterboxMap(ctx);
        if (m.norm_w <= 0 || m.norm_h <= 0) {
            return;
        }
        const float fw = static_cast<float>(m.norm_w);
        const float fh = static_cast<float>(m.norm_h);
        const float bx1 = std::min(std::max(x1 - m.pad_x, 0.0f), fw);
        const float by1 = std::min(std::max(y1 - m.pad_y, 0.0f), fh);
        const float bx2 = std::min(std::max(x2 - m.pad_x, 0.0f), fw);
        const float by2 = std::min(std::max(y2 - m.pad_y, 0.0f), fh);
        if (bx2 <= bx1 || by2 <= by1) {
            return;
        }
        pushNormBox(out_box, bx1, by1, bx2, by2, score, class_id,
                    m.norm_w, m.norm_h, labels, label_count);
    }
};

class YoloPostBase {
public:
    virtual ~YoloPostBase() = default;
    virtual const char* name() const = 0;
    virtual bool parse(YoloPostprocessContext& ctx,
                       std::vector<YolovxBoxOutput>& out_box,
                       float confidence_threshold) = 0;
};

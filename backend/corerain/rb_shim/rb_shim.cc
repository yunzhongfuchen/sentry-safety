/*
 * rb_shim.cc — 把 RBStreamer 的 C++ Pipeline 包成纯 C ABI，供 Python ctypes 调用。
 *
 * 图结构约定（由 backend/corerain/graph_builder.py 生成）：
 *   memoryinput("input") -> preprocess -> inference -> memoryoutput("output")
 * 推入的数据为 HWC uint8 RGB，前处理（归一化 / 转置 / 扩维）在图内完成。
 */
#include "sentr_rb.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "error_code.h"
#include "pipeline.h"
#include "tensor.h"

using namespace pepper;
using namespace pepper::pipeline;

namespace {
constexpr const char* kInputNode = "input";
constexpr const char* kOutputNode = "output";
constexpr const char* kVersion = "sentr_rb 0.1.0";

const char* err_name(ErrorCode code) {
    switch (code) {
        case ErrorCode::SUCCESS: return "SUCCESS";
        case ErrorCode::LOAD_GRAPH_JSON_FILE_PATH_ERROR: return "LOAD_GRAPH_JSON_FILE_PATH_ERROR";
        case ErrorCode::LOAD_GRAPH_CREATE_NODE_ERROR: return "LOAD_GRAPH_CREATE_NODE_ERROR";
        case ErrorCode::LOAD_GRAPH_NODE_INIT_ERROR: return "LOAD_GRAPH_NODE_INIT_ERROR";
        case ErrorCode::LOAD_GRAPH_DEVICE_ID_ERROR: return "LOAD_GRAPH_DEVICE_ID_ERROR";
        case ErrorCode::START_GRAPH_GRAPH_ID_ERROR: return "START_GRAPH_GRAPH_ID_ERROR";
        case ErrorCode::PUSH_DATA_NODE_NAME_ERROR: return "PUSH_DATA_NODE_NAME_ERROR";
        case ErrorCode::PUSH_DATA_DATA_IS_EMPTY: return "PUSH_DATA_DATA_IS_EMPTY";
        case ErrorCode::POP_DATA_NODE_NAME_ERROR: return "POP_DATA_NODE_NAME_ERROR";
        case ErrorCode::POP_DATA_NODE_POP_DATA_TIMEOUT: return "POP_DATA_NODE_POP_DATA_TIMEOUT";
        default: return "ERROR";
    }
}
}  // namespace

struct sentr_rb_ctx {
    Pipeline* pipeline = nullptr;
    uint64_t graph_id = 0;
    std::mutex mu;
    // 保存 pop 出来的 tensor，保证 data 指针在下次 infer 前一直有效
    std::vector<std::shared_ptr<Tensor>> held;
    char err[512];
};

static void set_err(sentr_rb_ctx* ctx, const char* stage, ErrorCode code) {
    if (!ctx) return;
    snprintf(ctx->err, sizeof(ctx->err), "%s failed: %s (%d)", stage, err_name(code),
             static_cast<int>(code));
}

sentr_rb_ctx* sentr_rb_open(const char* json_path, int* err_code) {
    if (!json_path) {
        if (err_code) *err_code = static_cast<int>(ErrorCode::LOAD_GRAPH_JSON_FILE_PATH_ERROR);
        return nullptr;
    }

    auto* ctx = new sentr_rb_ctx();
    ctx->pipeline = new Pipeline();

    uint64_t graph_id = 0;
    ErrorCode rc = ctx->pipeline->LoadGraphFromJSONFile(std::string(json_path), graph_id);
    if (rc != ErrorCode::SUCCESS) {
        set_err(ctx, "LoadGraphFromJSONFile", rc);
        if (err_code) *err_code = static_cast<int>(rc);
        delete ctx->pipeline;
        delete ctx;
        return nullptr;
    }
    ctx->graph_id = graph_id;

    rc = ctx->pipeline->Start(graph_id);
    if (rc != ErrorCode::SUCCESS) {
        set_err(ctx, "Start", rc);
        if (err_code) *err_code = static_cast<int>(rc);
        ctx->pipeline->RemoveGraph(graph_id);
        delete ctx->pipeline;
        delete ctx;
        return nullptr;
    }

    if (err_code) *err_code = static_cast<int>(ErrorCode::SUCCESS);
    return ctx;
}

int sentr_rb_infer(sentr_rb_ctx* ctx,
                   const unsigned char* data, int height, int width, int channels,
                   sentr_rb_tensor* out, int max_out) {
    if (!ctx || !ctx->pipeline) return -static_cast<int>(ErrorCode::UNKNOWN_ERROR);
    if (!data || height <= 0 || width <= 0 || channels <= 0) {
        return -static_cast<int>(ErrorCode::PUSH_DATA_DATA_IS_EMPTY);
    }

    std::lock_guard<std::mutex> lock(ctx->mu);

    auto in_tensor = CreateTensor(const_cast<unsigned char*>(data), DataType::Uint8,
                                  {static_cast<int64_t>(height), static_cast<int64_t>(width),
                                   static_cast<int64_t>(channels)});

    ErrorCode rc = ctx->pipeline->PushDataToInputMemoryNode(ctx->graph_id, kInputNode, in_tensor);
    if (rc != ErrorCode::SUCCESS) {
        set_err(ctx, "PushDataToInputMemoryNode", rc);
        return -static_cast<int>(rc);
    }

    std::vector<std::shared_ptr<Tensor>> outs;
    rc = ctx->pipeline->PopDataFromOutputMemoryNode(ctx->graph_id, kOutputNode, outs);
    if (rc != ErrorCode::SUCCESS) {
        set_err(ctx, "PopDataFromOutputMemoryNode", rc);
        return -static_cast<int>(rc);
    }

    ctx->held = outs;  // 延长生命周期，保证 out[].data 可用

    int n = static_cast<int>(outs.size());
    int cap = (n < max_out) ? n : max_out;
    for (int i = 0; i < cap; ++i) {
        Tensor* t = outs[i].get();
        sentr_rb_tensor& dst = out[i];
        memset(&dst, 0, sizeof(dst));
        dst.data = t->GetData();
        dst.dtype = static_cast<int>(t->GetDataType());
        dst.nbytes = t->CalculateBytes();
        const std::vector<int64_t>& shape = t->GetShape();
        int nd = static_cast<int>(shape.size());
        if (nd > SENTR_RB_MAX_DIM) nd = SENTR_RB_MAX_DIM;
        dst.ndim = nd;
        for (int d = 0; d < nd; ++d) dst.shape[d] = static_cast<long long>(shape[d]);
    }
    return cap;
}

void sentr_rb_close(sentr_rb_ctx* ctx) {
    if (!ctx) return;
    if (ctx->pipeline) {
        ctx->pipeline->Stop(ctx->graph_id);
        ctx->pipeline->RemoveGraph(ctx->graph_id);
        delete ctx->pipeline;
    }
    delete ctx;
}

const char* sentr_rb_last_error(sentr_rb_ctx* ctx) {
    return ctx ? ctx->err : "null context";
}

const char* sentr_rb_version(void) { return kVersion; }

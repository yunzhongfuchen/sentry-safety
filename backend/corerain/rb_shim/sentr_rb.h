/*
 * sentr_rb.h — 鲲云 N460H 推理桥接的纯 C 接口
 *
 * RBStreamer SDK（libpipeline_host.so）只提供 C++ 接口（std::shared_ptr /
 * std::vector / std::string），Python 的 ctypes 无法直接调用，因此这里包一层
 * 纯 C ABI。约定：
 *   - 入参内存由调用方（Python）持有，桥接层不拷贝、不释放；
 *   - sentr_rb_infer 返回的 tensor 指针指向内部缓冲，有效期到下一次 infer 调用。
 */
#ifndef SENTR_RB_H
#define SENTR_RB_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SENTR_RB_MAX_TENSOR 8
#define SENTR_RB_MAX_DIM 8

typedef struct sentr_rb_ctx sentr_rb_ctx;

typedef struct {
    const void* data;              /* 张量数据首地址 */
    int dtype;                     /* pepper::DataType 枚举值 */
    int ndim;                      /* 维度个数 */
    long long shape[SENTR_RB_MAX_DIM];
    size_t nbytes;                 /* 字节数 */
} sentr_rb_tensor;

/* 加载 json 配置并启动 graph；失败返回 NULL，err_code 为 ErrorCode 枚举值 */
sentr_rb_ctx* sentr_rb_open(const char* json_path, int* err_code);

/* 推一帧（HWC uint8）到输入节点，取回输出节点的所有张量
 * 返回实际张量个数（>=0），负数为 -ErrorCode */
int sentr_rb_infer(sentr_rb_ctx* ctx,
                   const unsigned char* data, int height, int width, int channels,
                   sentr_rb_tensor* out, int max_out);

/* 停止并卸载 graph，释放上下文 */
void sentr_rb_close(sentr_rb_ctx* ctx);

/* 最近一次错误信息（静态字符串，不需要释放） */
const char* sentr_rb_last_error(sentr_rb_ctx* ctx);

/* 版本，便于 Python 侧确认加载的是哪个 .so */
const char* sentr_rb_version(void);

#ifdef __cplusplus
}
#endif

#endif /* SENTR_RB_H */

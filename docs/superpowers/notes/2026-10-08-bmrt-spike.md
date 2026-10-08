# Plan 2 · Task 0 现场验证记录（2026-10-08）

结论：**节点侧 TPU 运行时可用，且文件下发链路可用**。Plan 2 的 D1（ctypes 直连 libbmrt，不用 sophon-sail）成立，
不需要走 sail 源码构建备选。

## 1. 文件下发 / 远端执行（bmsec）

`bmsec` 是 bash 脚本 + 命令表（`/opt/sophon/bmsec/configs/9_comInfo.sh`）。`--help` 不可用，实测可用命令：

| 用途 | 命令 |
|---|---|
| 上传文件 | `bmsec pf <id> <localFile> <remoteFile>`（别名 `pushFile`，内部 `rsync -avP` 走 ssh，密码取自 bmsec 配置） |
| 下载文件 | `bmsec df <id> <remoteFile> <localFile>` |
| 远端执行 | `bmsec run <id> '<cmd>'`（**注意**：不要用 `bmsec run <id> <cmd>` 传多个参数） |
| 交互 shell | `bmsec ssh <id>`；也可 `echo '<cmds>' \| bmsec ssh <id>` |

实测：`bmsec pf 1 <bmodel> /tmp/x.bmodel` → 2.7MB，182MB/s；`bmsec run 1 'ls -la /tmp/x.bmodel'` 正常返回。

注意事项（踩过的坑）：
- **远端脚本要先写到主机再 `bmsec pf` 推过去**，再 `bmsec run <id> 'bash /tmp/x.sh'`；
  直接 `bmsec run 1 'bash /tmp/x.sh'` 会在**主机**上找 `/tmp/x.sh`（`bmsec run` 的 cmd 在主机侧先被解析一次）。
- 多行/含引号的远端命令用「主机写脚本 → pf 推送 → run 执行」最稳。
- `bmsec` 无参数进入交互模式会**挂住**（非交互管道下要避免 `bmsec`/`bmsec ssh` 裸跑）。
- `bmsec ssh <id>` 会打印一大段 motd + overlay 挂载信息（overlay rootfs：`lowerdir=/media/root-ro`(ro)、
  `upperdir=/media/root-rw`），解析输出时要过滤。

## 2. 节点 TPU 运行时验证（探针 bmodel）

探针：主机 `~/opt/tpuc_test/tiny_f32.bmodel`（2.7MB，tpu-mlir 自带小模型）。
执行：`/opt/sophon/libsophon-current/bin/bmrt_test --bmodel /tmp/tiny_f32.bmodel`

关键输出：
```
[BMRT][load_bmodel:1730] INFO:Bmodel loaded, version 2.2+v1.7-20240419
[BMRT][load_bmodel:1731] INFO:BM Runtime: libbmrt_version:1.0.0, branch:sophon-23.09-lts, commit:b8777f45, compiled on 20250525-14:55:58
[BMRT][show_net_info] NetName: tiny, Index=0, CoreNum=1
    Input 0)  'input'          shape=[1 3 32 32] dtype=FLOAT32 scale=1 zero_point=0
    Output 0) 'output_Gemm'    shape=[1 4]       dtype=FLOAT32 scale=1 zero_point=0
net[tiny] stage[0], launch total time is 120 us (npu 29 us, cpu 91 us)
```
⇒ BM1684X 设备节点、驱动、`libbmrt`(0.5.1 / libbmrt 1.0.0) 全部工作；bmodel 可加载、可推理、可取输出。
（`libbmrt_test` 还会打印 `Not able to open libcustomcpuop.so` → 该提示为常态，不影响；`usercpu.so` 能正常 init。）

## 3. 供 Plan 2 Task 1 使用的 bmrt API 事实（读节点头文件所得）

头文件：`/opt/sophon/libsophon-current/include/{bmlib_runtime.h,bmdef.h,bmruntime_interface.h}`

```c
bm_status_t bm_dev_request(bm_handle_t *handle, int devid);   // bm_handle_t = void*
void        bm_dev_free(bm_handle_t handle);

void* bmrt_create(bm_handle_t bm_handle);
void  bmrt_destroy(void* p_bmrt);
bool  bmrt_load_bmodel(void* p_bmrt, const char* bmodel_path);
bool  bmrt_load_bmodel_data(void* p_bmrt, const void* data, size_t size);
int   bmrt_get_network_number(void* p_bmrt);
void  bmrt_get_network_names(void* p_bmrt, const char*** network_names);
const bm_net_info_t* bmrt_get_network_info(void* p_bmrt, const char* net_name);

// 最省事的推理入口：CPU 侧给数据，输出显存由 API 分配
bool bmrt_launch_data(void* p_bmrt, const char* net_name,
                      void* const input_datas[], const bm_shape_t input_shapes[], int input_num,
                      void* output_datas[], bm_shape_t output_shapes[], int output_num, bool user_mem);
bool bmrt_launch_tensor_ex(void* p_bmrt, const char* net_name,
                           const bm_tensor_t input_tensors[], int input_num,
                           bm_tensor_t output_tensors[], int output_num, bool user_mem, bool user_stmode);

bm_status_t bm_memcpy_s2d(bm_handle_t h, bm_device_mem_t dst, void* src);
bm_status_t bm_memcpy_d2s(bm_handle_t h, void* dst, bm_device_mem_t src);
```

结构（ctypes 布局）：

```c
#define BM_MAX_DIMS_NUM 8
typedef enum { BM_FLOAT32=0, BM_FLOAT16=1, BM_INT8=2, BM_UINT8=3, BM_INT16=4,
               BM_UINT16=5, BM_INT32=6, BM_UINT32=7, BM_BFLOAT16=8, BM_INT4=9, BM_UINT4=10 } bm_data_type_t;

typedef struct bm_shape_s { int num_dims; int dims[BM_MAX_DIMS_NUM]; } bm_shape_t;
typedef struct bm_tensor_s { bm_data_type_t dtype; bm_shape_t shape; bm_device_mem_t device_mem; bm_store_mode_t st_mode; } bm_tensor_t;

typedef struct bm_net_info_s {
  const char* name; bool is_dynamic; int input_num; char const** input_names;
  bm_data_type_t* input_dtypes; float* input_scales; int output_num; char const** output_names;
  bm_data_type_t* output_dtypes; float* output_scales; int stage_num; bm_stage_info_t* stages;
  size_t* max_input_bytes; size_t* max_output_bytes; int* input_zero_point; int* output_zero_point;
  int* input_loc_devices; int* output_loc_devices; int core_num; int32_t addr_mode;
} bm_net_info_t;

typedef struct bm_stage_info_s { bm_shape_t* input_shapes; bm_shape_t* output_shapes;
                                 bm_device_mem_t* input_mems; bm_device_mem_t* output_mems;
                                 int input_num; int output_num; } bm_stage_info_t;
```

要点（Task 1 实现时必须验证）：
- `bmrt_launch_data(..., user_mem=false)` 时，`output_datas[i]` 回填的是**设备地址**（不是主机指针），
  需要自己包成 `bm_device_mem_t{offset=addr, size=bytesize}` 再 `bm_memcpy_d2s`；`bytesize` 由
  `bmrt_shape_count(shape) * bmrt_data_type_size(dtype)` 得到（也可用 `net_info->max_output_bytes[i]`）。
- `bm_shape_t` 固定 8 维数组（不足补 0），`num_dims` 必须与 bmodel 的维度数一致。
- 量化模型（INT8/UINT8 输入）需要按 `input_scales`/`input_zero_point` 做量化（`uint8` 图像输入通常
  scale ≈ 1/255 或 0.0039...，以 `net_info->input_scales[0]` 实测为准）——Plan 3 精度门会校验。
- `bmrt_launch_tensor_ex` 的 `user_mem/user_stmode` 语义见头文件注释；static bmodel 两者可传 false。

## 4. 尚未验证（Plan 2 Task 1 的第一件事）

- Python ctypes 粘合层能否正确跑通（结构体布局、设备地址包装、d2s 拷贝）。
- 用真实 YOLO bmodel（Plan 3 Task 2 产出或 sophon-demo 预编译件）的输入/输出形状与后处理。

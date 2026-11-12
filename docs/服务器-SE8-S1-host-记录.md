# 服务器记录：SE8-S1-host（算能 SE8 算力主机 / 开发机）

> 记录时间：2026-10-08（Asia/Shanghai），Codex 现场排查
> 更新说明：本机管理地址已由 `192.168.4.116` 变更为 `192.168.0.111`。经 SN/机型核对为**同一台机器**（`HMXTW40BFJIAH0001`），故本文件取代 `服务器-192.168.4.116-记录.md`。
> 定位：sentry-safety 的目标部署机 —— 主服务（FastAPI/Web/存储/告警/VLM 队列）跑在本机 x86 侧，3 个 BM1684X 板卡作为推理 worker。
> 本文件含登录口令，请勿提交到公开仓库。

---

## 1. 基本信息

| 项目 | 值 |
|------|----|
| IP | `192.168.0.111/24`（网口 `enp4s0f1`） |
| 主机名 | `SE8-S1-host` |
| 机型 / SN | `M24-HG3000-SN01` / `HMXTW40BFJIAH0001` |
| 系统 | Ubuntu 22.04.5 LTS，内核 `6.8.0-40-generic`，x86_64 |
| CPU / 内存 | 海光 Hygon C86-3G（OPN:3350），16 核 / 62 GiB（Swap 2 GiB） |
| 磁盘 | Kingston NVMe 1.8 TB（`/` 已用约 22 G，剩余 1.7 T） |
| 加速卡 | 主机本体无独立加速卡（无 NVIDIA / 无 Sophon 卡） |
| Python | 系统 `python3.10.12`（原先无 pip，已装 `python3-pip` / `python3-venv`） |
| Docker | `28.1.1` 已装，无镜像、无容器 |

## 2. 登录与运维入口

    ssh se8@192.168.0.111          # 密码：Se8_2025（敏感信息）

- `se8` 在 `sudo` 组且免密 sudo（`sudo -n` 直接通过）。
- 进子节点：`sudo bmsec ssh <1|2|3>`，子节点账号 `linaro/linaro`。

## 3. 三个 BM1684X 算力节点

`sudo bmsec getbi`（2026-10-08 实测）：

| ID | 主机名 | 管理 IP | 芯片 | SDK | 温度(C/B) | 状态 |
|----|--------|---------|------|-----|-----------|------|
| 1 | `AH0001-1` | `172.16.140.11` | BM1684X | v23.09 LTS-SP4 | 38/38 | ACTIVE |
| 2 | `AH0001-2` | `172.16.140.12` | BM1684X | v23.09 LTS-SP4 | 48/48 | ACTIVE |
| 3 | `AH0001-3` | `172.16.140.13` | BM1684X | v23.09 LTS-SP4 | 54/52 | ACTIVE |

- 节点 OS：Ubuntu 20.04 aarch64，Python 3.8.2，内存约 6 GiB。
- 节点侧运行时：`libsophon-0.5.1`、`sophon-ffmpeg_0.12.0`、`sophon-opencv_0.12.0`。
- **节点未安装 `sophon-sail`**（`import sophon.sail` 失败）。
  > 更新（2026-10-08）：worker **不需要** `sophon-sail`——用 ctypes 直连系统自带的 `libbmrt`，见 `docs/superpowers/notes/2026-10-08-bmrt-spike.md`。
- 节点上无 Docker 容器、未部署业务应用。

## 4. 网络拓扑

| 网口 | 用途 | 地址 | 状态 |
|------|------|------|------|
| `enp4s0f1` | 管理/LAN | `192.168.0.111/24` | UP |
| `enp4s0f0` | WAN | netplan 配 dhcp4 | DOWN，无地址 |
| `enp2s0f0` | 板1 LAN | `172.16.140.200/24` | UP，netplan 已永久生效 |
| `enp2s0f1` | 板2 LAN | `172.16.150.200/24` | DOWN（无链路） |
| `enp2s0f2` | 板3 LAN | `172.16.160.200/24` | DOWN（无链路） |

> 早前 `bmsec` 报 `cannot get ip to core` 的根因（172.16 网段地址未生效）已不复现：`/etc/netplan/01-network-manager-all.yaml` 中 `enp2s0f0` 的静态地址已应用，三个板卡均可在 `172.16.140.x` 上访问。
> `enp2s0f1/f2` 仍无链路，但板 2/3 照样可达，接线方式待确认。

## 5. 温度 / 散热现状

- 2026-10-08 实测三节点 38/48/54 ℃，CPU/TPU 占用约 0%。
- 早前记录的 50/79/89 ℃ 异常**未复现**，说明风扇异响不是稳定的结构性问题，可能与当时的负载或风扇档位有关。
- 本机 systemd 有 `fan_speed_ctrl` 服务；排查可看 `journalctl -u fan_speed_ctrl` 与 `/root/se_ctrl/sectr.sh`（风扇 1 自动 / 风扇 2 手动）。

## 6. 模型转换环境（本次新增，tpu-mlir）

目标：`.pt → ONNX → bmodel` 的转换在开发机（本机）完成。

- 官方推荐方式即 `pip install tpu_mlir`，前置条件 **Python 3.10 + Ubuntu 22.04**，本机正好满足，无需 Docker。
- 已安装：

| 项目 | 值 |
|------|----|
| venv | `/home/se8/opt/tpuc` |
| 版本 | `tpu_mlir 1.7`（SDK v23.09 LTS 一代对应版本） |
| 额外依赖 | `tpu_mlir[onnx]`（onnx 1.14 / onnxruntime 1.15.1 / onnxsim）+ `flatbuffers` |
| 安装源 | `https://pypi.tuna.tsinghua.edu.cn/simple` |
| 自检产物 | `/home/se8/opt/tpuc_test/tiny_f32.bmodel`（小模型 F32 编译 + cmodel 精度比对 PASSED） |

安装与使用：

    sudo apt-get install -y python3-pip python3-venv
    python3 -m venv /home/se8/opt/tpuc
    source /home/se8/opt/tpuc/bin/activate          # 必须 activate
    pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "tpu_mlir[onnx]==1.7" flatbuffers

注意事项：

1. 运行 `model_transform.py` / `model_deploy.py` 前**必须 `source .../activate`**，否则工具内部起的子进程会落到系统 python3，报 `No module named 'numpy'`。
2. `model_deploy.py --chip` 支持 `bm1684x`；不给 `--quantize` 出 F32，`INT8` 必须配 `--calibration_table`。
3. 本机 16 核 / 62 G，编译不是瓶颈：F32/F16 分钟级，INT8 校准耗时取决于图片数量。

## 7. 网络可达性（本机视角，2026-10-08 实测）

| 目标 | 结果 |
|------|------|
| apt（`cn.archive.ubuntu.com` / `security.ubuntu.com`） | 可用 |
| PyPI 清华镜像 / 阿里 / npmmirror | 可用（200） |
| `developer.sophgo.com`（算能官网） | 可用（200） |
| Docker Hub `registry-1.docker.io` | 超时 |
| GitHub `github.com` | 超时 |
| Docker 镜像站 `docker.m.daocloud.io` | 可用（已实测 `docker pull` 成功） |

> 结论：pip 装 tpu-mlir 即可；若将来要用 `sophgo/tpuc_dev` 镜像，需带镜像站前缀拉取。

## 8. 待办

- [x] ~~节点补装 `sophon-sail`~~ → **不需要**：worker 用 ctypes 直连 `libbmrt`（2026-10-08 已实施并真机验证）。
- [ ] 确认 `enp2s0f1 / enp2s0f2` 是否需要接线。
- [x] 先转一个烟雾/火焰 bmodel 联调，通过后再批量转其余权重（2026-10-08：f16 bmodel 精度门 PASSED）。
- [ ] 本记录含口令：如需入库请先脱敏或加入 `.gitignore`。

## 9. 常用命令

    # 节点状态 / 进入节点
    sudo bmsec getbi
    sudo bmsec ssh 1
    sudo bmsec run 1 "hostname; uname -a"

    # 转换工具链
    source /home/se8/opt/tpuc/bin/activate
    model_transform.py --model_name X --model_def X.onnx --input_shapes [[1,3,640,640]] --mlir X.mlir
    run_calibration.py X.mlir --dataset <img_dir> --input_num 100 -o X_cali_table
    model_deploy.py --mlir X.mlir --chip bm1684x --quantize INT8 --calibration_table X_cali_table --model X_int8.bmodel

    # 网络
    ip -4 -brief addr show
    sudo cat /etc/netplan/01-network-manager-all.yaml

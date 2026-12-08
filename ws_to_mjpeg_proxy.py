#!/usr/bin/env python3
"""
自贡川南新材料化工园区智能化管控平台 (8899) 视频流代理服务

功能特点：
1. 【方式 A - 轻量配置 Token 模式】：
   - 默认使用预设/环境变量/配置文件中的平台 userToken（有效期 7 天）
   - 支持通过 API 在线动态更新 Token (POST /api/token)，无需重启服务
2. 【全协议流代理】：
   - HTTP MJPEG 流 (GET /live/{stream_id}?stream_type=0 或 GET /mjpeg/{stream_id})：专供 OpenCV、浏览器 <img>、AI 推理
   - 单帧即时快照 (GET /snapshot/{stream_id})：直接获取当前最新 JPEG 帧，供 VLM / 大模型识图
   - WebSocket fmp4 转发 (WS /ws/live/{stream_id})：供前端播放器 (如 Jessibuca) 透明播放
3. 【摄像头资产与固定映射管理】：
   - 自动支持通过 resource_id (如 2072512844120240129) 或 camera_code (如 212f2cc6845ed3bb36fca7991be54562) 取流
   - 提供 GET /api/cameras 接口分页、搜索、状态筛选所有 723 个摄像头
   - 提供 POST /api/cameras/sync 一键同步并离线缓存摄像头资产列表

运行：
    python ws_to_mjpeg_proxy.py --port 9000
"""
import argparse
import asyncio
import io
import json
import logging
import os
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

import httpx
import websockets
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("VideoProxy")

app = FastAPI(title="Zigong Video Platform Proxy", version="2.0.0")

# 允许跨域
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== 默认平台配置 ====================
DEFAULT_PLATFORM_BASE = "https://video.zigong.hgyq365.cn:8899"
PLATFORM_BASE_URL = os.environ.get("STREAM_PROXY_BASE_URL", DEFAULT_PLATFORM_BASE)

# 默认最新获取到的 Token（7天有效）
DEFAULT_TOKEN = (
    "eyJhbGciOiJIUzUxMiIsInppcCI6IkRFRiJ9."
    "eNoUzk1rAjEUheH_EmZZ6k1mMvemO0HQFkaLIFo3kq8ZRttEkk5LK_3vjcv3LB7OjU3Zp6A_PHtiPzoMaQr9xB7YVef8HZMrcyV0xaHiw9CB2b6-ueOODqI9z5e4eJwus82YBHb9Jsb2ujdK4Hb1stx_reXvbCxSiu8-F2a-6J7XpT_jxYfS2ec8xnDyxsuaakeNshyBSwE1YkvOek3KwIkjIQoCQCBVgBCDvd8F4qqWjWhRaY5OWKmso77hvVDQKMP-_gEAAP__."
    "Vw6sIlt-CfJonovYcbBzwCJ49l6v6TaFD4BPni3lgBgOXxGXcRyDO1WoxzjIbplqYBChgeOFbRf-mDlg9WxWSw"
)

AUTHORIZATION = os.environ.get("STREAM_PROXY_AUTH", DEFAULT_TOKEN)
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_streams.json")
# ====================================================


class TokenManager:
    """管理平台登录 Token，支持在线动态修改。"""

    def __init__(self, initial_token: str):
        self._token = initial_token
        self._lock = threading.Lock()
        self._update_time = time.time()

    def get_token(self) -> str:
        with self._lock:
            return self._token

    def set_token(self, new_token: str):
        with self._lock:
            self._token = new_token.strip()
            self._update_time = time.time()
            logger.info(f"Token 已更新: {self._token[:30]}...")

    def get_status(self) -> dict:
        with self._lock:
            return {
                "token_set": bool(self._token),
                "token_prefix": self._token[:25] + "..." if self._token else "",
                "last_updated": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self._update_time)),
            }


_TOKEN_MANAGER = TokenManager(AUTHORIZATION)
_HTTP_CLIENT = httpx.Client(timeout=15.0, verify=False)


def _find_ffmpeg() -> str:
    """定位 ffmpeg 可执行文件。"""
    env = os.environ.get("STREAM_PROXY_FFMPEG")
    if env and os.path.exists(env):
        return env
    if getattr(sys, "_MEIPASS", None):
        bundled = os.path.join(sys._MEIPASS, "ffmpeg.exe")
        if os.path.exists(bundled):
            return bundled
    return "ffmpeg"


FFMPEG_EXE = _find_ffmpeg()


def _platform_headers() -> Dict[str, str]:
    return {
        "Authorization": _TOKEN_MANAGER.get_token(),
        "Accept": "application/json, text/plain, */*",
        "Referer": f"{PLATFORM_BASE_URL}/video-assets/index",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    }


# ==================== 摄像头索引与缓存 ====================
class CameraRegistry:
    """摄像头元数据与编码索引。"""

    def __init__(self):
        self.cameras: List[dict] = []
        self.code_to_resource_id: Dict[str, str] = {}
        self.resource_id_to_cam: Dict[str, dict] = {}
        self._lock = threading.Lock()
        self._load_local_cache()

    def _load_local_cache(self):
        if os.path.exists(CACHE_FILE):
            try:
                with open(CACHE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.update_cameras(data.get("cameras", []))
                    logger.info(f"从本地缓存加载了 {len(self.cameras)} 个摄像头")
            except Exception as e:
                logger.warning(f"读取本地摄像头缓存失败: {e}")

    def update_cameras(self, cam_list: List[dict]):
        with self._lock:
            self.cameras = cam_list
            self.code_to_resource_id.clear()
            self.resource_id_to_cam.clear()
            for c in cam_list:
                rid = str(c.get("resource_id") or c.get("id") or "")
                code = str(c.get("camera_code") or c.get("cameraIndexCode") or "")
                if rid:
                    self.resource_id_to_cam[rid] = c
                if code and rid:
                    self.code_to_resource_id[code] = rid

    def resolve_resource_id(self, stream_id: str) -> str:
        """如果传入的是 camera_code，则转换成 resource_id。"""
        with self._lock:
            if stream_id in self.code_to_resource_id:
                return self.code_to_resource_id[stream_id]
            return stream_id


_CAMERA_REGISTRY = CameraRegistry()


def _get_platform_ws_url(resource_id: str, stream_type: int = 0) -> str:
    """调用平台 preview 接口，拿到最新带 nonce 的 WebSocket fmp4 流地址。"""
    real_resource_id = _CAMERA_REGISTRY.resolve_resource_id(resource_id)
    url = f"{PLATFORM_BASE_URL}/basicApi/resource/manager/v1/preview/{real_resource_id}/{stream_type}/fmp4"
    resp = _HTTP_CLIENT.get(url, headers=_platform_headers())
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") not in (0, "0"):
        msg = data.get("message") or data.get("msg") or str(data)
        if "401" in str(data.get("code")) or "认证" in msg or "Token" in msg:
            raise HTTPException(status_code=401, detail=f"平台 Token 已失效，请通过 POST /api/token 更新 Token ({msg})")
        raise HTTPException(status_code=502, detail=f"平台 preview 接口错误: {msg}")

    ws_url = data.get("data")
    if not ws_url:
        raise HTTPException(status_code=502, detail="平台未返回有效流地址")
    return ws_url


# ==================== MJPEG 视频流解码会话 ====================
class StreamSession:
    """一路 WebSocket 流的接收、ffmpeg 解码、MJPEG 广播会话。"""

    def __init__(self, resource_id: str, stream_type: int = 0):
        self.resource_id = resource_id
        self.stream_type = stream_type
        self.running = False
        self.clients: list[asyncio.Queue] = []
        self.clients_lock = threading.Lock()
        self.latest_jpeg: Optional[bytes] = None
        self.latest_seq = 0
        self.last_frame_time = 0.0
        self.last_client_active_time = time.time()
        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()

    def start(self):
        if self.running:
            return
        self.running = True
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        logger.info(f"启动 MJPEG 解码会话: resource_id={self.resource_id} stream_type={self.stream_type}")

    def stop(self):
        self.running = False
        self.stop_event.set()
        logger.info(f"停止 MJPEG 解码会话: {self.resource_id}")

    def _run(self):
        while self.running and not self.stop_event.is_set():
            try:
                # 检查是否长时间无客户端订阅（超过 60 秒无客户端则释放）
                with self.clients_lock:
                    has_clients = len(self.clients) > 0
                if not has_clients and (time.time() - self.last_client_active_time > 60):
                    logger.info(f"会话 {self.resource_id} 超时无订阅者，自动休眠退出")
                    break

                ws_url = _get_platform_ws_url(self.resource_id, self.stream_type)
                logger.info(f"建立上游 WS 流: {ws_url[:90]}...")
                self._receive_and_decode(ws_url)
            except Exception as e:
                logger.error(f"流解码会话异常 ({self.resource_id}): {e}")
                time.sleep(2)
        self.running = False

    def _receive_and_decode(self, ws_url: str):
        ffmpeg_cmd = [
            FFMPEG_EXE,
            "-hide_banner",
            "-loglevel", "error",
            "-f", "mp4",
            "-i", "pipe:0",
            "-vf", "fps=5",
            "-q:v", "5",
            "-f", "image2pipe",
            "-vcodec", "mjpeg",
            "pipe:1",
        ]
        proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        reader_thread = threading.Thread(target=self._read_ffmpeg_output, args=(proc,), daemon=True)
        reader_thread.start()

        async def ws_to_ffmpeg():
            try:
                async with websockets.connect(
                    ws_url,
                    open_timeout=10,
                    close_timeout=5,
                    ping_interval=None,
                    ssl=True,
                ) as ws:
                    async for chunk in ws:
                        if self.stop_event.is_set() or not self.running:
                            break
                        if isinstance(chunk, bytes):
                            try:
                                proc.stdin.write(chunk)
                                proc.stdin.flush()
                            except (BrokenPipeError, OSError):
                                break
            except Exception as e:
                logger.error(f"上游 WebSocket 连接断开 ({self.resource_id}): {e}")
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(ws_to_ffmpeg())
        finally:
            loop.close()

        reader_thread.join(timeout=5)
        try:
            proc.kill()
        except Exception:
            pass

    def _read_ffmpeg_output(self, proc: subprocess.Popen):
        buffer = b""
        while self.running and not self.stop_event.is_set():
            try:
                chunk = proc.stdout.read(65536)
            except Exception:
                break
            if not chunk:
                break
            buffer += chunk

            while True:
                start = buffer.find(b"\xff\xd8")
                if start == -1:
                    break
                end = buffer.find(b"\xff\xd9", start + 2)
                if end == -1:
                    break
                jpeg = buffer[start : end + 2]
                buffer = buffer[end + 2 :]
                self._broadcast_frame(jpeg)

    def _broadcast_frame(self, jpeg: bytes):
        with self.clients_lock:
            self.latest_jpeg = jpeg
            self.latest_seq += 1
            self.last_frame_time = time.time()
            for q in self.clients:
                try:
                    q.put_nowait((self.latest_seq, jpeg))
                except asyncio.QueueFull:
                    pass

    def register_client(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=10)
        with self.clients_lock:
            self.clients.append(q)
            self.last_client_active_time = time.time()
        return q

    def unregister_client(self, q: asyncio.Queue):
        with self.clients_lock:
            if q in self.clients:
                self.clients.remove(q)
            self.last_client_active_time = time.time()


_sessions: Dict[str, StreamSession] = {}
_sessions_lock = threading.Lock()


def get_session(stream_id: str, stream_type: int = 0) -> StreamSession:
    real_id = _CAMERA_REGISTRY.resolve_resource_id(stream_id)
    key = f"{real_id}_{stream_type}"
    with _sessions_lock:
        if key not in _sessions or not _sessions[key].running:
            _sessions[key] = StreamSession(real_id, stream_type)
            _sessions[key].start()
        return _sessions[key]


# ==================== API 路由 ====================
class TokenUpdateRequest(BaseModel):
    token: str


@app.get("/health")
@app.get("/api/status")
def health():
    """获取代理服务运行状态与 Token 配置信息。"""
    status = _TOKEN_MANAGER.get_status()
    return {
        "status": "ok",
        "platform_base_url": PLATFORM_BASE_URL,
        "active_sessions": len([s for s in _sessions.values() if s.running]),
        "total_cached_cameras": len(_CAMERA_REGISTRY.cameras),
        **status,
    }


@app.post("/api/token")
def update_token(req: TokenUpdateRequest):
    """在线更新平台 userToken（无需重启服务）。"""
    if not req.token or len(req.token) < 20:
        raise HTTPException(status_code=400, detail="Token 格式不正确")
    _TOKEN_MANAGER.set_token(req.token)
    return {"code": 0, "message": "Token 更新成功", "data": _TOKEN_MANAGER.get_status()}


@app.get("/live/{stream_id}")
@app.get("/mjpeg/{stream_id}")
async def live_mjpeg_stream(stream_id: str, stream_type: int = 0, request: Request = None):
    """
    固定 HTTP MJPEG 流地址。
    适用于 OpenCV 视频读取、网页 <img> 标签直接展示。
    OpenCV 用法:
        cap = cv2.VideoCapture("http://localhost:9000/live/2072512844120240129?stream_type=0")
    """
    session = get_session(stream_id, stream_type)
    client_queue = session.register_client()

    async def generate():
        try:
            last_seq = -1
            while True:
                if request and await request.is_disconnected():
                    break
                try:
                    seq, jpeg = await asyncio.wait_for(client_queue.get(), timeout=2.0)
                    if seq != last_seq:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                        )
                        last_seq = seq
                except asyncio.TimeoutError:
                    continue
        finally:
            session.unregister_client(client_queue)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/snapshot/{stream_id}")
async def snapshot(stream_id: str, stream_type: int = 0, timeout: float = 8.0):
    """
    获取单个实时 JPEG 画面帧。
    专供 VLM 大模型抓图或单帧拍照。
    """
    session = get_session(stream_id, stream_type)
    start_time = time.time()
    while time.time() - start_time < timeout:
        if session.latest_jpeg:
            return Response(content=session.latest_jpeg, media_type="image/jpeg")
        await asyncio.sleep(0.1)
    raise HTTPException(status_code=504, detail="获取视频帧超时")


@app.websocket("/ws/live/{stream_id}")
async def live_ws_proxy(websocket: WebSocket, stream_id: str, stream_type: int = 0):
    """
    WebSocket fmp4 直转代理。
    供 Jessibuca 等前端 Wasm/MSE 播放器播放。
    """
    await websocket.accept()
    logger.info(f"WS 客户端接入: {stream_id} stream_type={stream_type}")

    try:
        ws_url = _get_platform_ws_url(stream_id, stream_type)
    except Exception as e:
        logger.error(f"获取上游 WS 流失败: {e}")
        await websocket.close(code=1011, reason=str(e))
        return

    try:
        async with websockets.connect(
            ws_url,
            open_timeout=10,
            close_timeout=5,
            ping_interval=None,
            ssl=True,
        ) as platform_ws:
            async def client_to_platform():
                try:
                    while True:
                        msg = await websocket.receive()
                        if "bytes" in msg and msg["bytes"]:
                            await platform_ws.send(msg["bytes"])
                        elif "text" in msg and msg["text"]:
                            await platform_ws.send(msg["text"])
                except Exception:
                    pass

            async def platform_to_client():
                try:
                    async for chunk in platform_ws:
                        if isinstance(chunk, bytes):
                            await websocket.send_bytes(chunk)
                        elif isinstance(chunk, str):
                            await websocket.send_text(chunk)
                except Exception:
                    pass

            await asyncio.gather(client_to_platform(), platform_to_client(), return_exceptions=True)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.warning(f"WS 代理异常: {e}")


@app.get("/api/cameras")
def get_cameras(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    keyword: Optional[str] = None,
    online_only: bool = False,
    host_base: str = "http://localhost:9000",
):
    """
    查询摄像头列表（含固定代理流地址）。
    """
    cams = _CAMERA_REGISTRY.cameras
    if not cams:
        # 尝试在线拉取第一页
        try:
            sync_cameras()
            cams = _CAMERA_REGISTRY.cameras
        except Exception as e:
            logger.warning(f"自动同步失败: {e}")

    filtered = []
    for c in cams:
        name = c.get("cameraName") or c.get("name") or ""
        code = c.get("cameraIndexCode") or c.get("camera_code") or ""
        node = c.get("nodeName") or ""
        online = c.get("onlineState") == 1 or c.get("online") is True

        if online_only and not online:
            continue
        if keyword and keyword.lower() not in (name + code + node).lower():
            continue

        rid = str(c.get("id") or c.get("resource_id") or "")
        filtered.append({
            "resource_id": rid,
            "camera_code": code,
            "camera_name": name,
            "node_name": node,
            "online": online,
            "channel_num": c.get("channelNum"),
            "coding": c.get("codingInformation") or c.get("codingInfo"),
            "mjpeg_main_stream": f"{host_base}/live/{rid}?stream_type=0",
            "mjpeg_sub_stream": f"{host_base}/live/{rid}?stream_type=1",
            "snapshot_url": f"{host_base}/snapshot/{rid}?stream_type=0",
            "ws_stream": f"ws://{host_base.replace('http://', '').replace('https://', '')}/ws/live/{rid}?stream_type=0",
        })

    total = len(filtered)
    start = (page - 1) * size
    end = start + size
    page_records = filtered[start:end]

    return {
        "code": 0,
        "total": total,
        "page": page,
        "size": size,
        "records": page_records,
    }


@app.post("/api/cameras/sync")
def sync_cameras():
    """全量拉取平台 723 个摄像头资产列表并持久化保存。"""
    url = f"{PLATFORM_BASE_URL}/basicApi/resource/manager/v1/listPage"
    page = 1
    size = 100
    all_records = []

    logger.info("开始同步平台摄像头资产列表...")
    while True:
        payload = {"current": page, "size": size}
        resp = _HTTP_CLIENT.post(url, headers=_platform_headers(), json=payload)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") not in (0, "0"):
            raise HTTPException(status_code=502, detail=f"拉取摄像头列表失败: {data}")

        records = data.get("data", {}).get("records", [])
        if not records:
            break
        all_records.extend(records)
        logger.info(f"已拉取第 {page} 页 ({len(records)} 条)")
        if len(records) < size:
            break
        page += 1

    _CAMERA_REGISTRY.update_cameras(all_records)
    # 写入本地缓存文件
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump({"updated_at": time.time(), "total": len(all_records), "cameras": all_records}, f, ensure_ascii=False, indent=2)

    logger.info(f"同步完成，共抓取到 {len(all_records)} 个摄像头并保存至 {CACHE_FILE}")
    return {"code": 0, "message": "同步成功", "total": len(all_records)}


# ==================== 主入口 ====================
if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="自贡视频平台流代理服务")
    parser.add_argument("--port", type=int, default=9000, help="监听端口 (默认 9000)")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址 (默认 0.0.0.0)")
    parser.add_argument("--token", default=None, help="覆盖设置用户 Token")
    args = parser.parse_args()

    if args.token:
        _TOKEN_MANAGER.set_token(args.token)

    print(f"\n========================================================")
    print(f"  自贡川南新材料化工园区视频流代理服务 (8899平台)")
    print(f"  服务地址: http://{args.host}:{args.port}")
    print(f"  健康状态: http://127.0.0.1:{args.port}/health")
    print(f"  设备列表: http://127.0.0.1:{args.port}/api/cameras")
    print(f"  固定流访问示例:")
    print(f"    - MJPEG 流 (OpenCV/浏览器): http://127.0.0.1:{args.port}/live/2072512844120240129?stream_type=0")
    print(f"    - 实时快照 (大模型分析):     http://127.0.0.1:{args.port}/snapshot/2072512844120240129")
    print(f"    - WebSocket fmp4 流 (前端): ws://127.0.0.1:{args.port}/ws/live/2072512844120240129")
    print(f"========================================================\n")

    uvicorn.run(app, host=args.host, port=args.port)

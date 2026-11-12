# -*- coding: utf-8 -*-
"""
国经平台告警推送独立测试工具 (Standalone Test Tool for Guojing Webhook)

特性：
1. 纯标准库实现（无需安装 requests 等三方依赖，只需标准 Python 3.7+ 环境）。
2. 完全独立，脱离当前项目也能单独拷贝至任意机器运行。
3. 自带默认测试数据与假图片生成，也可以指定本地真实图片。
4. 支持命令行参数灵活指定推送地址、报警类型、摄像头、事件类型等。
"""

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Optional, Tuple

# 规范定义的 6 种标准算法类型与其对应的预设值
# 支持传入中文或英文，自动归一化为标准的 detection_type 和 detection_label
STANDARD_ALARM_TYPES = {
    # 1. 烟雾
    "烟雾": {"type": "smoke", "label": "烟雾", "reason": "监控区域检测到烟雾异常"},
    "smoke": {"type": "smoke", "label": "烟雾", "reason": "监控区域检测到烟雾异常"},

    # 2. 明火
    "明火": {"type": "fire", "label": "明火", "reason": "监控区域检测到明火异常"},
    "fire": {"type": "fire", "label": "明火", "reason": "监控区域检测到明火异常"},

    # 3. 抽烟
    "抽烟": {"type": "cigarette", "label": "抽烟", "reason": "监控区域检测到人员抽烟违规"},
    "吸烟": {"type": "cigarette", "label": "抽烟", "reason": "监控区域检测到人员抽烟违规"},
    "cigarette": {"type": "cigarette", "label": "抽烟", "reason": "监控区域检测到人员抽烟违规"},
    "smoking": {"type": "cigarette", "label": "抽烟", "reason": "监控区域检测到人员抽烟违规"},

    # 4. 睡岗
    "睡岗": {"type": "sleep", "label": "睡岗", "reason": "监控区域检测到人员睡岗违规"},
    "打盹": {"type": "sleep", "label": "睡岗", "reason": "监控区域检测到人员睡岗违规"},
    "sleep": {"type": "sleep", "label": "睡岗", "reason": "监控区域检测到人员睡岗违规"},
    "slumped": {"type": "sleep", "label": "睡岗", "reason": "监控区域检测到人员睡岗违规"},

    # 5. 口罩
    "口罩": {"type": "mask", "label": "未戴口罩", "reason": "监控区域检测到人员未佩戴口罩"},
    "未戴口罩": {"type": "mask", "label": "未戴口罩", "reason": "监控区域检测到人员未佩戴口罩"},
    "mask": {"type": "mask", "label": "未戴口罩", "reason": "监控区域检测到人员未佩戴口罩"},
    "no_mask": {"type": "mask", "label": "未戴口罩", "reason": "监控区域检测到人员未佩戴口罩"},

    # 6. 工服
    "工服": {"type": "uniform", "label": "未穿工服", "reason": "监控区域检测到人员未穿工作服"},
    "未穿工服": {"type": "uniform", "label": "未穿工服", "reason": "监控区域检测到人员未穿工作服"},
    "uniform": {"type": "uniform", "label": "未穿工服", "reason": "监控区域检测到人员未穿工作服"},
    "no_uniform": {"type": "uniform", "label": "未穿工服", "reason": "监控区域检测到人员未穿工作服"},
}

# 1x1 像素红色测试图片 JPEG Base64
DUMMY_JPEG_B64 = (
    "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////"
    "////////////////////////////////////////////////////wgALCAABAAEBAREA"
    "/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA="
)


def load_image_base64(image_path: Optional[str]) -> str:
    """读取本地图片为 base64 字符串；若未指定或文件不存在则使用内置测试图"""
    if not image_path:
        return DUMMY_JPEG_B64

    if not os.path.exists(image_path):
        print(f"[警告] 指定的图片文件不存在: {image_path}，使用内置测试图片替代。")
        return DUMMY_JPEG_B64

    try:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        print(f"[警告] 读取图片文件失败: {e}，使用内置测试图片替代。")
        return DUMMY_JPEG_B64


def build_guojing_payload(
    event: str,
    record_id: str,
    camera_id: str,
    detection_type: str,
    detection_label: str,
    confidence: float,
    reason: str,
    snapshot_b64: Optional[str] = None,
    frames_b64: Optional[list] = None,
    vlm_confirmed: Optional[bool] = None,
) -> dict:
    """组装符合国经平台 Webhook 规范的 JSON 报文"""
    now_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

    # 构造业务数据 data
    data = {
        "id": record_id,
        "camera_id": camera_id,
        "detection_type": detection_type,
        "detection_label": detection_label,
        "level": "vlm_alarm" if event == "alarm.reviewed" else "small_model_alarm",
        "status": "pending",
        "time": now_str,
        "confidence": round(confidence, 2),
        "reason": reason,
        "small_model": {
            "model": "yolov8s",
            "confidence": round(confidence, 2)
        },
        "vlm_review": None,
        "source": "small_model",
        "frame_count": len(frames_b64) if frames_b64 else 0,
    }

    if event == "alarm.reviewed":
        data["status"] = "confirmed" if vlm_confirmed else "false_positive"
        data["vlm_review"] = {
            "confirmed": True if vlm_confirmed is None else vlm_confirmed,
            "confidence": 0.95,
            "reason": f"[VLM 复核] {reason}",
        }
    elif event == "alarm.created":
        data["snapshot"] = snapshot_b64 or ""
        data["frames"] = frames_b64 or []

    # 构造外层信封
    return {
        "event": event,
        "event_id": f"{record_id}_{event.split('.')[-1]}",
        "sent_at": now_str,
        "data": data,
    }


def send_webhook(url: str, payload: dict, timeout: float = 10.0) -> Tuple[bool, int, str]:
    """通过 HTTP POST 发送 JSON 报文，使用标准库 urllib"""
    json_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=json_bytes,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status_code = resp.getcode()
            resp_body = resp.read().decode("utf-8", errors="replace")
            return True, status_code, resp_body
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        return False, e.code, err_body
    except Exception as e:
        return False, 0, str(e)


def main():
    parser = argparse.ArgumentParser(
        description="国经平台 HTTP Webhook 告警推送单文件测试工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  1. 默认参数直接推送测试 (alarm.created):
     python test_push_guojing_standalone.py

  2. 指定接收端地址与报警类型:
     python test_push_guojing_standalone.py --url http://192.168.1.100:5004/v1/alarmRecord/sync --type smoke

  3. 推送未戴安全帽报警，并指定现场快照:
     python test_push_guojing_standalone.py --type helmet --camera cam_02 --image ./my_snapshot.jpg

  4. 模拟大模型复核完成事件 (alarm.reviewed, 不包含图片):
     python test_push_guojing_standalone.py --event reviewed --type fire
        """
    )

    parser.add_argument(
        "--url",
        default="http://192.168.4.16:5004/v1/alarmRecord/sync",
        help="接收推送的目标 Webhook URL (默认: http://192.168.4.16:5004/v1/alarmRecord/sync)",
    )
    parser.add_argument(
        "--event",
        choices=["created", "reviewed"],
        default="created",
        help="事件类型: created (新增报警, 带图) 或 reviewed (VLM复核后, 不带图), 默认: created",
    )
    parser.add_argument(
        "--type",
        dest="detection_type",
        default="smoke",
        help="检测/报警类型，支持 6 种标准类型：烟雾、明火、抽烟、睡岗、口罩、工服 (可直接传中文或英文代码，如: 烟雾/smoke, 抽烟/cigarette 等, 默认: 烟雾)",
    )
    parser.add_argument(
        "--label",
        dest="detection_label",
        default=None,
        help="检测类型中文显示名 (留空则根据 --type 自动匹配，如: 烟雾/明火/抽烟/睡岗/未戴口罩/未穿工服)",
    )
    parser.add_argument(
        "--camera",
        dest="camera_id",
        default="cam_01",
        help="摄像头编号 (默认: cam_01)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.88,
        help="置信度 0.0~1.0 (默认: 0.88)",
    )
    parser.add_argument(
        "--reason",
        default=None,
        help="报警描述/原因说明 (留空自动生成)",
    )
    parser.add_argument(
        "--image",
        dest="image_path",
        default=None,
        help="用于快照的本地真实图片路径 (JPEG/PNG)，未提供时使用内置占位图",
    )
    parser.add_argument(
        "--frame-count",
        type=int,
        default=3,
        help="伴随的检测关键帧数量 (默认: 3，将使用快照图片作为模拟连续帧)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=10.0,
        help="HTTP 请求超时时间/秒 (默认: 10.0)",
    )

    args = parser.parse_args()

    # 整理类型与标签：优先从 6 种标准预设映射表中查找
    raw_type = args.detection_type.strip()
    preset = STANDARD_ALARM_TYPES.get(raw_type.lower()) or STANDARD_ALARM_TYPES.get(raw_type)

    if preset:
        dtype = preset["type"]
        dlabel = args.detection_label or preset["label"]
        default_reason = preset["reason"]
    else:
        dtype = raw_type
        dlabel = args.detection_label or raw_type
        default_reason = f"监控区域检测到{dlabel}异常"

    reason = args.reason or default_reason
    event_name = f"alarm.{args.event}"
    record_id = f"test_{int(time.time() * 1000)}"

    print("=" * 65)
    print("           国经平台 Webhook 告警推送联调测试")
    print("=" * 65)
    print(f"目标地址     : {args.url}")
    print(f"事件类型     : {event_name}")
    print(f"报警记录 ID  : {record_id}")
    print(f"摄像头 ID    : {args.camera_id}")
    print(f"检测类型     : {dtype} ({dlabel})")
    print(f"报警原因     : {reason}")
    print(f"置信度       : {args.confidence}")

    snapshot_b64 = None
    frames_b64 = []
    if args.event == "created":
        snapshot_b64 = load_image_base64(args.image_path)
        # 复制若干帧模拟连续帧
        frames_b64 = [snapshot_b64 for _ in range(max(0, args.frame_count))]
        print(f"快照 Base64  : 长度 {len(snapshot_b64)} 字符 (源: {args.image_path or '内置测试图片'})")
        print(f"连续帧数量   : {len(frames_b64)} 帧")
    else:
        print("图片传输     : 无 (alarm.reviewed 事件协议规定不带图片)")
    print("-" * 65)

    payload = build_guojing_payload(
        event=event_name,
        record_id=record_id,
        camera_id=args.camera_id,
        detection_type=dtype,
        detection_label=dlabel,
        confidence=args.confidence,
        reason=reason,
        snapshot_b64=snapshot_b64,
        frames_b64=frames_b64,
    )

    # 打印报文预览（缩略大字段）
    preview_payload = json.loads(json.dumps(payload, ensure_ascii=False))
    if "snapshot" in preview_payload.get("data", {}):
        preview_payload["data"]["snapshot"] = f"<Base64 String, {len(snapshot_b64)} chars>"
    if "frames" in preview_payload.get("data", {}):
        preview_payload["data"]["frames"] = [f"<Base64 Frame {i+1}>" for i in range(len(frames_b64))]

    print("请求报文结构预览:")
    print(json.dumps(preview_payload, ensure_ascii=False, indent=2))
    print("-" * 65)

    print(f"正在发送请求到: {args.url} ...")
    t0 = time.time()
    success, code, body = send_webhook(args.url, payload, timeout=args.timeout)
    cost = time.time() - t0

    print(f"\n[响应状态] HTTP 状态码: {code} (耗时 {cost:.2f} 秒)")
    print(f"[响应体]   : {body[:500]}")

    if success and code == 200:
        # 国经通常要求响应包含 {"code": 0}
        try:
            res_json = json.loads(body)
            if res_json.get("code") == 0 or res_json.get("status") in (0, 200, "success", "ok"):
                print("\n>>> 推送成功！国经平台已成功确认接收该告警 <<<")
                sys.exit(0)
            else:
                print(f"\n[提示] HTTP 虽返回 200，但接口业务 code 非 0: {body}")
        except json.JSONDecodeError:
            print("\n>>> 推送完成 (HTTP 200) <<<")
            sys.exit(0)
    else:
        print("\n>>> 推送失败，请检查网络连接、接收端接口状态或报文格式 <<<")
        sys.exit(1)


if __name__ == "__main__":
    main()

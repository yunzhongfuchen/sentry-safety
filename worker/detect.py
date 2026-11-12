"""worker 检测执行：帧 + TaskSpec → raw boxes → 回传 payload。

与主机契约（backend/remote/remote_detector._run_detect 只看 ack 是否成功、
结果由 /api/worker/result 回传）：
    payload = {
      "request_id": str, "camera_id": str,
      "types": {dtype: {"raw_by_model": {model_key: [box, ...]}}},
      "frame_jpeg_b64": str,   # **实际推理的那一帧**
      "frame_seq": int, "roi_applied": bool, "infer_ms": float,
    }
`post_process == "yolo_pose"` 的类型改回传 `{"pose_subjects": [subject, ...]}`，
由主机 `backend/remote/result.pose_result_from_subjects` 包装（见 worker/pose.py）。
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from worker.postprocess import decode_yolo, group_raw_by_model
from worker.pose import PERSON_MIN_SCORE, decode_yolo_pose, subjects_payload
from worker.preprocess import preprocess

logger = logging.getLogger(__name__)


class BModelCache:
    """bmodel 路径 → BmrtRunner（懒加载、进程内复用、线程安全）。

    `model_dir`：TaskSpec 里的 `bmodel` 只带文件名（host 的 `bmodels.json` 是跨机器配置，
    不写节点绝对路径），这里负责解析到节点上的模型目录（默认 /opt/sentry-worker/models）。
    """

    def __init__(self, factory=None, model_dir: str = ""):
        if factory is None:
            from worker.bmrt_runner import BmrtRunner
            factory = BmrtRunner
        self._factory = factory
        self.model_dir = str(model_dir or "")
        self._runners: Dict[str, object] = {}
        self._lock = threading.Lock()

    def resolve(self, bmodel_path: str) -> str:
        """相对路径（含纯文件名）按 model_dir 解析；绝对路径原样返回。"""
        path = str(bmodel_path)
        # 节点是 Linux：以 "/" 开头即绝对路径（Windows 上 os.path.isabs 会误判 "/x"）
        if not self.model_dir or path.startswith("/") or os.path.isabs(path):
            return path
        # 用 "/" 拼接：节点是 Linux，且避免 Windows 上 os.path.join 造出反斜杠
        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        return f"{self.model_dir.rstrip('/')}/{name}"

    def get(self, bmodel_path: str):
        bmodel_path = self.resolve(bmodel_path)
        with self._lock:
            runner = self._runners.get(bmodel_path)
            if runner is None:
                runner = self._factory(bmodel_path)
                self._runners[bmodel_path] = runner
                logger.info("bmodel 已加载: %s net=%s", bmodel_path, getattr(runner, "net_name", "?"))
            return runner

    def loaded(self) -> List[str]:
        with self._lock:
            return sorted(self._runners)

    def close_all(self) -> None:
        with self._lock:
            runners, self._runners = list(self._runners.values()), {}
        for r in runners:
            try:
                r.close()
            except Exception:
                pass


class WorkerDetector:
    """把 TaskSpec 描述的类型跑成 raw boxes。"""

    def __init__(self, model_cache: Optional[BModelCache] = None,
                 jpeg_quality: int = 85, encode_jpeg=True, model_dir: str = ""):
        if model_cache is not None:
            self.models = model_cache
        else:
            self.models = BModelCache(model_dir=model_dir)
        self.jpeg_quality = int(jpeg_quality)
        self.encode_jpeg = bool(encode_jpeg)

    # -- 工具 -----------------------------------------------------------
    @staticmethod
    def _input_size(runner) -> int:
        shape = runner.input_shapes[0]
        if len(shape) == 4:
            return int(shape[3])
        if len(shape) == 3:
            return int(shape[1])
        raise ValueError(f"无法从输入形状推断尺寸: {shape}")

    def _encode(self, frame: np.ndarray) -> Optional[str]:
        if not self.encode_jpeg:
            return None
        import base64
        import cv2
        ok, buf = cv2.imencode(".jpg", frame,
                               [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            raise RuntimeError("JPEG 编码失败")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _gate_person_boxes(self, gate: Optional[dict], frame: np.ndarray) -> Optional[list]:
        """门控模型（如检测模型的 person/face 类）给出的人体证据框。

        返回 None 表示"未配置门控"，调用方应退回纯置信度门控；返回 [] 表示
        "配了门控但这帧没有人体证据"，睡岗必须被否掉。
        """
        if not gate:
            return None
        runner = self.models.get(gate.get("bmodel"))
        if runner is None:
            logger.warning("门控模型 %s 未加载，退回置信度门控", gate.get("bmodel"))
            return None
        inp = preprocess(frame, runner.input_shapes[0], runner.input_dtypes[0],
                         scale=runner.input_scales[0],
                         zero_point=runner.input_zero_points[0],
                         pixel_scale=float(gate.get("pixel_scale", 1.0)))
        boxes = decode_yolo(runner.infer([inp]), frame.shape[:2],
                            conf_floor=float(gate.get("conf_floor", 0.3)),
                            input_size=self._input_size(runner))
        classes = {int(c) for c in (gate.get("classes") or [])}
        if classes:
            boxes = [b for b in boxes if b.get("class_id") in classes]
        return [list(b["xyxy"]) for b in boxes]

    def _run_pose(self, tdef: dict, frame: np.ndarray) -> list:
        """yolo_pose 类型：姿态模型推理一次，解码关键点 + 判睡，返回 pose_subjects。"""
        models = tdef.get("models") or []
        if not models:
            return []
        model = models[0]
        runner = self.models.get(model["bmodel"])
        inp = preprocess(frame, runner.input_shapes[0], runner.input_dtypes[0],
                         scale=runner.input_scales[0],
                         zero_point=runner.input_zero_points[0],
                         pixel_scale=float(model.get("pixel_scale", 1.0)))
        outputs = runner.infer([inp])
        kpt_shape = tdef.get("kpt_shape") or model.get("kpt_shape")
        if kpt_shape:
            num_kpts, kpt_dim = int(kpt_shape[0]), int(kpt_shape[1])
        else:
            num_kpts, kpt_dim = 17, 3
        subjects = decode_yolo_pose(
            outputs, frame.shape[:2],
            conf_floor=float(model.get("conf_floor", 0.25)),
            input_size=self._input_size(runner),
            num_kpts=num_kpts, kpt_dim=kpt_dim,
            person_boxes=self._gate_person_boxes(tdef.get("gate"), frame),
            person_min_score=float(model.get("person_min_score", PERSON_MIN_SCORE)))
        return subjects_payload(subjects)

    # -- 主流程 ---------------------------------------------------------
    def run(self, camera_id: str, spec: dict, dtypes: Sequence[str],
            frame: np.ndarray, frame_seq: int = 0, request_id: str = "") -> dict:
        """对给定帧执行请求的类型；返回回传 payload。"""
        if frame is None or getattr(frame, "size", 0) == 0:
            raise ValueError("空帧，无法检测")
        spec_types = spec.get("types") or {}
        preview_types = spec.get("preview_types") or {}
        all_types = {**preview_types, **spec_types}
        requested = [d for d in dtypes if d in all_types]
        missing = [d for d in dtypes if d not in all_types]
        if missing:
            # 与主机 §13.1-4 的相机级原子性呼应：未下发的类型绝不猜，记 warning 并跳过
            logger.warning("相机 %s 请求了未下发类型 %s，已跳过", camera_id, missing)

        now = time.perf_counter()
        boxes_by_bmodel: Dict[str, List[dict]] = {}
        types_out: Dict[str, dict] = {}
        for dtype in requested:
            tdef = all_types[dtype]
            post_process = tdef.get("post_process", "yolo_box")
            if post_process == "yolo_pose":
                types_out[dtype] = {"pose_subjects": self._run_pose(tdef, frame)}
                continue
            raw_by_model = {}
            for model in tdef.get("models", []):
                bmodel = model["bmodel"]
                if bmodel not in boxes_by_bmodel:      # 同一帧同一模型只推理一次
                    runner = self.models.get(bmodel)
                    inp = preprocess(frame, runner.input_shapes[0], runner.input_dtypes[0],
                                     scale=runner.input_scales[0],
                                     zero_point=runner.input_zero_points[0],
                                     pixel_scale=float(model.get("pixel_scale", 1.0)))
                    outputs = runner.infer([inp])
                    boxes_by_bmodel[bmodel] = decode_yolo(
                        outputs, frame.shape[:2], conf_floor=float(model.get("conf_floor", 0.5)),
                        input_size=self._input_size(runner))
                raw_by_model[model["model_key"]] = list(boxes_by_bmodel[bmodel])
            types_out[dtype] = {"raw_by_model": group_raw_by_model(raw_by_model)}

        infer_ms = (time.perf_counter() - now) * 1000.0
        payload = {
            "request_id": request_id,
            "camera_id": camera_id,
            "types": types_out,
            "frame_jpeg_b64": self._encode(frame),
            "frame_seq": int(frame_seq),
            "roi_applied": False,
            "infer_ms": round(infer_ms, 2),
        }
        logger.info("检测完成 cam=%s types=%s infer=%.1fms", camera_id, requested, infer_ms)
        return payload

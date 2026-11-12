"""
安全检测业务 API 路由
包含检测器状态、模型管理、测试告警注入等安全检测特有端点
"""

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import JSONResponse

import math

from backend.detection_registry import registry
from backend.model_registry import model_registry, parse_model_metadata
from backend.remote import bmodel_registry
from backend.config import load_camera_configs, save_camera_configs

router = APIRouter(tags=["safety"])


def _validate_default_value(key: str, value):
    """校验 defaults 字段类型和范围，非法时返回错误信息，合法时返回 None"""
    if key in ("enabled", "use_vlm", "static_filter", "overlap_filter"):
        if not isinstance(value, bool):
            return f"{key} must be a boolean"
        return None

    if key in ("consecutive_required", "verification_frame_count"):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return f"{key} must be an integer >= 1"
        return None

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{key} must be a number"

    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return f"{key} must be a finite number"

    if key == "interval" and value <= 0:
        return f"{key} must be a positive number"

    if key == "verification_frame_interval" and value < 0:
        return f"{key} must be a non-negative number"

    if key == "threshold" and not (0 <= value <= 1):
        return f"{key} must be a number between 0 and 1"

    if key == "overlap_iou_threshold" and not (0 <= value <= 1):
        return f"{key} must be a number between 0 and 1"

    if key == "cooldown" and value < 0:
        return f"{key} must be a non-negative number"

    return None


@router.get("/detector/types")
async def list_detection_types():
    """获取所有检测类型定义"""
    return {"types": registry.to_api_list()}


@router.get("/detector/types/{dtype}")
async def get_detection_type(dtype: str):
    """获取单个检测类型定义"""
    type_def = registry.get(dtype)
    if type_def is None:
        return JSONResponse({"error": f"Unknown detection type: {dtype}"}, status_code=404)
    return {
        "key": dtype,
        "label": type_def.get("label", dtype),
        "color": type_def.get("color", "#888888"),
        "post_process": type_def.get("post_process", "yolo_relation"),
        "models": type_def.get("models", []),
        "rule": type_def.get("rule"),
        "vlm_prompt": type_def.get("vlm_prompt", ""),
        "inspection_label": type_def.get("inspection_label", type_def.get("label", dtype)),
        "alarm_description": type_def.get("alarm_description", ""),
        "defaults": type_def.get("defaults", {}),
    }


@router.put("/detector/types/{dtype}")
async def update_detection_type(dtype: str, data: dict, request: Request):
    """更新检测类型（结构性字段 + defaults）"""
    type_def = registry.get(dtype)
    if type_def is None:
        return JSONResponse({"error": f"Unknown detection type: {dtype}"}, status_code=404)

    structural_fields = {"label", "color", "models", "rule",
                        "vlm_prompt", "inspection_label", "alarm_description"}
    allowed_defaults = {"enabled", "interval", "threshold", "consecutive_required",
                        "cooldown", "use_vlm",
                        "static_filter", "static_diff_threshold"}
    structural_update = {k: v for k, v in data.items() if k in structural_fields}
    defaults_update = {k: v for k, v in data.items() if k not in structural_fields and k in allowed_defaults}

    if not structural_update and not defaults_update:
        return JSONResponse({"error": "No valid fields to update"}, status_code=400)

    try:
        if structural_update:
            if "rule" in structural_update and structural_update["rule"] is not None:
                errors = registry.validate_rule(structural_update["rule"])
                if errors:
                    return JSONResponse({"errors": errors}, status_code=400)
            registry.update_type(dtype, structural_update)
        if defaults_update:
            for k, v in defaults_update.items():
                error = _validate_default_value(k, v)
                if error:
                    return JSONResponse({"error": error}, status_code=400)
            registry.update_defaults(dtype, defaults_update)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)

    # 热同步所有启用该算法的摄像头调度（阈值/间隔/冷却等立即生效）
    multi_detector = getattr(request.app.state, "multi_detector", None)
    if multi_detector is not None:
        multi_detector.refresh_type_schedule(dtype)

    return {"success": True, "dtype": dtype, "type": registry.get(dtype)}


@router.post("/detector/types")
async def create_detection_type(data: dict):
    """新增检测类型"""
    rule = data.get("rule")
    if rule is not None:
        errors = registry.validate_rule(rule)
        if errors:
            return JSONResponse({"errors": errors}, status_code=400)
    try:
        key = registry.add_type(data)
        type_def = registry.get(key)
        return {
            "key": key,
            "label": type_def.get("label", key),
            "color": type_def.get("color", "#888888"),
            "post_process": type_def.get("post_process", "yolo_relation"),
            "models": type_def.get("models", []),
            "rule": type_def.get("rule"),
            "vlm_prompt": type_def.get("vlm_prompt", ""),
            "inspection_label": type_def.get("inspection_label", type_def.get("label", key)),
            "alarm_description": type_def.get("alarm_description", ""),
            "defaults": type_def.get("defaults", {}),
        }
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@router.delete("/detector/types/{dtype}")
async def delete_detection_type(dtype: str, request: Request):
    """删除检测类型（仅当没有摄像头“启用”该类型时才允许）"""
    if registry.get(dtype) is None:
        return JSONResponse({"error": f"Unknown detection type: {dtype}"}, status_code=404)
    # 仅“启用中”的引用算占用；只配置未启用的残留引用由 _purge_disabled_type_references 清理
    camera_manager = getattr(request.app.state, "camera_manager", None)
    if camera_manager is not None:
        enabled = camera_manager.get_camera_ids_with_type(dtype, enabled_only=True)
        if enabled:
            return JSONResponse(
                {"error": f"Type '{dtype}' is enabled on camera '{enabled[0]}'"},
                status_code=409)
        if camera_manager.get_camera_ids_with_type(dtype):
            _purge_disabled_type_references(dtype, camera_manager)
    registry.delete_type(dtype)
    return {"success": True, "dtype": dtype}


def _purge_disabled_type_references(dtype: str, camera_manager) -> None:
    """清理「已配置但未启用」的残留引用（启用中的引用由调用方提前 409 拦截）。

    与前端 used_by_cameras 口径一致（只统计启用中的相机）：算法删除时若相机配置里
    只剩禁用的悬空引用，一并从运行时与 cameras.json 移除，避免「没有任何摄像头在用
    却报被占用」。
    """
    try:
        camera_manager.remove_type_from_all_cameras(dtype)
    except Exception:
        return
    try:
        cameras = load_camera_configs()
        changed = False
        for cam in cameras:
            algos = cam.get("algorithms")
            if isinstance(algos, dict) and dtype in algos:
                algos.pop(dtype, None)
                changed = True
        if changed:
            save_camera_configs(cameras)
    except Exception:
        pass


@router.post("/detector/types/{dtype}/model")
async def upload_model(dtype: str, file: UploadFile = File(...)):
    """上传模型文件（兼容端点）：创建/复用模型条目并追加到算法的 models[]"""
    type_def = registry.get(dtype)
    if type_def is None:
        return JSONResponse({"error": f"Unknown detection type: {dtype}"}, status_code=404)
    filename = file.filename or ""
    if not filename.endswith((".pt",)):
        return JSONResponse({"error": "Only .pt files are allowed"}, status_code=400)
    content = await file.read()
    path = model_registry.save_model_file(filename, content)
    # 复用同文件名的已有模型条目，否则新建
    model_key = None
    for m in model_registry.to_api_list():
        if m["file"] == path.name:
            model_key = m["key"]
            break
    if model_key is None:
        meta = parse_model_metadata(path)
        model_key = model_registry.add_model(
            file=path.name, name=path.stem,
            post_process=meta.get("post_process", "yolo_relation"),
            class_names=meta.get("class_names", {}),
            file_size=len(content),
        )
    # 注入 models[]：同 model_key 替换，否则追加
    entry = model_registry.get(model_key)
    is_pose = entry.get("post_process") == "yolo_pose" if entry else False
    models = list(type_def.get("models", []))
    new_model_entry = {"model_key": model_key, "model_confidence": 0.5}
    updated = False
    for i, m in enumerate(models):
        if m.get("model_key") == model_key:
            models[i] = new_model_entry
            updated = True
            break
    if not updated:
        models.append(new_model_entry)
    rule = None if is_pose else {"groups": [{"conditions": [{"left": {"model_key": model_key}, "op": "exists"}]}]}
    registry.update_type(dtype, {"models": models, "rule": rule})
    return {"success": True, "model_key": model_key, "dtype": dtype}


@router.get("/detector/status")
async def detector_status(request: Request):
    """获取检测器状态"""
    safety_detector = getattr(request.app.state, "safety_detector", None)
    if safety_detector is None:
        return {"error": "Detector not initialized"}
    return {
        "loaded_models": safety_detector.loaded_models,
        "model_status": safety_detector.get_model_status(),
        "mode": getattr(safety_detector, "device", "cpu").upper(),
    }


@router.get("/detector/models")
async def list_models(request: Request):
    """获取已加载模型列表（覆盖 safety_detector 与 GPU scheduler）"""
    safety_detector = getattr(request.app.state, "safety_detector", None)
    gpu_scheduler = getattr(request.app.state, "gpu_scheduler", None)

    if safety_detector is None and gpu_scheduler is None:
        return {"models": []}

    models = []
    if safety_detector is not None:
        models = safety_detector.get_model_status()

    if gpu_scheduler is not None:
        loaded_types = set(gpu_scheduler.model_configs.keys())
        models_by_type = {m["type"]: m for m in models}
        for dtype in loaded_types:
            cfg = gpu_scheduler.model_configs[dtype]
            entry = models_by_type.get(dtype)
            if entry is None:
                entry = {"type": dtype, "loaded": False}
                models.append(entry)
            entry["backend"] = "gpu"
            entry["device"] = cfg.device
            entry["loaded"] = True

    return {"models": models}


@router.post("/cameras/{camera_id}/test-alert")
async def test_alert(camera_id: str, data: dict, request: Request):
    """手动注入测试告警（用于验证检测流程和 UI）"""
    multi_detector = getattr(request.app.state, "multi_detector", None)
    if multi_detector is None:
        return JSONResponse({"error": "Not initialized"}, status_code=500)

    dtype = data.get("dtype", "fire")
    confidence = data.get("confidence", 0.95)

    simulated = {
        "detected": True,
        "confidence": confidence,
        "boxes": [[100, 100, 200, 200]],
        "scores": [confidence],
    }

    multi_detector.inject_detection(camera_id, dtype, simulated)
    return {
        "success": True,
        "camera_id": camera_id,
        "dtype": dtype,
        "confidence": confidence,
    }


# ---------- 模型管理 ----------

def _bmodel_ui_enabled(request: Request) -> bool:
    """是否展示/允许编辑「BM1684X 部署」。

    两个条件任一成立即为真：远程节点模式已启用，或本机已存在部署映射。
    Windows 本地推理（既无 workers.json 也无 bmodels.json）→ False，
    模型管理页与旧版完全一致（见 docs/superpowers/notes/2026-10-09-*）。
    """
    remote_manager = getattr(request.app.state, "remote_manager", None)
    remote_enabled = bool(remote_manager is not None
                          and getattr(remote_manager, "enabled", False))
    return remote_enabled or bmodel_registry.has_deployments()


@router.get("/models")
async def list_model_entries(request: Request):
    """模型列表（含被引用算法数、bmodel 部署映射）"""
    counts = registry.get_model_usage_counts()
    models = []
    for m in model_registry.to_api_list():
        m["used_by"] = counts.get(m["key"], 0)
        m["deployments"] = bmodel_registry.deployments_for(m["key"])
        models.append(m)
    return {"models": models, "bmodel_support": _bmodel_ui_enabled(request)}


@router.put("/models/{key}/bmodel/{chip}")
async def set_model_bmodel(key: str, chip: str, data: dict):
    """新增/修改某逻辑模型的芯片部署（bmodels.json）"""
    if model_registry.get(key) is None:
        return JSONResponse({"error": f"Unknown model: {key}"}, status_code=404)
    if chip not in bmodel_registry.KNOWN_CHIPS:
        return JSONResponse({"error": f"Unsupported chip: {chip}"}, status_code=400)
    try:
        bmodel_registry.set_deployment(key, chip, data)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"success": True, "key": key,
            "deployments": bmodel_registry.deployments_for(key)}


@router.delete("/models/{key}/bmodel/{chip}")
async def delete_model_bmodel(key: str, chip: str):
    """删除某逻辑模型的芯片部署"""
    if model_registry.get(key) is None:
        return JSONResponse({"error": f"Unknown model: {key}"}, status_code=404)
    if not bmodel_registry.delete_deployment(key, chip):
        return JSONResponse({"error": f"No {chip} deployment for model: {key}"},
                            status_code=404)
    return {"success": True, "key": key,
            "deployments": bmodel_registry.deployments_for(key)}


@router.post("/models/upload")
async def upload_model_file(file: UploadFile = File(...), name: str = ""):
    """上传模型文件并创建条目，.pt 自动解析元数据"""
    filename = file.filename or ""
    if not filename.endswith((".pt",)):
        return JSONResponse({"error": "Only .pt files are allowed"}, status_code=400)
    content = await file.read()
    path = model_registry.save_model_file(filename, content)
    meta = parse_model_metadata(path)
    key = model_registry.add_model(
        file=path.name,
        name=name or path.stem,
        post_process=meta.get("post_process", "yolo_relation"),
        class_names=meta.get("class_names", {}),
        file_size=len(content),
    )
    entry = model_registry.get(key)
    return {"success": True, "key": key,
            "post_process": entry["post_process"],
            "class_names": entry["class_names"]}


@router.put("/models/{key}")
async def update_model_entry(key: str, data: dict):
    """更新模型名称/后处理/类别清单（手填元数据用）"""
    if model_registry.get(key) is None:
        return JSONResponse({"error": f"Unknown model: {key}"}, status_code=404)
    updates = {k: v for k, v in data.items() if k in ("name", "post_process", "class_names")}
    if not updates:
        return JSONResponse({"error": "No valid fields to update"}, status_code=400)
    if "post_process" in updates and updates["post_process"] not in ("yolo_relation", "yolo_pose"):
        return JSONResponse({"error": "post_process must be yolo_relation or yolo_pose"}, status_code=400)
    model_registry.update_model(key, updates)
    return {"success": True, "key": key}


@router.delete("/models/{key}")
async def delete_model_entry(key: str):
    """删除模型（被算法引用时 409）"""
    if model_registry.get(key) is None:
        return JSONResponse({"error": f"Unknown model: {key}"}, status_code=404)
    if key in registry.get_model_keys_in_use():
        return JSONResponse({"error": f"Model '{key}' is referenced by algorithms"}, status_code=409)
    model_registry.delete_model(key)
    bmodel_registry.drop_model(key)   # 一并清掉部署映射，避免悬空
    return {"success": True, "key": key}


@router.post("/models/{key}/replace")
async def replace_model_file(key: str, file: UploadFile = File(...)):
    """更换模型文件（保留条目 key/name，替换 weights/ 下文件并重新解析 .pt 元数据）"""
    if model_registry.get(key) is None:
        return JSONResponse({"error": f"Unknown model: {key}"}, status_code=404)
    filename = file.filename or ""
    if not filename.endswith((".pt",)):
        return JSONResponse({"error": "Only .pt files are allowed"}, status_code=400)
    content = await file.read()
    try:
        model_registry.replace_model_file(key, filename, content)
    except KeyError as e:
        return JSONResponse({"error": str(e)}, status_code=404)
    entry = model_registry.get(key)
    return {
        "success": True,
        "key": key,
        "file": entry["file"],
        "post_process": entry["post_process"],
        "class_names": entry["class_names"],
    }


# ---------- 算法管理 ----------

def _algo_to_response(key: str, td: dict, used_by_cameras: int = 0) -> dict:
    return {
        "key": key,
        "label": td.get("label", key),
        "color": td.get("color", "#888888"),
        "post_process": td.get("post_process", "yolo_relation"),
        "models": td.get("models", []),
        "rule": td.get("rule"),
        "vlm_prompt": td.get("vlm_prompt", ""),
        "inspection_label": td.get("inspection_label", td.get("label", key)),
        "alarm_description": td.get("alarm_description", ""),
        "defaults": td.get("defaults", {}),
        "used_by_cameras": used_by_cameras,
    }


@router.get("/algorithms")
async def list_algorithms(request: Request):
    camera_manager = getattr(request.app.state, "camera_manager", None)
    enabled_counts = {}
    if camera_manager is not None:
        for t in registry.to_api_list():
            enabled_counts[t["key"]] = len(
                camera_manager.get_camera_ids_with_type(t["key"], enabled_only=True)
            )
    return {"algorithms": [_algo_to_response(t["key"], t, enabled_counts.get(t["key"], 0)) for t in registry.to_api_list()]}


@router.get("/algorithms/operators")
async def list_operators():
    """规则算子元数据（前端条件编辑器下拉）"""
    from backend.safety_detection.relation_rules import OPERATORS, COUNT_CMPS
    return {"operators": OPERATORS, "count_cmps": COUNT_CMPS}


@router.post("/algorithms")
async def create_algorithm(data: dict):
    data = dict(data)
    data.pop("model_path", None)  # model_path 由 model_key 解析，不接受直传
    rule = data.get("rule")
    if rule is not None:
        errors = registry.validate_rule(rule)
        if errors:
            return JSONResponse({"errors": errors}, status_code=400)
    try:
        key = registry.add_type(data)
        return _algo_to_response(key, registry.get(key))
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@router.put("/algorithms/{key}")
async def update_algorithm(key: str, data: dict, request: Request):
    if registry.get(key) is None:
        return JSONResponse({"error": f"Unknown algorithm: {key}"}, status_code=404)
    structural_fields = {"label", "color", "models", "rule",
                         "vlm_prompt", "inspection_label", "alarm_description"}
    allowed_defaults = {"enabled", "interval", "threshold",
                        "verification_frame_count", "verification_frame_interval",
                        "consecutive_required",
                        "cooldown", "use_vlm",
                        "static_filter", "static_diff_threshold",
                        "overlap_filter", "overlap_iou_threshold"}
    structural_update = {k: v for k, v in data.items() if k in structural_fields}
    defaults_update = {k: v for k, v in data.items() if k not in structural_fields and k in allowed_defaults}
    if not structural_update and not defaults_update:
        return JSONResponse({"error": "No valid fields to update"}, status_code=400)
    try:
        if structural_update:
            if "rule" in structural_update and structural_update["rule"] is not None:
                errors = registry.validate_rule(structural_update["rule"])
                if errors:
                    return JSONResponse({"errors": errors}, status_code=400)
            registry.update_type(key, structural_update)
        if defaults_update:
            for k, v in defaults_update.items():
                error = _validate_default_value(k, v)
                if error:
                    return JSONResponse({"error": error}, status_code=400)
            registry.update_defaults(key, defaults_update)
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    # 热同步所有启用该算法的摄像头调度（阈值/间隔/冷却等立即生效）
    multi_detector = getattr(request.app.state, "multi_detector", None)
    if multi_detector is not None:
        multi_detector.refresh_type_schedule(key)
    return {"success": True, "key": key, "algorithm": _algo_to_response(key, registry.get(key))}


@router.delete("/algorithms/{key}")
async def delete_algorithm(key: str, request: Request):
    if registry.get(key) is None:
        return JSONResponse({"error": f"Unknown algorithm: {key}"}, status_code=404)
    camera_manager = getattr(request.app.state, "camera_manager", None)
    if camera_manager is not None:
        # 只有“启用中”的引用才算占用（与列表页 used_by_cameras 口径一致）
        enabled = camera_manager.get_camera_ids_with_type(key, enabled_only=True)
        if enabled:
            return JSONResponse(
                {"error": f"Algorithm '{key}' is enabled on camera '{enabled[0]}'"},
                status_code=409)
        if camera_manager.get_camera_ids_with_type(key):
            _purge_disabled_type_references(key, camera_manager)
    registry.delete_type(key)
    return {"success": True, "key": key}

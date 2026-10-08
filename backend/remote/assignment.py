"""启动时按相机数量静态平均分配（不做负载上报/再均衡）"""


def assign_cameras(camera_ids, node_ids):
    if not node_ids:
        return {}
    n = len(node_ids)
    base, extra = divmod(len(camera_ids), n)
    result = {}
    idx = 0
    for i, nid in enumerate(node_ids):
        size = base + (1 if i < extra else 0)
        result[nid] = list(camera_ids[idx:idx + size])
        idx += size
    return result

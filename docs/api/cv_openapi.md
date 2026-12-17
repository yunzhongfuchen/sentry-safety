# 视频智能应用 CV_OpenAPI 接口文档

本文档描述本系统对外提供的视频智能应用 OpenAPI 接口，供第三方平台对接使用。
接口规范与《视频综合平台&视频智能应用OpenAPI对接文档 2.3.9》的 CV_OpenAPI 部分保持一致。

## 基本信息

- **基础地址**：`http://<部署机IP>:8111`（端口由环境变量 `API_PORT` 控制，默认 `8111`）
- **统一请求路径前缀**：`/open/api/cv`
- **兼容别名前缀**：`/cvApi/open/api/cv`（两个前缀指向同一接口，二者等价）
- **Content-Type**：`application/x-www-form-urlencoded`（同时兼容 `application/json` 与 URL 查询参数）
- **请求方式**：POST / GET 均可（规范要求 POST，GET 仅为调试便利保留）

### 接口清单

| # | 接口 | 路径 |
|---|------|------|
| 1 | 查询模型列表 | `/open/api/cv/findModelPage` |
| 2 | 查询报警列表 | `/open/api/cv/findCvWarningPage` |
| 3 | 查询报警数量 | `/open/api/cv/findCvWarningNumber` |
| 4 | 查询模型报警统计 | `/video-ai/v1/cv/findModelStatistic` |
| 附 | 报警快照图片 | `/cvApi/open/api/cv/warning/image/{报警ID}.jpg` |

## 鉴权

服务端通过环境变量 `CVAPI_TOKEN` 配置访问令牌：

- **未设置 `CVAPI_TOKEN`**（或为空）：接口完全开放，无需鉴权
- **已设置**：请求需携带令牌，以下三种方式任选其一：
  - 请求头 `Authorization: Bearer <token>`
  - 请求头 `X-Token: <token>`
  - URL 参数 `?token=<token>`

令牌校验失败返回 HTTP `401`。

## 统一返回格式

所有接口返回如下统一信封：

```json
{
  "requestId": "e1927fff-cac7-42ed-9af8-59bee5ea0d00",
  "code": 0,
  "state": 200,
  "msg": null,
  "timestamp": "1711697008345",
  "data": { "...": "业务数据，见各接口说明" },
  "success": true
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `requestId` | string | 本次请求唯一标识（UUID） |
| `code` | int | 调用结果代码，`0` 成功，其他失败 |
| `state` | int | HTTP 响应状态码（设计冗余，可忽略，仅按 `code` 判断） |
| `msg` | string | 错误信息，成功时为 `null` |
| `timestamp` | string | 服务器毫秒时间戳 |
| `data` | object | 业务数据，见各接口 |
| `success` | bool | 与 `code == 0` 等价 |

---

## 1. 查询模型列表

### 基本信息

```
Path:   /open/api/cv/findModelPage（或 /cvApi/open/api/cv/findModelPage）
Method: POST
描述:   分页查询系统当前配置的检测算法（模型）列表，
        number 字段为该算法当前绑定的摄像头数量
```

### 请求参数（Body，x-www-form-urlencoded）

| 参数名 | 类型 | 必填 | 示例 | 说明 |
|--------|------|------|------|------|
| `size` | int | 否 | `-1` | 分页大小，`-1` 查询全部 |
| `current` | int | 否 | `1` | 当前页码，默认 `1` |

### 响应 data 字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `total` | int | 总记录数 |
| `size` | int | 当前分页大小 |
| `current` | int | 当前页码 |
| `pages` | int | 总页数 |
| `orders` | array | 排序信息（固定空数组） |
| `searchCount` | bool | 固定 `true` |
| `records` | array | 模型记录列表，字段见下 |

**records 内字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `modelId` | string | 模型标识（即系统内部检测类型 key，如 `fire`） |
| `modelName` | string | 模型名称，如 `明火` |
| `modelDes` | string | 模型描述 |
| `modelUrl` | string | 请求地址（当前为空） |
| `modelState` | string | 模型状态，`1` 启用 |
| `modelType` | string | 模型类型编码，映射见下表 |
| `modelColour` | string | 前端显示颜色（十六进制色值） |
| `number` | int | 该算法当前绑定的摄像头数量 |

**modelType 映射表：**

| 系统检测类型 | modelType | 说明 |
|--------------|-----------|------|
| `fire` | `fire_recog` | 明火 |
| `smoke` | `smoke_recog` | 烟雾 |
| `uniform` | `uniform_recog` | 工服 |
| `mask` | `mask_recog` | 口罩 |
| `cigarette` | `cigarette_recog` | 吸烟 |
| `sleep` | `sleep_recog` | 睡岗 |

未在表中的检测类型按 `{type}_recog` 规则生成。

### 请求示例

```bash
curl -X POST "http://192.168.1.10:8111/open/api/cv/findModelPage" \
  -d "size=10" -d "current=1"
```

### 响应示例

```json
{
  "requestId": "0d3a99b7-2f0e-4b56-9a1c-8f6d21e7c001",
  "code": 0,
  "state": 200,
  "msg": null,
  "timestamp": "1763958000000",
  "data": {
    "records": [
      {
        "modelId": "fire",
        "modelName": "明火",
        "modelDes": "检测画面中出现的明火",
        "modelUrl": "",
        "modelState": "1",
        "modelType": "fire_recog",
        "modelColour": "#ef4444",
        "number": 12
      },
      {
        "modelId": "sleep",
        "modelName": "睡岗",
        "modelDes": "检测人员睡岗/打盹行为",
        "modelUrl": "",
        "modelState": "1",
        "modelType": "sleep_recog",
        "modelColour": "#52CCA3",
        "number": 6
      }
    ],
    "total": 2,
    "size": 10,
    "current": 1,
    "orders": [],
    "searchCount": true,
    "pages": 1
  },
  "success": true
}
```

---

## 2. 查询模型报警统计

### 基本信息

```
Path:   /video-ai/v1/cv/findModelStatistic
        /cvApi/open/api/cv/findModelStatistic
        /open/api/cv/findModelStatistic
Method: POST / GET
描述:   返回当前对外暴露的模型列表及各模型的历史报警记录条数
```

三个路径等价，均使用统一鉴权。接口无请求参数，返回模型顺序与 `findModelPage` 一致，并受同一套 `openapi_exposed_algorithms` 白名单控制。

### 响应 data 字段

`data` 为数组，每个元素字段如下：

| 字段 | 类型 | 说明 |
|------|------|------|
| `version` | int | 版本号，当前固定 `0` |
| `createTime` | string | 模型创建时间；当前配置未保存该元数据，返回空字符串 |
| `updateTime` | string | 模型更新时间；当前配置未保存该元数据，返回空字符串 |
| `modelId` | string | 模型标识（即系统内部检测类型 key，如 `fire`） |
| `modelName` | string | 模型名称，如 `明火` |
| `modelDes` | string | 模型描述 |
| `modelType` | string | 模型类型编码，映射同 `findModelPage` |
| `warningCount` | int | 该模型对应的报警记录条数，统计全部历史记录 |

> `warningCount` 按 `records.json` 中的记录条数统计，不是目标框数量；没有报警记录的模型返回 `0`。

### 请求示例

```bash
curl -X POST "http://192.168.1.10:8111/video-ai/v1/cv/findModelStatistic"
```

### 响应示例

```json
{
  "requestId": "0d3a99b7-2f0e-4b56-9a1c-8f6d21e7c004",
  "code": 0,
  "state": 200,
  "msg": null,
  "timestamp": "1763958300000",
  "data": [
    {
      "version": 0,
      "createTime": "",
      "updateTime": "",
      "modelId": "fire",
      "modelName": "明火",
      "modelDes": "明火检测算法",
      "modelType": "fire_recog",
      "warningCount": 12
    },
    {
      "version": 0,
      "createTime": "",
      "updateTime": "",
      "modelId": "smoke",
      "modelName": "烟雾",
      "modelDes": "烟雾检测算法",
      "modelType": "smoke_recog",
      "warningCount": 5
    },
    {
      "version": 0,
      "createTime": "",
      "updateTime": "",
      "modelId": "helmet",
      "modelName": "未戴安全帽",
      "modelDes": "未戴安全帽检测算法",
      "modelType": "helmet_recog",
      "warningCount": 3
    },
    {
      "version": 0,
      "createTime": "",
      "updateTime": "",
      "modelId": "crowd_ge3",
      "modelName": "涉爆车间大于等于3人",
      "modelDes": "涉爆车间大于等于3人检测算法",
      "modelType": "crowd_ge3_recog",
      "warningCount": 1
    }
  ],
  "success": true
}
```

---

## 3. 查询报警列表

### 基本信息

```
Path:   /open/api/cv/findCvWarningPage（或 /cvApi/open/api/cv/findCvWarningPage）
Method: POST
描述:   多条件分页查询报警记录
```

### 请求参数（Body，x-www-form-urlencoded）

| 参数名 | 类型 | 必填 | 示例 | 说明 |
|--------|------|------|------|------|
| `size` | int | 否 | `-1` | 分页大小，`-1` 查询全部 |
| `current` | int | 否 | `1` | 当前页码，默认 `1` |
| `beginTime` | string | 否 | `2026-11-01` | 报警开始时间（含当日） |
| `endTime` | string | 否 | `2026-11-24` | 报警结束时间（纯日期时含当日全天） |
| `clearBeginTime` | string | 否 | `2026-11-20 12:16:06` | 销警开始时间（仅对已销警记录生效） |
| `clearEndTime` | string | 否 | `2026-11-24 12:16:06` | 销警结束时间 |
| `warningState` | string | 否 | `1` | 销警状态：`1` 未销警，`0` 已销警 |
| `cameraName` | string | 否 | `分拣车间` | 监控名称，支持模糊查询 |
| `cameraIdList` | string | 否 | `cam_01,cam_02` | 设备 ID 列表，逗号分隔 |
| `warningTypeList` | string | 否 | `fire_recog,sleep_recog` | 报警类型列表，逗号分隔 |

> 时间格式支持 `yyyy-MM-dd` 或 `yyyy-MM-dd HH:mm:ss`。
> 若指定了 `clearBeginTime`/`clearEndTime`，未销警的记录会被过滤掉。

### 响应 data 字段

分页外壳同「查询模型列表」。`records` 内字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | string | 报警记录唯一 ID |
| `cameraId` | string | 设备 ID |
| `cameraCode` | string | 设备编码（同 `cameraId`） |
| `cameraName` | string | 监控名称 |
| `warningType` | string | 预警类型编码，映射同 modelType |
| `warningContent` | string | 预警内容描述，如 `检测到明火` |
| `warningTime` | string | 预警时间 `yyyy-MM-dd HH:mm:ss` |
| `warningTimeEnd` | string | 预警结束时间（当前与 `warningTime` 相同） |
| `warningState` | string | 预警状态：`1` 未销警，`0` 已销警 |
| `clearTime` | string / null | 销警时间，未销警为 `null` |
| `imgUrl` | string | 报警快照图片地址（相对路径，拼接基础地址即可访问） |
| `policeType` | string | 警情类型编码，映射见下表 |
| `policeLeave` | string | 报警级别，固定 `2` |
| `warningValue` | string | 报警值（字符串，当前为目标框数量） |
| `warningNumber` | int | 预警次数（当前为目标框数量） |
| `warningRange` | string | 预警范围 JSON 字符串：`[ [框坐标数组...], [置信度数组...] ]`，无框为 `[]` |
| `warningPatrolType` | string | 巡检类型，固定 `0`（模型预警） |

**warningRange 格式说明**（与规范一致）：

```
"[[1267,546,1502,930],[241,593,472,846]],[0.905273,0.875]"
  → 第一个数组为目标框 [x1,y1,x2,y2] 列表（像素坐标）
  → 第二个数组为对应目标的置信度列表
```

**policeType 映射表：**

| 系统检测类型 | policeType | 说明 |
|--------------|-----------|------|
| `fire` | `SP008` | 明火 |
| `smoke` | `SP008` | 烟雾 |
| `uniform` | `SP001` | 工服 |
| `mask` | `SP002` | 口罩 |
| `cigarette` | `SP003` | 吸烟 |
| `sleep` | `SP004` | 睡岗 |

未在表中的检测类型默认返回 `SP008`。

### 请求示例

```bash
curl -X POST "http://192.168.1.10:8111/open/api/cv/findCvWarningPage" \
  -d "size=10" -d "current=1" \
  -d "beginTime=2026-11-01" -d "endTime=2026-11-24" \
  -d "warningState=1" -d "cameraName=分拣车间"
```

### 响应示例

```json
{
  "requestId": "0d3a99b7-2f0e-4b56-9a1c-8f6d21e7c002",
  "code": 0,
  "state": 200,
  "msg": null,
  "timestamp": "1763958100000",
  "data": {
    "records": [
      {
        "id": "7f3c9e2a1b8d",
        "cameraId": "cam_01",
        "cameraCode": "cam_01",
        "cameraName": "国经国康 分拣车间-东",
        "warningType": "fire_recog",
        "warningContent": "检测到明火",
        "warningTime": "2026-11-23 14:22:05",
        "warningTimeEnd": "2026-11-23 14:22:05",
        "warningState": "0",
        "clearTime": "2026-11-23 14:25:31",
        "imgUrl": "/cvApi/open/api/cv/warning/image/7f3c9e2a1b8d.jpg",
        "policeType": "SP008",
        "policeLeave": "2",
        "warningValue": "2",
        "warningNumber": 2,
        "warningRange": "[[[1267,546,1502,930],[241,593,472,846]],[0.905273,0.875]]",
        "warningPatrolType": "0"
      }
    ],
    "total": 1,
    "size": 10,
    "current": 1,
    "orders": [],
    "searchCount": true,
    "pages": 1
  },
  "success": true
}
```

### 拉取报警快照

报警记录中的 `imgUrl` 指向快照图片接口：

```
GET /cvApi/open/api/cv/warning/image/{报警ID}.jpg
```

返回 `image/jpeg` 图片；图片不存在时返回 `404`。

---

## 4. 查询报警数量

### 基本信息

```
Path:   /open/api/cv/findCvWarningNumber（或 /cvApi/open/api/cv/findCvWarningNumber）
Method: POST
描述:   统计今日 / 本周 / 本月 / 本季度 / 本年五个时间维度的报警条数
```

### 请求参数（Body，x-www-form-urlencoded）

| 参数名 | 类型 | 必填 | 示例 | 说明 |
|--------|------|------|------|------|
| `treeId` | string | 否 | — | 节点 ID。本系统为单租户部署，该参数当前不参与过滤，可忽略 |

### 响应 data 字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `todayWarningNumber` | int | 今日报警数量（今日 00:00:00 起） |
| `weekWarningNumber` | int | 本周报警数量（本周一 00:00:00 起） |
| `monthWarningNumber` | int | 本月报警数量（本月 1 日 00:00:00 起） |
| `quarterWarningNumber` | int | 本季度报警数量（季度首月 1 日 00:00:00 起） |
| `yearWarningNumber` | int | 本年报警数量（本年 1 月 1 日 00:00:00 起） |

### 请求示例

```bash
curl -X POST "http://192.168.1.10:8111/open/api/cv/findCvWarningNumber"
```

### 响应示例

```json
{
  "requestId": "0d3a99b7-2f0e-4b56-9a1c-8f6d21e7c003",
  "code": 0,
  "state": 200,
  "msg": null,
  "timestamp": "1763958200000",
  "data": {
    "todayWarningNumber": 1,
    "weekWarningNumber": 5,
    "monthWarningNumber": 18,
    "quarterWarningNumber": 46,
    "yearWarningNumber": 132
  },
  "success": true
}
```

---

## 附录：与对接文档 2.3.9 的差异说明

| 项目 | 状态 | 说明 |
|------|------|------|
| 请求方式 | 放宽 | 规范要求 POST，本系统 POST/GET 均可 |
| Content-Type | 放宽 | 规范要求 form-urlencoded，本系统兼容 JSON 与查询参数 |
| `findCvWarningPage` 的 `ifShield` 参数 | 不支持 | 本系统无"屏蔽报警"概念，传参将被忽略 |
| `findCvWarningPage` 的 `treeId` 参数 | 不参与过滤 | 单租户部署，无组织树，传参将被忽略 |
| 响应中的审计/扩展字段 | 不返回 | 规范示例中的 `version/createUser/createTime/updateTime/enterpriseName/longitude` 等字段本系统不返回（其示例值均为 null，不影响业务） |
| 报警快照接口 | 额外提供 | 规范外能力，用于对端拉取报警图片 |
| `findModelStatistic` | 额外提供 | 规范外能力，返回各模型历史报警记录条数 |

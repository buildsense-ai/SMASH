# gateway：归档评测套件重跑模型路由

[English](README.md)

[`router.py`](router.py) 用于替代原始归档评测所使用的内部私有模型网关。归档运行脚本会将所有模型请求发往套件登记端口上的计费代理（`p1-live-eval/longmemeval/proxy_hdr.py`）；计费代理记录花费账本后，统一转发至该兼容 OpenAI 接口的本地路由：

```
harness  ->  proxy_hdr.py :<套件端口>  ->  router.py :3510  ->  模型服务商 API
```

仅依赖 Python 标准库，仅监听 `127.0.0.1`，不记录请求或响应正文日志。

## 离线重放（无需密钥，`$0` 成本）

```bash
python3 -I reproduce/gateway/router.py --replay artifacts/model-calls/v13-unified.tar.gz
```

按 `(模型别名, 规范化消息 SHA-256)` 直接从归档调用记录中返回响应；不在归档中的 prompt 返回 HTTP `404`。运行 `python3 -I reproduce/run.py wire v13` 可端到端走通整条链路：自动拉起路由与计费代理，经 HTTP 执行 `unified.py all` 与 `analyze`，并校验全部 `2,175` 次请求命中归档且分析输出与已提交报告逐字节一致。

## 在线重跑（使用自有 API 密钥）

1. 将 [`router.example.json`](router.example.json) 复制为 `my-router.json`，将各别名映射到对应服务商的模型 ID：

   | 归档别名 | 论文对应模型 | 使用该别名的归档套件 |
   |---|---|---|
   | `deepseek/deepseek-flash` | `DeepSeek-V4.1-Flash` | `v10`、`v11`、`v12`、`v13` |
   | `zai/glm-5.3` | `GLM-5.3` | `v10`、`v11`（已登记运行） |
   | `zai/glm-5.4` | `GLM-5.4` | `v13`（`SMASH-Conformance`，§4.4 表 6）、`v11` 复现 |

   `drop_params` 用于剔除目标服务商不支持的请求字段（套件默认发送 `temperature`、`seed`、`max_tokens`、`response_format`、`reasoning_effort`）；`set_params` 用于补充或覆盖字段。
2. 导出 `api_key_env` 中配置的环境变量（如 `DEEPSEEK_API_KEY`、`ZHIPU_API_KEY`）。
3. 启动评测套件：

   ```bash
   python3 -I reproduce/run.py live v13 runs/v13 --config my-router.json --smoke   # 先跑少量冒烟调用
   python3 -I reproduce/run.py live v13 runs/v13 --config my-router.json           # 跑完整套评测
   ```

   `live` 会在 `runs/v13` 下搭好原始目录结构，提示历史运行花费并在发起调用前征求确认，随后启动本路由与计费代理，依次执行 `unified.py selfcheck`、`smoke`、`all`、`analyze`，并将新结果与已提交分析逐项比对后写入 `runs/v13/compare_v13.json`。中断后重跑同一命令即可从本地缓存断点续跑；`run.py setup` 可仅生成目录并打印手动分步命令。

按套件登记单价计，原始 `v13` 运行约耗费 `$7.53`（`v10`：`$2.50`，`v11`：`$2.24`，`v12`：`$1.48`）。由于云端模型 ID 背后的权重会随时间更新（归档 `v10`/`v11` 的 `FAILURE-MODES.md` 已记录跨日漂移），在线重跑应检验效应方向与统计显著性结论一致，而非要求原始计数逐题相同。

## 评测其他模型

在 `my-router.json` 中将任一别名指向任意兼容 OpenAI 接口的模型端点（例如将 `deepseek/deepseek-flash` 指向待测模型），即可在保持请求参数（`temperature=0`、`seed=0`、JSON 输出）完全不变的前提下运行整套测试；汇报时请按 `v13` `FAILURE-MODES.md`（P6）注明为协议外模型替换评测。

## 零成本演练完整 `live` 链路

可用另一个重放模式的 `router.py` 充当上游模型服务商，从而在无任何 API 密钥的条件下完整演练 `live` 流程：

```bash
python3 -I reproduce/gateway/router.py --replay artifacts/model-calls/v13-unified.tar.gz --port 3581 &
# my-router.json: 所有别名配置为 {"base_url": "http://127.0.0.1:3581/v1", "model": "<该别名>",
#                                "api_key_env": "任意已设置环境变量"}
python3 -I reproduce/run.py live v13 runs/v13-replay --config my-router.json --yes
```

由于不同套件间存在共享 prompt，每次请仅挂载单个套件的归档包。该方式可逐字节复现 `v13` 与 `v11`（`v10` 所有评测结果完全一致，仅少了原始账本中的 6 次临时 HTTP 重试记录；`v12` 因多个实验臂发送了相同选择 prompt，无法通过无状态 HTTP 区分来源重放）。

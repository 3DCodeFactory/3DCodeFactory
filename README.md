# BlenderWorld · Qwen3.8-27B Base · 223 题

评审模型为 GPT-5.6 Terra。根据 [BlenderWorld 官方计分规则](https://github.com/QwenLM/BlenderWorld/blob/dd4f3571faed4ed45cc720ac94835534b9f67836/README.md#L103)，模型未按要求提交指定交付物的题目计 0 分。

| 范围 | 题数 | 均分 |
|---|---:|---:|
| 全部 | 223 | 53.02 |
| 文本 | 78 | 53.78 |
| 多模态 | 145 | 52.61 |

## 复算分数

下载解压后，在本目录运行 `python3 verify.py` 即可校验文件并复算分数。脚本仅使用 Python 标准库。全量均分为 `scores.csv` 中全部 223 题的 `score_for_223` 算术平均值，保留两位小数。

## 配置与日志

- `settings.json` 记录推理和评审配置，包括 Claude Code 2.1.220、Blender 4.2.10、256K 上下文及采样参数。
- `run_log.jsonl` 记录每题的运行结果和轮数。轮数取自客户端的 `num_turns`。
- `actions.csv` 记录脱敏后的工具调用摘要。
- `terra_log.jsonl` 记录 GPT-5.6 Terra 的评分明细。可通过 `task_id` 和 `submission_sha256` 与运行记录对应。

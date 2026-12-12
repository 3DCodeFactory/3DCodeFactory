# BlenderWorld · Qwen3.8-27B Base · 223 题

下载解压，在本目录运行 `python3 verify.py` 即可检查文件、对应关系和分数。脚本只使用 Python 标准库。

## 如何复算 53.02

在 `scores.csv` 对全部 223 行的 `score_for_223` 求均值。每道有效题取 rubric 与 dimension 的算术平均，最终报告保留两位小数。

| 范围 | 题数 | 均分 |
|---|---:|---:|
| 全部 | 223 | 53.02 |
| 文本 | 78 | 53.78 |
| 多模态 | 145 | 52.61 |

生成模型是 Qwen3.8-27B Base。GPT-5.6 Terra 对已有交付物进行复评。早期的 DeepSeek Flash 评审分数不参与上表计算。根据 [BlenderWorld 计分规则](https://github.com/QwenLM/BlenderWorld/blob/dd4f3571faed4ed45cc720ac94835534b9f67836/README.md#L103)，缺失或失败的提交记 0 分，仍保留在分母中。12 题在交付或评测检查中失败，未进入复评（4 题提交包根目录缺少 final.blend，6 题视频解析或采样失败，2 题未取得要求的渲染图）。另有 1 题 bw_0142 在评审环境启动时遇到 HTTP 504，汇总时也计 0。后者属于评测端故障。以上各题的 valid_score 留空，score_for_223 为 0。

## 运行与日志

- `settings.json` 记录主要配置。Claude Code 2.1.220，Blender 4.2.10，256K 上下文，单次最多输出 65,536 tokens。模型 revision 来自项目锁文件。初始整题时限为 4 小时，执行中取消了该限制。
- 每题只保留一次最终运行。76 题因时限调整或运行故障有替换记录，按登记的替换运行取值，未按分数择优、拼接旧日志或合并分数。
- `run_log.jsonl` 含 223 条脱敏终态记录。每题均记录到 end_turn。num_turns 来自客户端终态，时长和输出 token 数仅在对应原生日志有一致的完整结果时列出。
- `terra_log.jsonl` 收录 210 条有效评分记录。用 task_id 和 submission_sha256 对应生成记录与评审记录。
- `actions.csv` 是工具调用事件摘要。164 题为 native_result，53 题为 native_partial，6 题为 relay。native_result 表示存在匹配的客户端结果行，native_partial 表示客户端记录不完整，relay 表示由同一次运行中保留的服务响应按时间整理。消息序号只对应该来源中能读到的消息，可能包括额外请求。单条消息可有多个工具调用。returned 仅表示收到了未标错的工具返回，unconfirmed 表示未匹配到返回。关键词仅反映参数中出现的字串。
- 已省略原始对话、思考内容、具体工具参数及返回正文、内部路径和服务地址。SHA-256 用于关联记录和检查文件完整性，不能单独证明实际加载的权重。该包支持核算，未包含模型和工程文件。

# 学生学业预警推理系统 - 运行说明

## 一、系统简介

本系统以"高校学业预警"为行业案例，演示知识表示与推理技术的完整落地流程。
系统覆盖三类推理方法：**归结演绎推理（确定性）**、**D-S 证据理论（不确定性）**、
**贝叶斯网络（不确定性）**，其中确定性推理采用一阶谓词逻辑 + 归结原理实现，
并给出"优化前后"的量化对比（迭代次数 / 搜索空间 / 运行时间）。

## 二、环境要求

- Python 3.7 及以上版本（核心推理模块除 Flask 外无任何第三方依赖）
- Web 界面需要 Flask：`pip install -r requirements.txt`（或使用已含 Flask 的 Anaconda 解释器）

## 三、文件结构

```
student_warning_system/
├── main.py                  # 原三方法主程序入口（命令行推理演示 + 优化前后对比）
├── app.py                   # Flask Web 界面后端（复用现有推理模块，只读展示）
├── data/                    # 数据层（命名空间包，无 __init__.py）：students / warnings / bayesian / kg / qa
├── resolution_engine.py     # 方法一：归结演绎推理引擎（一阶逻辑 + 归结原理 + 优化器）
├── uncertainty_reasoning.py # 方法二：不确定性推理（D-S 证据理论，多源证据融合）
├── bayesian_network.py      # 方法三：不确定性推理（贝叶斯网络，从训练数据学 CPT 做后验推断）
├── search/                  # 新作业 R2：graph / state / bfs / astar / mcts（三套搜索内核）
├── optimize/                # 新作业 R3：ga.py（遗传算法优化启发式权重）
├── llm/                     # 新作业 R4：assist.py（LLM 评估器 + D-S 多视角融合 reward）
├── ml/                      # 新作业 R5：path_value_clf.py（路径价值贝叶斯分类器，融 BN）
├── expert/                  # 新作业 R5：rules.py（专家规则，预警结论转搜索剪枝/降权）
├── run_r2_r3.py             # R2/R3 自检脚本（不依赖 Flask）：搜索内核对比 + GA 优化
├── run_r4.py                # R4 自检脚本：三接口 + 抗幻觉对照 + 注入 A*/MCTS 演示
├── run_r5.py                # R5 自检脚本：路径价值评估器 + 专家规则注入 R2 演示
├── 方案.md                   # 完整融合方案（R1–R7 分解 + 融合架构 + 目录 + 阶段）
├── templates/               # Web 界面 HTML 模板（layout / dashboard / student_detail / compare）
├── static/                  # Web 界面前端资源（style.css / app.js / graph.js）
├── requirements.txt         # Web 界面依赖（仅 flask）
├── run.bat                  # Windows 一键启动脚本（使用 Anaconda 解释器）
└── readme.md                # 本文件
```

## 四、运行方法（命令行演示）

```bash
cd student_warning_system
D:\anacoda\python.exe main.py
```

依次输出：
1. 方法一：归结演绎推理（5 名学生预警判定 + 证明路径 + 优化前后指标）
2. 确定性推理优化前后对比（迭代 / 搜索空间汇总与压缩比）
3. 方法二：D-S 证据理论（4 证据源融合，输出 Bel / Pl / pignistic）
4. 方法三：贝叶斯网络（从训练数据学 CPT，输出后验 P(等级|证据)）
5. 三种方法结论一致性汇总

## 五、归结演绎推理（确定性）要点

`resolution_engine.py` 把预警规则与学生事实表示为一阶谓词逻辑子句集，对"该生属于
某预警等级"这一结论取反后做**反证法归结**：若导出空子句 □，则原结论得证。

| 任务要求 | 对应模块 / 函数 | 说明 |
|---------|----------------|------|
| 逻辑公理 / 推理规则 / 归结原理 / 公式推导 | 模块文档 + `resolve()` / `unify_literals()` | 文字互补 + MGU 合一 + 归结式 |
| 一阶谓词逻辑知识库 | `build_kb()` / `RULES` / `_attr_predicates()` | 7 条一阶规则 + 5 名学生实例化事实 |
| 算法实现 + 推理路径 / 步骤 / 结果 | `prove()` | 优化版（支持集 + 单位优先 + 重言式消去） |
| 核心特性分析（完备性 / 可靠性 / 适用 / 缺陷） | 模块头部文档 | 反证法完备且可靠；非单调、不处理不确定数据、最坏组合爆炸 |
| 优化前后对比（迭代 / 时间 / 搜索空间） | `optimization_compare()` | 基础版穷举 vs 优化版，量化压缩比 |
| Web 证明树可视化 | `proof_to_graph()` + `/api/proof/<学号>` | 反证法证明树（SVG 渲染） |

优化策略：① 支持集策略(Set-of-Support) ② 单位优先(Unit Preference) ③ 重言式消去。
实测整体迭代次数约压缩 **50×**、搜索空间约压缩 **8.9×**。

## 六、两种不确定性推理方法概览

### D-S 证据理论（uncertainty_reasoning.py）
- 知识形式：多证据源的基本信度分配（mass）
- 推理方式：Dempster 组合规则融合 → 信度 Bel / 似真度 Pl / pignistic 概率
- 优点：可量化不确定性、可表达"无知"、多源融合抗噪
- 缺点：证据源 mass 需人工设定、高冲突证据处理难

### 贝叶斯网络（bayesian_network.py）
- 知识形式：有向图（等级→绩点/缺勤率/挂科/趋势）+ 条件概率表 CPT
- 推理方式：从 `data.py` 的 `BAYESIAN_TRAINING_RECORDS`（60 条历史样本）学出先验与似然，用贝叶斯公式求后验 P(等级|证据)
- 优点：概率语义清晰、可从数据学习参数、输出完整后验分布
- 缺点：需足够训练数据、朴素假设（证据条件独立）可能失真

## 七、Web 界面

### 运行方式

**方式一：双击启动（推荐，Windows）**
直接双击项目目录下的 `run.bat`，自动用已安装 Flask 的 Anaconda 解释器启动，
浏览器打开 http://127.0.0.1:5000 即可。

**方式二：命令行**
```bash
pip install -r requirements.txt
cd D:\student_warning_system
D:\anacoda\python.exe app.py
# 注意：本机自带的 python 没有 Flask，请勿直接 `python app.py`
```
> 启动后该命令行窗口需保持打开，关闭即停止服务。

### 页面说明

| 页面 | 地址 | 内容 |
|------|------|------|
| 总览 | `/` | 5 名学生预警等级统计、三种方法一致性（含差异学生列表）、学生列表（归结演绎 / D-S / 贝叶斯三列） |
| 学生详情 | `/student/<学号>` | 成绩、归结演绎证明路径与优化前后对比、归结证明树（SVG）、D-S 证据融合、贝叶斯网络后验 |
| 方法对比 | `/compare` | 归结演绎 vs D-S vs 贝叶斯结果对照、三方法优缺点与适用场景 |

### 实现说明
- `app.py` 直接 `import` 并调用现有 `resolution_engine` / `uncertainty_reasoning` / `bayesian_network` / `data` 模块，**未改动核心推理算法**，仅做只读展示。
- 证明树数据由 `/api/proof/<学号>` 返回（节点 + 边 + 坐标），前端 `static/graph.js` 用 SVG 渲染。
- 前端为纯 HTML/CSS/原生 JS，不引入任何前端框架或第三方 JS 库。

## 八、新作业：知识图谱多跳推理搜索（R2–R5 融合升级）

在原有三方法之外，新增「大模型推理路径搜索」作业模块，复用同一份学生学业数据，
构成「规则专家 + 学习评估器 + LLM 评估 + 启发搜索」混合推理智能体。完整设计见 `方案.md`。

- R2 状态空间与搜索内核：BFS / A* / MCTS（`search/`），支持 free / typed 双模式。
- R3 启发函数与遗传算法优化（`search/heuristic.py`、`optimize/ga.py`）。
- R4 LLM 辅助评估（`llm/assist.py`）：`validate_action` / `score_path` / `explain` 三接口，
  模型**只给评估值、绝不输出答案实体**（provider 输出在接口层强制净化）；
  三个维度的打分各作一条 D-S mass 证据，复用 `uncertainty_reasoning` 的 Dempster 组合
  得到综合可信度（融合点 2）。默认 `MockProvider` 离线可跑、结果可复现，并提供
  「冲突归未知 + 疑似幻觉源折扣」抗幻觉机制；`OpenAICompatibleProvider` 可接真实
  LLM（阿里云百炼 MaaS 专属部署，见下方「R4 接真实 API」）。
- R5 路径价值贝叶斯分类器（`ml/path_value_clf.py`，融 BN）+ 专家规则（`expert/rules.py`，融预警结论），
  以**解耦注入**方式接入 A*（价值 tie-break）与 MCTS（专家剪枝），默认不破坏原搜索正确性。
  R4 复用同一批注入点（A* `value_net`、MCTS `policy`），并新增可选 `reward_fn` 做 reward 塑形
  （未命中链奖励恒为 0、不触发评估；命中链按 D-S 可信度给连续奖励）；
  R4 与 R5 可经 `CompositePolicy` 叠加。

运行自检（无需 Flask，使用已含依赖的 Anaconda 解释器）：

```bash
cd student_warning_system
D:\anacoda\python.exe run_r2_r3.py --quick   # R2/R3：搜索内核对比 + GA 优化，约 2 秒
D:\anacoda\python.exe run_r4.py             # R4：三接口 + D-S 抗幻觉对照 + 注入 A*/MCTS
D:\anacoda\python.exe run_r5.py             # R5：路径价值评估 + 专家规则注入 R2 演示
```

`llm/assist.py` 也可单独运行（`D:\anacoda\python.exe llm/assist.py`）查看三接口简版演示。

R4 接真实 API（阿里云百炼 MaaS 专属部署）

默认自检全程离线、不消耗 token（为的是结果可复现，不是网络不通）。真实模型用
百炼 MaaS 专属部署，端点与模型 code 已内置为默认值：

```
base URL : https://llm-6lf2g6hiwn653y3o.cn-beijing.maas.aliyuncs.com/compatible-mode/v1
模型 code: deepseek-v4-pro-0813
```

所以 PowerShell 里只需设一个密钥即可运行（密钥不写进源码、不打印明文、不落盘）：

```powershell
$env:LLM_API_KEY = "sk-1234567890abcdef"
D:\anacoda\python.exe run_r4.py --live
```

`sk-...` 是示例串，请把双引号里整段换成控制台复制的真实 API Key；引号保留，
尖括号 `< >`、中文说明、空格、换行都不要（尖括号只是文档里的占位符，不是要填的内容）。
若返回 401：`No API-key provided.` 说明密钥没传进去（检查是否在同一 PowerShell 窗口设置），
`Invalid API-key provided. (invalid_api_key)` 说明 Key 不被接受——百炼 Key 按地域/业务空间
绑定，这个 `cn-beijing` 专属域名要用同一业务空间、北京地域、按量计费方案下创建的 Key。

base URL 会自动补全 `/chat/completions`（直接 POST base 会 404，已实测）。
当前模型 `deepseek-v4-pro-0813` 属百炼 DeepSeek-V4 系列，**自身默认开启思考**，
`enable_thinking` 支持 `true/false`，推理力度可用 `reasoning_effort`（low/high/max）调。
代码默认**不传任何私有思考参数**，让模型按自身默认运行，避免换部署时踩参数校验；
需要显式控制时设 `$env:LLM_ENABLE_THINKING`（`0` 关 / `1` 开 / `none` 不传），
想省 token 设 `$env:LLM_REASONING_EFFORT = "low"`。
思考内容可能出现在 `reasoning_content` 而非 `content`，解析层已做兜底：
`content` 为空自动改从 `reasoning_content` 抽取评估 JSON，并跳过 `<think>` 段与
思考过程里的示例 JSON。

其它可覆盖变量：`LLM_ENDPOINT`、`LLM_MODEL`、`LLM_REASONING_EFFORT`（low/high/max）、
`LLM_TIMEOUT`（默认 60 秒，思考模式下单次生成 reasoning 较慢，可调大）、
`LLM_INSECURE=1`（仅当端点使用自签证书导致 `CERTIFICATE_VERIFY_FAILED` 时用，
会关闭 TLS 校验，正常情况不要开启）。实测该端点 TLS 直连正常，无需任何证书或
代理设置。若用本地 Ollama，把 `LLM_ENDPOINT` 设为
`http://127.0.0.1:11434/v1/chat/completions` 即可，同样无需密钥。

`--live` 会打印真实三维打分、D-S 融合结果、A* 注入效果、HTTP 调用次数与耗时，
以及**服务端 usage 汇总的 token 用量**（输入 / 输出 / 思考 token）；配置不全或请求失败
会给出中文诊断并以非零码退出，不会静默退回 mock。模型仍只回三个维度的数值，
请求体只含三元组序列、不含答案实体。

一次完整 `--live` 固定发 **14 次**请求（3 条评估路径 + Q1 的 A* 注入 11 次，
相同路径走 `LLMAssistant._cache` 不再计费）。2026-11-09 真实 API 实测用量：
**输入 2122 | 输出 5262 | 合计 7384 token，其中思考 4757（占输出 90%）**（旧部署
qwen3.8-2.4t-a95b 实测；换用 deepseek-v4-pro-0813 后需重新计量，可先设
`$env:LLM_REASONING_EFFORT = "low"` 降低思考力度），
单次约 152 输入 / 376 输出，末次耗时 7.5 秒。成本大头是思考模式产生的
reasoning token（约 340/次）与 14 次调用次数，最终答案 JSON 本身只有 25~45 token/次。
不带 `--live` 的普通 `run_r4.py` 全程离线 mock，消耗 0 token。

说明：新作业走 `run_r2_r3.py` / `run_r4.py` / `run_r5.py` 与原有 `main.py` / `app.py` 互不污染；原有三法预警结论保持历史一致。

# 知识图谱多跳问答搜索

## 一、项目简介

在一份自建的课程领域知识图谱上，把 2~4 跳问答建模成状态空间搜索，实现 BFS / A* / MCTS 三套内核，用遗传算法优化启发函数 h(n)，引入 LLM 作为搜索辅助（只给节点评估值），叠加「规则专家系统 + 学习评估器 + 启发搜索」混合架构，并做四指标对比实验与三段式分析。

- 图谱与问答：`data/kg.py`（677 三元组 / 240 实体 / 9 关系）、`data/qa.py`（Q1~Q10 人工设计 + S01~S12 按真实学生抽样自动生成，共 22 条，2/3/4 跳）；图谱学生从 4424 名真实学生中分层抽样接入 35 名，其中 14 名为问答起点
- 预警数据：`data/students_real.json`（4424 名真实学生，UCI #697）、`data/students.py`
- 默认全程离线 `MockProvider`，0 token、结果可复现；`--live` 才请求真实 LLM
- 交付物：代码、`/kg` Web 演示页、以及 `results/` 下三个重点输出文件夹（见第七节）

## 二、环境要求

- Python 3.7+，核心模块除 Flask 外无第三方依赖
- Web 界面需要 Flask：`pip install -r requirements.txt`

## 三、运行方法

```bash
cd D:\student_warning_system

python generate_deliverables.py          # 生成三个重点交付物到 results/（见第七节）
python generate_deliverables.py --quick  # 快速回归（GA 8 代 / 随机 400 组）
python app.py                            # Web 演示，浏览器打开 http://127.0.0.1:5000/kg
python experiments.py --live             # 启用真实 LLM（需 LLM_API_KEY）
```

- `generate_deliverables.py` 是**唯一的交付物生成入口**：它跑完整实验（与 `/kg` 演示页逐位一致），把 GA 优化报告、对比实验与分析报告、搜索树 SVG 与失败案例分析落到 `results/`。
- `experiments.py` 是实验主流程（对比实验 + 三段式分析 + 可选真实 LLM），`eval/` 与 `viz/` 是其底层的评价与可视化模块。
- 若默认解释器未安装 Flask，先 `pip install -r requirements.txt`，或本机已装依赖的解释器直接 `python app.py`（Windows 也可双击 `run.bat`）。

## 四、目录结构

```
student_warning_system/
├── app.py                   # Flask 后端：三法总览 / 学生详情 / 方法对比 / 数据集 / /kg
├── experiments.py           # 实验主流程：对比实验 + 三段式分析（含 --live 真实 LLM）
├── generate_deliverables.py # 交付物唯一入口：生成 results/ 三个重点输出
├── data/students_real.json  # 4424 名真实学生（由 tools/ 脚本从 Excel 生成）
├── data/students.py         # STUDENTS（4424 真实）+ KG_STUDENTS（35 名接入图谱）
├── data/warnings.py         # 5 级等级定义（唯一定义）
├── data/kg.py, qa.py        # 图谱三元组 / 22 条多跳问答（唯一数据源）
├── tools/import_students_xlsx.py  # Excel → JSON 的导入脚本（字段映射 + 缺字段补齐）
├── search/                  # 状态空间与三套内核：state / graph / bfs / astar / mcts / heuristic
├── optimize/ga.py           # 遗传算法优化 h(n) 的四维权重
├── llm/assist.py            # LLM 三项职责 + D-S 证据融合 + provider 契约
├── ml/path_value_clf.py     # 由成功/失败路径样本训练的路径价值分类器
├── expert/rules.py          # 轻量专家规则（硬剪枝 / 降权）
├── eval/                    # 评价与交付层
│   ├── metrics.py           # 四指标口径（L1/L2/L3、扩展节点、步数、冗余路径）
│   ├── report.py            # 三段式分析（现象/机制/证据/边界/结论）
│   ├── failure_cases.py     # F1~F4 + 偏差 + 口径风险案例
│   ├── deliverables.py      # /kg 页面数据层（统一来自 experiments.collect_silent()）
│   └── problems.py          # 题目 → 搜索问题的编码（口径唯一来源）
├── viz/search_tree_viz.py   # 搜索树记录器与 SVG 渲染；cases/ 为生成的 4 个样例
├── results/                 # ★ 三个重点输出（generate_deliverables.py 生成）
│   ├── 02_启发函数GA优化/     #   重点一：GA 优化 h(n) 报告
│   ├── 05_对比实验与分析/     #   重点二：四指标对比 + 三段式分析
│   └── 06_输出物_搜索树与失败案例/  # 重点三：4 个搜索树 SVG + 失败案例分析
├── templates/kg.html        # /kg 演示页
├── templates/dataset.html   # 数据集口径页（来源 / 分布 / 交叉表 / 字段映射）
├── static/kg.css            # /kg 演示页样式
└── readme.md                # 本文件
```

## 五、核心模块与实现落点（对应作业要求 1~6）

| 作业要求 | 实现落点 |
|----------|----------|
| 1 状态空间建模 + BFS / A* / MCTS | `search/state.py`（State = 当前实体 / 已走三元组 / 剩余跳数）、`search/graph.py`、`bfs.py`、`astar.py`、`mcts.py`；终止条件为到达目标或跳数耗尽 / 无合法动作 |
| 2 h(n) + GA 优化 | `search/heuristic.py`：`h = w1·dist + w2·type_penalty + w3·hub + w4·rel_penalty`；`optimize/ga.py`：锦标赛选择、BLX-α 交叉、高斯变异、精英保留，适应度 = 成功率 − α·扩展比 − β·步数比；13 题训练、9 题留出（train/val 按题号标记，见 `eval/problems.py`） |
| 3 LLM 三项职责 | `llm/assist.py`：动作合法性校验 / 路径 reward 打分 / 推理自然语言解释，三项都由 provider 只回「维度 → (评分, 置信度)」数值；模型不输出答案、实体或自由文本 |
| 4 ML + 专家系统 | `ml/path_value_clf.py`（成功/失败路径样本训练 P(SUCCESS)）+ `expert/rules.py`（高风险分支硬约束），以解耦注入方式接入 A* 的 `value_net` 与 MCTS 的 `policy` |
| 5 对比实验与分析 | `eval/metrics.py` + `eval/report.py` + `experiments.py`：答案准确率（L1/L2/L3）、平均扩展节点数、推理步数、冗余路径占比；三段式讨论启发式效率、GA 收益与过拟合、LLM 引导与幻觉失效 |
| 6 输出物 | 代码、`/kg` Web 演示页、`results/06_输出物_搜索树与失败案例/` 的 4 个搜索树 SVG + 失败案例分析 |

### LLM 三项职责的硬契约

`provider` 的三个方法都只回数值评估值，任何含答案 / 实体 / 自由文本语义的字段都会被 `_sanitize_scores()` 拒绝；输入只有已走三元组（动作校验额外给一个候选动作），不传 goal。

| 职责 | 入口 | 维度 | 融合与放行 |
|------|------|------|------------|
| ① 动作合法性 | `evaluate_action()` / `LLMActionPolicy` | legality / type_fit / progress | D-S 融合成 legality，再与「关系类型签名 + 三元组 ∈ 图谱」的符号硬约束取交集才放行 |
| ② 路径 reward | `score_path()` / `score_node()` | logic / concise / relevance | 融合成综合可信度，经 `__call__` 注入 A* tie-break、经 `reward()` 注入 MCTS |
| ③ 自然语言解释 | `explain_detail()` / `explain()` | clarity / grounding / sufficiency | 本地模板把数值与 path 内三元组渲染成文本，并给出 `no_answer_leak` 判定 |

## 六、Web 演示页 `/kg`

```bash
pip install -r requirements.txt
python app.py
# 浏览器打开 http://127.0.0.1:5000/kg
```

`/kg` 页面包含任务要求对照、状态空间定义、四指标主表、三段式分析、GA / 消融 / 抗幻觉表、4 个搜索树 SVG、失败案例。数据来自 `eval/deliverables.build_dashboard()`，它内部调用 `experiments.collect_silent()`，与 `python experiments.py` 控制台逐位一致；进程内缓存一次，刷新不重跑实验。

`/kg/case/<文件名>` 以白名单方式返回 `viz/cases/` 下的 SVG，防路径穿越。前端为纯 HTML/CSS，无第三方 JS 框架。

## 七、交付物（三个重点输出）

`python generate_deliverables.py` 把作业重点对应的输出物落到 `results/`：

| 文件夹 | 对应重点 | 内容 |
|--------|----------|------|
| `results/02_启发函数GA优化/` | 作业要求 2（GA 优化 h(n)） | `GA优化报告.md`：最优权重、适应度 vs 随机搜索上限、训练/留出集固定 h vs GA-h、预注册判定结论 |
| `results/05_对比实验与分析/` | 作业要求 5（对比实验） | `对比实验报告.md`：四指标主表、启发式消融、三段式分析（启发式效率 / GA 收益与过拟合 / LLM 引导与幻觉失效） |
| `results/06_输出物_搜索树与失败案例/` | 作业要求 6（输出物） | 4 个搜索树 SVG（BFS vs A*、f=g+h、MCTS 树、失败路径对照）+ `失败案例分析.md` |

核心实验数值（typed 22 题，平均扩展节点）：BFS 12.59 / A*(h=0) 19.95 / A*(固定 h) 7.64 / A*(GA-h) 7.27 / MCTS 7.39；GA 最优权重 (1.92, 0.10, 1.10, 0.89) 与 2000 组随机搜索到达同一上限（0.5152）。以上数字以 `results/` 内生成的报告为准。

## 八、学业预警页与真实数据集

```bash
python app.py
# 总览      http://127.0.0.1:5000/           （4424 人，分页 50/页，可按等级/专业/关键字筛选）
# 学生详情  http://127.0.0.1:5000/student/U00001（三法结论 + 归结证明树 + D-S 证据 + BN 后验）
# 方法对比  http://127.0.0.1:5000/compare
# 数据集    http://127.0.0.1:5000/dataset     （来源、分布、口径交叉表、字段映射）
```

数据来源：`Predict Students' Dropout and Academic Success`（UCI #697，4424 名学生、17 个专业、CC BY 4.0）。原始 Excel 由 `tools/import_students_xlsx.py` 转成 `data/students_real.json`，映射规则与缺字段补齐口径全部写在导出文件的 `meta` 里，页面上也逐条列出：

| 项目字段 | 来源 / 补法 |
|----------|-------------|
| `gpa` | 两学期平均分 ÷ 5（0~20 分制 → 4.0 制，10 分及格 ↔ 2.0） |
| `failed_courses` | 二学期未通过门数（最近学期）；两学期合计另存 `failed_courses_total` |
| `failed_credits` | 课程目录学分求和（原表无学分，按专业课程目录补齐） |
| `absence_rate` | 0.6×(1−二学期通过率) + 0.4×未参加考核占比（原表无考勤） |
| `courses` | 按专业课程目录 + 学期均分 + 挂科门数还原，条数与挂科门数一致 |
| `name` | 源数据不含姓名，按学号确定性生成脱敏化名 |

`dataset_level`（原表按通过率/学期均分/欠费判的等级）与 `outcome`（辍学/仍在读/已毕业）只做口径对照与规则校验，绝不进入推理：`/dataset` 页给出两套口径的 5×5 交叉表（一致率约 50%）、以及「本项目等级 × 真实辍学率」（红色档 64.2% vs 正常档 7.1%）。

规模约定：4424 人全量跑一次归结证明要几分钟，因此 Web 端启动时只预计算**等级**（规则判档 + D-S 判决 + BN 判决，约 1.5 秒），归结证明与证据明细只在学生详情页按需计算并缓存。

知识图谱的学生节点同样只接一小批，避免 4424 人全量入图产生 5 万余条「学生-课程」边、把课程节点出度抬到数千而淹没 2~4 跳的动作空间：`data/students.py` 按 `dataset_level` 分层抽样 35 名真实学生（`KG_STUDENTS`），优先「信息工程」专业（其真实课程目录与图谱课程重合最多），学号、姓名、GPA、挂科门数、专业、标注档位全部来自真实数据。

真实数据的 `courses` 是各专业自己的课程目录，与图谱课程体系不同，因此按「公共基础 4 门 + 按标注档分轨」还原图谱口径的选课：真实同名课程直接采用真实分数，缺失课程按培养方案补齐、成绩按真实 GPA 折算，挂科门数把末尾几门压到不及格。该映射只用于构造多跳问答的搜索空间，不代表真实修课记录；原始课程目录完整保留在每个学生的 `source_courses` 里。两名 QA 锚点（Q1/Q6/Q8/Q10 与 Q4 的起点）的选课清单按题目覆盖固定，保证换学生后标准答案路径、关系序列与实验数值不变。接入后图谱 677 条三元组 / 240 实体 / 9 关系，最大出度仍为 16；22 道 typed 问答有 14 名学生作起点（2 名锚点 + S01~S12 抽样），其余 21 名仍是叶子。由于学生是纯源点（只可作搜索起点、不可被到达），每题的扩展/命中只由「关系序列 + 固定骨架」决定，与学生身份无关——Q1~Q10 在 12 名与 35 名图谱下逐题数值完全一致；主表随题集规模（22 道）变化，而非随图谱学生数变化。

## 九、真实 LLM（可选）

默认自检全程离线、0 token。要接真实模型，设置环境变量后运行 `python experiments.py --live`：

```powershell
$env:LLM_API_KEY = "<真实密钥>"
python experiments.py --live
```

可覆盖变量：`LLM_ENDPOINT`（base URL 会自动补全 `/chat/completions`）、`LLM_MODEL`、`LLM_TIMEOUT`、`LLM_ENABLE_THINKING`、`LLM_REASONING_EFFORT`、`LLM_INSECURE`（仅自签证书端点）。密钥不写进源码、不打印明文。解析层对 ````json` 围栏、`<think>` 段、中文维度名、`reasoning_content` 做了容错；请求失败会显式报错并弃权，不会静默退回 mock。`/kg` 页面固定使用离线 mock 口径，避免真实模型随机性污染演示数字。

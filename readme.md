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
├── ml/                      # 新作业 R5：path_value_clf.py（路径价值贝叶斯分类器，融 BN）
├── expert/                  # 新作业 R5：rules.py（专家规则，预警结论转搜索剪枝/降权）
├── run_r2_r3.py             # R2/R3 自检脚本（不依赖 Flask）：搜索内核对比 + GA 优化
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
构成「规则专家 + 学习评估器 + 启发搜索」混合推理智能体。完整设计见 `方案.md`。

- R2 状态空间与搜索内核：BFS / A* / MCTS（`search/`），支持 free / typed 双模式。
- R3 启发函数与遗传算法优化（`search/heuristic.py`、`optimize/ga.py`）。
- R5 路径价值贝叶斯分类器（`ml/path_value_clf.py`，融 BN）+ 专家规则（`expert/rules.py`，融预警结论），
  以**解耦注入**方式接入 A*（价值 tie-break）与 MCTS（专家剪枝），默认不破坏原搜索正确性。

运行自检（无需 Flask，使用已含依赖的 Anaconda 解释器）：

```bash
cd student_warning_system
D:\anacoda\python.exe run_r2_r3.py --quick   # R2/R3：搜索内核对比 + GA 优化，约 2 秒
D:\anacoda\python.exe run_r5.py             # R5：路径价值评估 + 专家规则注入 R2 演示
```

说明：新作业走 `run_r2_r3.py` / `run_r5.py` 与原有 `main.py` / `app.py` 互不污染；原有三法预警结论保持历史一致。

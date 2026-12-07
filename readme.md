# 学业预警问答系统（规则推理 + 知识图谱问答 → 对比式语义约束 RAG）

## 一、项目简介

同一份学业预警域数据上两条并行的技术线：

1. **学业预警规则推理（已交付）**：4424 名真实学生（UCI #697），三种推理方法——归结演绎（确定性）、D-S 证据理论（不确定性）、贝叶斯网络（不确定性）——判 5 级预警，配 Web 页面。
2. **知识图谱多跳问答（已交付）**：自建课程领域图谱（677 三元组 / 240 实体 / 9 关系），把 2~4 跳问答（22 条）建模成状态空间搜索，BFS / A* 两套内核，GA 优化启发函数 h(n)，LLM 只给节点评估值，叠加「规则专家 + 学习评估器 + 启发搜索」混合架构。
3. **迁移到对比式语义约束 RAG（进行中）**：任务从「判等级」换成「答问题」，判等级仍由规则引擎做、只用来生成标准答案。方案见 `docs/实现方案_对比式语义约束RAG.md`，**当前进度 = 步骤三（双语对比编码器）完成，dev 五项验收全过**。

| 迁移步骤 | 状态 |
| --- | --- |
| 1 清仓与语料层（语料 520 片段 + 问答集 420 题） | ✅ 完成 |
| 2 基线与指标（BM25 / MockGenerator / 14 个新指标） | ✅ 完成 |
| 3 双语对比编码器（dev nDCG@5 0.949 / MRR@10 0.950 / 无学号 R@5 0.952） | ✅ 完成 |
| 4 混合召回与重排 | 待做 |
| 5 门与校验 | 待做 |
| 6 实验编排与落盘 | 待做 |

## 二、环境要求

- Python 3.7+；Web 界面需 Flask，对比式编码器需 numpy：`pip install -r requirements.txt`
- 只有从 Excel 重新导入学生数据时才需要 pandas + openpyxl

## 三、运行方法

```bash
cd D:\Genshin Impact\student_warning_system

# —— 迁移步骤一：语料层与问答集（当前唯一可跑的验收）——
python -m data.corpus            # 生成 data/corpus.json（520 片段）并自检
python -m data.corpus --check    # 只校验：数量 / 噪声 / 别名 / 划分 / 可复现
python -m data.qa_rag            # 生成 data/qa_rag.json（420 题）并自检
python -m data.qa_rag --check    # 只校验：六类数量 / F 扰动 / 划分 / 可复现
python -c "import app"           # 旧页面导入链不断（验收项）

# —— 旧页面：学业预警总览 / 数据集 / 学生详情 ——
python app.py                    # http://127.0.0.1:5000/overview

# —— 步骤二 / 步骤三：基线、编码器 ——
python experiments.py --groups B                 # BM25 基线（mock，180 题）
python -m enc.dual_encoder --gradcheck           # 梯度数值对拍，不训练
python -m enc.dual_encoder --epochs 24           # 训练 + dev 五项验收，产出 encoder.npz/json
```

- `experiments.py` 是步骤二起的新实验唯一入口（`--groups A,B` / `--live` / `--tag`），旧对比实验主体与 `generate_deliverables.py` 已按步骤一删除；只有 `collect_silent()` 作为导入壳保留给 `eval/deliverables.py`，被调用时抛异常并指向新入口。
- `/kg` 演示页当前不可用：它的数据层 `eval/deliverables.py`（冻结）仍然依赖已下线的 `experiments.collect_silent()`，访问会 500；首页 `/` 目前重定向到 `/kg`，所以直接点首页会看到这张错误页，请走 `/overview`。步骤六把新实验入口接回后恢复。
- 若默认解释器未安装 Flask，先 `pip install -r requirements.txt`，或本机已装依赖的解释器直接 `python app.py`（Windows 也可双击 `run.bat`）。

## 四、目录结构

```
student_warning_system/
├── app.py                   # Flask 后端：总览 / 学生详情 / 数据集 / /kg（数据层待步骤六接回）
├── experiments.py           # 旧对比实验入口已下线，仅保留 collect_silent() 导入壳
├── data/                    # 数据层
│   ├── students_real.json   # 4424 名真实学生（tools/ 脚本从 Excel 生成）
│   ├── students.py          # STUDENTS（4424 真实）+ KG_STUDENTS（35 名接入图谱）
│   ├── warnings.py          # 5 级等级定义（唯一定义）
│   ├── kg.py, qa.py         # 图谱三元组 / 22 条多跳问答
│   ├── corpus.py            # ★ RAG 语料层：380 干净 + 140 噪声（步骤一）
│   ├── corpus.json          #   产物：520 条片段，doc 级划分 314/80/126
│   ├── qa_rag.py            # ★ RAG 问答集：A~E 320 题 + F 反事实 100 题（步骤一）
│   ├── qa_rag.json          #   产物：420 题，基础题划分 192/48/80
│   ├── profile_subset.json  #   产物：200 张哈希脱敏画像（五档各 40）
│   └── langpacks/zh_en.tsv  #   术语表：120 行 4 列（中文/英文/缩写/主题）
├── tools/import_students_xlsx.py  # Excel → JSON；另支持 --sample 200 --seed 7 出画像子集
├── search/                  # 状态空间与内核：state / graph / bfs / astar / heuristic
├── optimize/ga.py           # 遗传算法优化 h(n) 的四维权重
├── llm/assist.py            # LLM 三项职责 + D-S 证据融合 + provider 契约
├── ml/path_value_clf.py     # 由成功/失败路径样本训练的路径价值分类器
├── expert/rules.py          # 轻量专家规则（硬剪枝 / 降权）
├── eval/                    # 评价与交付层
│   ├── metrics.py           # 旧四指标口径（L1/L2/L3、扩展节点、步数、冗余路径）
│   ├── report.py            # 旧三段式分析（现象/机制/证据/边界/结论）
│   ├── failure_cases.py     # F1~F4 + 偏差 + 口径风险案例
│   ├── deliverables.py      # /kg 页面数据层（依赖已下线的旧实验入口）
│   └── problems.py          # 题目 → 搜索问题的编码（口径唯一来源）
├── viz/search_tree_viz.py   # 搜索树记录器与 SVG 渲染；cases/ 为历史生成的 4 个样例
├── results/                 # 历史交付物（冻结，不再重新生成，见第七节）
├── templates/, static/      # 页面模板与样式
└── docs/实现方案_对比式语义约束RAG.md  # 迁移方案
```

## 五、核心模块与实现落点

| 能力 | 实现落点 | 现状 |
| --- | --- | --- |
| 状态空间建模 + BFS / A* | `search/state.py`（State = 当前实体 / 已走三元组 / 剩余跳数）、`search/graph.py`、`bfs.py`、`astar.py`；终止条件为到达目标或跳数耗尽 / 无合法动作 | 保留 |
| MCTS 内核 | 原 `search/mcts.py`（202 行） | **已删除**：分支价值由编码器打分直接给出，随机模拟在 30ms 预算下更噪且不可复现 |
| h(n) + GA 优化 | `search/heuristic.py`：`h = w1·dist + w2·type_penalty + w3·hub + w4·rel_penalty`；`optimize/ga.py`：锦标赛选择、BLX-α 交叉、高斯变异、精英保留 | 保留；旧对比实验入口已下线 |
| LLM 三项职责 | `llm/assist.py`：动作合法性校验 / 路径 reward 打分 / 自然语言解释，三项都由 provider 只回「维度 → (评分, 置信度)」数值 | 保留 |
| ML + 专家系统 | `ml/path_value_clf.py`（成功/失败路径样本训练 P(SUCCESS)）+ `expert/rules.py`（高风险分支硬约束），以解耦注入方式接入 A* 的 `value_net` | 保留（注入 MCTS 的 `policy` 通道随 MCTS 删除） |
| 旧的对比实验与分析 | `eval/metrics.py` + `eval/report.py` + `experiments.py` | 冻结；三算法主表（含 MCTS 行）已随步骤一删除 |
| 历史交付物 | `results/`、`viz/cases/` | 冻结保留，不重新生成 |
| RAG 语料层（步骤一） | `data/corpus.py` + `corpus.json` + `langpacks/zh_en.tsv` | ✅ 已完成 |
| RAG 问答集（步骤一） | `data/qa_rag.py` + `qa_rag.json` + `profile_subset.json` | ✅ 已完成 |

### LLM 三项职责的硬契约

`provider` 的三个方法都只回数值评估值，任何含答案 / 实体 / 自由文本语义的字段都会被 `_sanitize_scores()` 拒绝；输入只有已走三元组（动作校验额外给一个候选动作），不传 goal。

| 职责 | 入口 | 维度 | 融合与放行 |
|------|------|------|------------|
| ① 动作合法性 | `evaluate_action()` / `LLMActionPolicy` | legality / type_fit / progress | D-S 融合成 legality，再与「关系类型签名 + 三元组 ∈ 图谱」的符号硬约束取交集才放行 |
| ② 路径 reward | `score_path()` / `score_node()` | logic / concise / relevance | 融合成综合可信度，经 `__call__` 注入 A* 的 tie-break |
| ③ 自然语言解释 | `explain_detail()` / `explain()` | clarity / grounding / sufficiency | 本地模板把数值与 path 内三元组渲染成文本，并给出 `no_answer_leak` 判定 |

## 六、Web 页面

```bash
pip install -r requirements.txt
python app.py
```

| 路由 | 说明 | 现状 |
| --- | --- | --- |
| `/overview` | 学业预警总览：4424 人分页（50/页）+ 等级/专业/关键字筛选 + 三方法口径对比 | 正常 |
| `/student/<学号>` | 学生详情：三种推理结论 + 归结证明树 + D-S 证据明细 + BN 后验（按需计算并缓存） | 正常 |
| `/dataset` | 数据集来源、字段口径、两套等级的 5×5 交叉表、等级 × 辍学率 | 正常 |
| `/kg` | 多跳问答演示页：状态空间、四指标主表、三段式分析、4 个搜索树 SVG、失败案例 | **暂不可用（500）**：数据层依赖已下线的旧实验入口，待步骤六接回 |
| `/kg/case/<文件名>` | 白名单返回 `viz/cases/` 下的 SVG，防路径穿越 | 独立可用 |
| `/api/proof/<学号>` | 归结证明树的节点 + 边（供前端 SVG 渲染） | 正常 |

前端为纯 HTML/CSS，无第三方 JS 框架。

## 七、历史交付物（冻结）

`results/` 下的三份产物是**迁移前**由已删除的 `generate_deliverables.py` 生成的历史产物，为保持旧页面可启动而原样保留，不再重新生成：

| 文件夹 | 内容 |
|--------|------|
| `results/02_启发函数GA优化/` | `GA优化报告.md`：最优权重、适应度 vs 随机搜索上限、训练/留出集固定 h vs GA-h、预注册判定结论 |
| `results/05_对比实验与分析/` | `对比实验报告.md`：四指标主表、启发式消融、三段式分析 |
| `results/06_输出物_搜索树与失败案例/` | 4 个搜索树 SVG（BFS vs A*、f=g+h、MCTS 树、失败路径对照）+ `失败案例分析.md` |

历史数字（typed 22 题，平均扩展节点）：BFS 12.59 / A*(h=0) 19.95 / A*(固定 h) 7.64 / A*(GA-h) 7.27 / MCTS 7.39（MCTS 行随内核删除而失效）；GA 最优权重 (1.92, 0.10, 1.10, 0.89) 与 2000 组随机搜索到达同一上限（0.5152）。以上一律以 `results/` 内报告为准，新口径的指标只由 `eval/metrics.py` 定义、只引用 `results/rag/metrics.csv`（步骤二起）。

## 八、学业预警页与真实数据集

```bash
python app.py
# 总览      http://127.0.0.1:5000/overview        （4424 人，分页 50/页）
# 学生详情  http://127.0.0.1:5000/student/U00016  （三法结论 + 归结证明树 + D-S 证据 + BN 后验）
# 数据集    http://127.0.0.1:5000/dataset         （来源、分布、口径交叉表、字段映射）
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

真实数据的 `courses` 是各专业自己的课程目录，与图谱课程体系不同，因此按「公共基础 4 门 + 按标注档分轨」还原图谱口径的选课：真实同名课程直接采用真实分数，缺失课程按培养方案补齐、成绩按真实 GPA 折算，挂科门数把末尾几门压到不及格。该映射只用于构造多跳问答的搜索空间，不代表真实修课记录；原始课程目录完整保留在每个学生的 `source_courses` 里。两名 QA 锚点的选课清单按题目覆盖固定，保证换学生后标准答案路径、关系序列与实验数值不变。接入后图谱 677 条三元组 / 240 实体 / 9 关系，最大出度仍为 16；22 道 typed 问答有 14 名学生作起点（2 名锚点 + S01~S12 抽样），其余 21 名仍是叶子。由于学生是纯源点（只可作搜索起点、不可被到达），每题的扩展/命中只由「关系序列 + 固定骨架」决定，与学生身份无关——Q1~Q10 在 12 名与 35 名图谱下逐题数值完全一致；主表随题集规模（22 道）变化，而非随图谱学生数变化。

## 九、真实 LLM（可选）

默认全离线、0 token。旧入口 `python experiments.py --live` 随 `experiments.py` 下线，真实 LLM 要等步骤六把 `pipeline.py` 接回后再启用；`llm/assist.py`（含 mock provider、D-S 融合与符号硬校验）与全部环境变量仍然可用。

```powershell
$env:LLM_API_KEY = "<真实密钥>"
# 步骤六落地后：python experiments.py --groups all --live
```

可覆盖变量：`LLM_ENDPOINT`（base URL 会自动补全 `/chat/completions`）、`LLM_MODEL`、`LLM_TIMEOUT`、`LLM_ENABLE_THINKING`、`LLM_REASONING_EFFORT`。密钥不写进源码、不打印明文。解析层对 ````json` 围栏、`<think>` 段、中文维度名、`reasoning_content` 做了容错；请求失败会显式报错并弃权，不会静默退回 mock。

## 十、迁移步骤一：语料层与问答集

三条验收命令（全部通过）：

```bash
python -m data.corpus --check    # [OK] 520 片段：干净 380 + 噪声 140，噪声比 0.368
python -m data.qa_rag --check    # [OK] 420 题：基础 A~E 320 + 反事实 F 100
python -c "import app"           # [OK] 旧页面导入链不断
```

| 产物 | 规模 | 关键约束（`--check` 逐条断言） |
| --- | --- | --- |
| `data/corpus.json` | 520 条 = 规章 60 + 培养方案 45 + 画像 220 + 案例 55 + 噪声 140 | 各类型 ±10；140 张噪声卡全部带 `conflict_with` 且与目标同 split；doc 级划分 314/80/126（60/15/25），train 与 test 的 doc_id 零交集；120 条术语的三种写法指向同一 doc_id |
| `data/qa_rag.json` | 420 题 = A80 / B60 / C100 / D40 / E40 / F100 | 六类数量逐个命中；F 类只用 test 学生，扰动后等级与 gold 都变（用规则引擎重算）；每题的 `doc_ids` 全在同一 split；同 seed 重建字节一致 |
| `data/profile_subset.json` | 200 张画像，五档各 40 | 学号 → `P-<sha256(salt\|学号)[:10]>`；姓名 / 专业 / 年龄 / 结局等一律不落盘 |

三处口径判断（方案里没有明说，这里定下来并写进产物 meta）：

1. **320 与 420 不自洽**：方案正文写「标注问答 320 题」，步骤表写六类 80/60/100/40/40/100（和为 420）。取 320 = A~E 带标注基础题（D 类 40 即「人工仅 40」），F 类 100 题由 test 画像自动派生、不需额外人工标注，因此 `n_base=320 / n_counterfactual=100 / n_total=420` 同时成立。
2. **等级阈值卡 15 张**（5 级 × 校级条例 / 学院细则 / 学生手册三份来源），三份分别固定到 train / dev / test：否则每个 split 凑不齐五级阈值，「为什么判橙色」这类多跳题会被 split 绑死。
3. **画像卡不写等级**：等级是规则引擎的结论，只写在 `profile_subset.json` 与案例卡里，C 类才是真的「画像 + 阈值」两跳。`profile_subset` 在方案点名的 5 项之外补了 `failed_credits` 与 `trend`——它们是判级的必要输入，缺了等级不可复算、F 类也无从判定。

## 十一、迁移步骤三：双语对比编码器

不依赖预训练模型的双塔，纯 CPU 24 轮训完（约 30 秒）。`Featurizer` 把「数据结构 / Data Structures / DS」压成同一哈希 token，再叠中文 1~3 字元与英文词/词内 3~4 字元；`DualEncoder` 问题塔与文档塔共享同一个 8192→128 的投影 `W`，损失为多正样本 InfoNCE + 硬负样本成对排序 + 冲突负样本（`llm/generator.py` 的 `stale_value` / `wrong_relation` 噪声卡）。

```bash
python -m enc.dual_encoder --gradcheck     # 解析梯度 vs 中心差分，相对误差 < 2e-3 才放行
python -m enc.dual_encoder --epochs 24     # 训练 + dev 五项验收，写 results/rag/encoder.{npz,json}
```

dev 48 题（等价类口径，`--epochs 24` 最优轮 23）：

| 方案 | R@5 | MRR@10 | nDCG@5 |
| --- | --- | --- | --- |
| BM25 基线 | 0.812 | 0.792 | 0.709 |
| 稠密（无实体键） | 0.979 | 0.950 | 0.949 |
| 稠密 + 实体键 | 0.979 | 0.950 | 0.949 |
| ↳ 严格口径对照 | 0.896 | 0.844 | 0.731 |

四条实现上的判断：

1. **同义条款必须归为同一正类**。5 个等级 × 3 份出处 = 15 条等级条款，阈值逐字相同只差出处，gold 只标一条。若把三兄弟当互斥负例，模型被迫把它们互相推开，D 类全错、C 类只中一张 gold。训练用多正样本 InfoNCE，评测用 `eval/equivalence.py` 压成等价类粒度（同类任一副本命中即算命中，类内多条只算一个相关单元）。
2. **按三项综合分选轮次**，不只看 nDCG。dev 只有 48 题，nDCG 差 0.01 就是一道题；实测第 8 轮 nDCG 比第 4 轮高 0.01，代价是跨语言 E 类掉两题、无学号 Recall 从 1.000 掉到 0.905。24 轮里这个现象更明显：第 23 轮综合分 0.950，第 21 轮只有 0.905，差 0.045，选轮必须看综合分。
3. **默认轮数从 8 调到 24**。8 轮时 dev 综合分已到顶（0.948），但训练 loss 仍在降，实测 24 轮 dev `nDCG@5` 0.927→0.949、test 0.726→0.745，增益集中在 D 类边界对比（test 0.722→0.967）和 B 类规章查询；24 轮与 30 轮的最优轮同为第 23 轮、权重逐位一致，说明 24 轮已吃满。代价是 dev 全量 `Recall@5` 从 1.000 掉到 0.979（E 类丢一题）。
4. **标题与等级条款的文本要单独构造**。等级条款用「等级 + 阈值」重建，出处只留一次做弱区分——否则按标题精确查询时，出处名会盖过阈值，B 类（点名出处的题）反而排错。

已知缺口两条：

- **F 类召不回等级条款**：dev 划分没有 F 类，100 道反事实题全在 test。test 上稠密 `nDCG@5` 0.745，F 类单看 0.626——97% 的 F 题只召回「画像卡 + 案例卡」，召不回等级条款，因为题干里的「绩点 2.60、挂科 1 门」在词面上更像案例卡。留给第 4 步的 A* 意图定向扩展。
- **E 类跨语言随训练退化**：8 轮时 test E 类 `nDCG@5` 0.545（R@5 0.700），24 轮降到 0.513（R@5 0.600），40 道题多丢 4 道。训练越久越依赖中文字面共现，术语包把「数据结构 / Data Structures / DS」压成同一 token 的桥接被词面匹配盖过。第 4 步的混合召回正好对冲：BM25 通道对 `data/langpacks/zh_en.tsv` 的中英对照敏感，稠密通道管同义改写。

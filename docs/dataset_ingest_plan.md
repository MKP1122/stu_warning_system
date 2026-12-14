# 数据集接入与预警通用化 · 改造方案

> 目标：导入新数据集后，系统能自动产出对应的学业预警名单与个案处置建议，而不依赖当前这一份数据。
>
> 状态：**P0 ~ P3 已实施**（通用导入 + 多数据集切换；阈值与规则结构外置到 `rules/default.rules.json`，`build_kb` 的归结子句由该规则集编译；缺字段判「待补」不兜底成 0；批次快照 + `/import` 上传页；语料 / 题库可按数据集重建并在页面跟随。升降级对比按需求取消，只留快照）。`data/students.py` 未改：工作台走 `web/store.py` 自己的读取，不经 `STUDENTS` 单例。

---

## 一、现状：换一份数据就失效的三个耦合点

| # | 位置 | 问题 |
|---|---|---|
| 1 | [tools/import_students_xlsx.py](../tools/import_students_xlsx.py) `build_record` | 列名与推导公式写死在代码里（均分 ÷5、通过率合成缺勤率），只产出 `data/students_real.json` 单一文件 |
| 2 | [data/students.py](../data/students.py) `STUDENTS = _PAYLOAD["students"]`；[web/store.py](../web/store.py) `STUDENTS_JSON` 常量 | 数据集在导入期就被绑定成模块级单例，`resolution_engine` 也直接读 `STUDENTS`，无法按数据集切换 |
| 3 | [resolution_engine.py](../resolution_engine.py) `classify_profile` 的 2.5 / 0.20 / 0.10 / 3.0；[data/warnings.py](../data/warnings.py) `orange_risk` 的 6 学分 | 判级阈值硬编码，换学校/换指标口径必须改源码 |

附带问题：没有「批次」概念，无法比较两次导入之间学生的升降级。

---

## 二、改造方案（四层）

### Layer 1 · 通用导入（新增 `ingest/`）

把「列名 → 内部字段」和「推导公式」从代码挪到映射文件，代码只负责读取、校验、转换。

映射文件示例：

```json
{
  "sid":            {"from": "学号"},
  "gpa":            {"from": "两学期平均分", "transform": "div:5"},
  "absence_rate":   {"from": ["二学期通过率", "未参加考核占比"],
                     "transform": "expr:0.6*(1-a)+0.4*b"},
  "failed_courses": {"from": "二学期未通过门数"},
  "trend":          {"from": "两学期均分差", "transform": "declining_if:lt:-0.5"}
}
```

模块划分：

- `ingest/schema.py`：内部标准字段定义（必填/可选、取值范围、`missing` 标记）
- `ingest/reader.py`：CSV / XLSX / JSON 读取，编码探测（gbk / utf-8），列名模糊匹配并给出映射建议
- `ingest/mapping.py`：transform 注册表（`div` / `mul` / `expr` / `declining_if` 等），现有 `build_record` 的公式收编为内置 transform
- `ingest/validate.py`：导入前校验报告（缺失率、越界值、重复 sid、无法推导的必填项）
- CLI：`python -m ingest --file x.csv --map maps/xx.json --dataset ds_2026`

产物：

```
data/datasets/<dataset_id>/students.json    # 规范化学籍记录
data/datasets/<dataset_id>/meta.json        # 来源、行数、映射、缺失字段、导入时间
data/datasets/index.json                    # 可用数据集索引
```

### Layer 2 · 规则可配置（阈值脱离代码）

规则集文件示例：

```json
{
  "levels": ["RED", "ORANGE", "YELLOW", "BLUE", "NORMAL"],
  "rules": [
    {"id": "R1", "level": "RED",    "when": "failed_courses >= 2", "requires": ["failed_courses"]},
    {"id": "R3", "level": "ORANGE", "when": "failed_courses == 1 and failed_credits >= 6"},
    {"id": "R4", "level": "YELLOW", "when": "gpa < 2.5 and (absence_rate > 0.10 or trend == 'declining')"}
  ],
  "advice": {"RED": "3 日内辅导员约谈，启动学业帮扶", "...": "..."}
}
```

- `rules/engine.py`：用 `ast` 白名单解析表达式（仅允许比较、布尔运算、常量），替代 `classify_profile` 的 if 链
- `classify_profile(sdata, ruleset=None)` 保留原签名，默认加载默认规则集，调用方无需改动
- `resolution_engine.build_kb` 的规则子句改由 ruleset 生成（每条规则 → `¬cond ∨ level`），**归结证明器本身一行不改，判级口径仍唯一**
- 缺字段策略：规则声明 `requires`，字段缺失时该规则判「不可判」并在名单标灰，**绝不静默按 0 处理**

### Layer 3 · 数据集与批次

- `data/datasets/index.json` 登记多数据集；`web/store.py` 的 `desk(dataset_id)` 参数化，缓存键 = `dataset_id + mtime`
- 每次导入生成**预警批次快照**：`results/batches/<dataset_id>/<timestamp>.json`，内容为 `sid → level → 命中条款`
- 快照只记录当时的复算结果，供追溯与留档；**不做升降级对比**（原计划的上批 × 本批迁移矩阵、新增红级 / 解除预警名单已取消）
- 服务端当前数据集由 `--dataset` / 环境变量决定，页面顶部显示来源

### Layer 4 · 页面

- `/desk?ds=<id>` 顶部增加数据集切换下拉，展示来源与缺失字段警告
- 新增 `/import`：上传 → 自动猜列 → 映射确认表（含预览）→ 试跑前 20 人看判级结果 → 确认入库 → 跳转工作台
- `/desk` 增加「批次快照」卡片（手动存一版 + 最近几版清单），不做对比

---

## 三、落地顺序与代码量

| 阶段 | 内容 | 新增 | 改动现有 | 关键文件 |
|---|---|---|---|---|
| P0 | 通用 CSV 导入 + 映射文件 + 多数据集切换 + 工作台按 ds 出名单 | ~360 行 | ~150 行 | `ingest/*` 5 个文件；`web/store.py`、`web/pages.py`、`web/api.py`、`desk.html` |
| P1 | 规则集外置，阈值可配 | ~150 行 | ~80 行 | `rules/engine.py` + `default.rules.json`；`classify_profile`、`build_kb` |
| P2 | 批次快照 + `/import` 上传页（**已实施**：`web/batches.py` 存 `results/batches/<ds>/<时间戳>.json`，工作台只列快照清单；`web/imports.py` + `templates/import.html` 走「上传 → 对齐映射 → 校验试跑 → 入库并生成快照」，落盘与索引复用 `ingest/writer.py`，与 CLI 同一套口径；升降级对比已按需求取消） | ~450 行 | ~150 行 | `web/batches.py`、`web/imports.py`、`ingest/writer.py`、`templates/import.html` |
| P3 | 语料 / 题库按数据集重建（**已实施**：`python -m data.corpus --dataset <id>` 读 `data/datasets/<id>/students.json` 投影画像、写同目录 `corpus.json`；`python -m data.qa_rag --dataset <id>` 读该目录 `corpus.json`、写 `qa.json`。A / C 配额按实际人数收缩，规章 / 培养方案 / 噪声卡与数据集无关保持原样；`web/store.py` 的 `docs()/items()/meta()` 按 `?ds=` 解析本地产物，没有则回落全局 `data/corpus.json`、`data/qa_rag.json`，`/corpus`、`/qa` 页面加数据集下拉；评测链路不重跑） | ~150 行 | ~100 行 | `data/corpus.py`、`data/qa_rag.py`、`web/store.py`、`web/api.py`、`web/pages.py`、`templates/corpus.html`、`templates/qa.html` |
| 合计 | | ~1100 行 | ~480 行 | |

参考量级：现有 `app.py` + `web/` 约 760 行，全做相当于 Web 层翻一倍多；只做 P0 约 500 行。

**P3 用法（按数据集重建语料 / 题库）**

```
python -m data.corpus --dataset ds_2026     # → data/datasets/ds_2026/corpus.json
python -m data.qa_rag --dataset ds_2026     # → data/datasets/ds_2026/qa.json
```

- 画像从 `students.json` 投影：学号统一 `P-<sha256(dataset|学号)[:10]>`，缺绩点 / 挂科门数 / 缺勤率的学生不进语料（不按 0 兜底）。
- 规章 60 / 培养方案 45 / 噪声 140 与数据集无关；画像 = 人数 + 20 张汇总，案例 = 每级最多 11 人，A / C 题量按实际人数收缩，F 题量 = test 人数 × 2。
- 该数据集尚未重建时，`/corpus?ds=`、`/qa?ds=` 回落全局产物，页面下拉标「未重建」。
- 不带 `--dataset` 时行为与改造前完全一致（仍是 `data/corpus.json`、`data/qa_rag.json`）。

**最小验证版（~150 行）**：`tools/import_dataset.py` 只接受固定 6 列 CSV（`sid,gpa,failed_courses,failed_credits,absence_rate,trend`），写入 `data/datasets/<id>/students.json`；`store.desk()` 加 `dataset_id` 参数 + 工作台下拉。不动规则、不做导入页、不做批次，即可演示「换一份数据，工作台立即出对应名单」。

---

## 四、对旧数据集的影响

结论：**旧数据集只读，本次改造不改动它**。

不会动：

- `data/students_real.json`：新数据集写入 `data/datasets/<id>/`，旧文件原地保留，在 `index.json` 中登记 `path: data/students_real.json` 指过去，不做目录迁移
- `data/corpus.json` / `data/qa.json`：只有显式执行重建命令才会覆盖，新数据集使用各自目录下的产物
- `results/metrics.csv`、`results/runs/`、`results/figures/live/`：保留为基线，新数据集批次快照写入 `results/batches/<ds>/`
- `tools/import_students_xlsx.py` 的默认输出路径

会改（代码，不是数据）：

- `web/store.py`：`desk()` 增加 `dataset_id`，默认值指向旧数据集，不传 `ds` 时行为与现状一致
- `data/students.py`：`STUDENTS` 常量改为 `load_dataset()`，默认仍读 `data/students_real.json`

唯一触及判级代码的是 P1（规则外置）。若要求判级代码零改动，可只做 P0 + P2，此时新数据集与旧数据共用同一套阈值。

---

## 五、验证与回退

**判级基线（P0/P1 完成后必须逐人对拍）**

- 总人数：4424
- 复算等级分布：红 1892 / 橙 229 / 黄 295 / 蓝 399 / 正常 1609
- 与数据集自带标注一致率：2218 / 4424（50.1%）

对不上即视为口径漂移，不允许上线。

**回退**：开工前确认工作区状态并提交一版；全过程不执行覆盖旧数据的命令，旧数据集随时可回退。

---

## 六、待定事项

1. **缺字段口径**：缺「挂科学分 / 缺勤率」时，是「用代理指标继续判级并显式标注」，还是「直接标不可判、不进入红橙名单」。两者都需在页面显式呈现，否则预警看似正常但不可信。
2. **起手范围**：P0 最小版 / P0+P2 闭环 / 追加 P1 规则外置。
3. **RAG 侧是否跟随**：P3 会让语料与题库按新数据集重建，涉及评测链路重跑；若只关心预警业务，可长期停留在 P0~P2。

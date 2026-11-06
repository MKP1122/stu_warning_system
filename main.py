# -*- coding: utf-8 -*-
"""
学生学业预警推理系统 - 主程序（命令行演示）
三种推理方法：
  ① 归结演绎推理（确定性）—— 一阶谓词逻辑 + 归结原理（含优化前后对比）
  ② D-S 证据理论（不确定性）—— 多源证据融合
  ③ 贝叶斯网络（不确定性）—— 朴素贝叶斯后验推断

本程序为推理引擎的命令行演示：依次跑三种推理方法，展示归结证明路径与优化前后
量化对比、三种方法结论一致性汇总。叙述性内容（行业案例、局限与未来方向）不在此处，
不生成任何报告文件，仅向控制台输出结果。
"""

from data.students import STUDENTS
from data.warnings import WARNING_LEVELS
from resolution_engine import run_resolution_inference, optimization_compare
from uncertainty_reasoning import run_ds_inference
from bayesian_network import run_bn_inference


def show_resolution():
    print("\n" + "=" * 64)
    print("【方法一：归结演绎推理（确定性）】")
    print("=" * 64)
    res = run_resolution_inference()
    for sid, r in res.items():
        o, b = r["optimized"], r["baseline"]
        print(f"\n学生 {r['name']}（{sid}） → 归结结论：{r['level_name']}")
        print(f"  优化版  迭代={o['iterations']:<6} 搜索空间={o['search_space']:<5} 耗时={o['runtime_ms']} ms")
        print(f"  基础版  迭代={b['iterations']:<6} 搜索空间={b['search_space']:<5} 耗时={b['runtime_ms']} ms")
        print(f"  证明步骤（{len(r['proof'])} 步）：")
        for i, s in enumerate(r["proof"], 1):
            print(f"    {i}. [{s['name']}] {s['parent_a']} ⊗ {s['parent_b']} ⇒ {s['resolvent']}")
    return res


def show_optimization():
    print("\n" + "=" * 64)
    print("【确定性推理优化前后对比（迭代 / 搜索空间）】")
    print("=" * 64)
    cmp = optimization_compare()
    print(f"{'学生':<8}{'结论':<12}{'基础迭代':<10}{'优化迭代':<10}{'基础空间':<10}{'优化空间':<10}")
    for row in cmp["rows"]:
        print(f"{row['name']:<8}{row['level']:<12}{row['base_iter']:<10}{row['opt_iter']:<10}"
              f"{row['base_space']:<10}{row['opt_space']:<10}")
    print("-" * 64)
    print(f"{'合计':<8}{'':<12}{cmp['sum_base_iter']:<10}{cmp['sum_opt_iter']:<10}"
          f"{cmp['sum_base_space']:<10}{cmp['sum_opt_space']:<10}")
    if cmp["sum_base_iter"]:
        print(f"\n迭代次数压缩比：{cmp['sum_base_iter'] / max(cmp['sum_opt_iter'], 1):.2f}× | "
              f"搜索空间压缩比：{cmp['sum_base_space'] / max(cmp['sum_opt_space'], 1):.2f}×")


def show_consistency(res_results, ds_results, bn_results):
    print("\n" + "=" * 64)
    print("【三种推理方法结论对比】")
    print("=" * 64)
    print(f"{'学生':<8}{'归结演绎':<14}{'D-S证据':<14}{'贝叶斯网络':<14}{'一致性':<8}")
    consistent3 = 0
    total = len(STUDENTS)
    for sid in STUDENTS:
        rl = res_results[sid]["level"]
        dl = ds_results[sid]["level"]
        bl = bn_results[sid]["level"]
        if rl == dl == bl:
            consistent3 += 1
            mark = "✓ 一致"
        else:
            mark = "✗ 有差异"
        print(f"{STUDENTS[sid]['name']:<8}{WARNING_LEVELS[rl]:<14}{WARNING_LEVELS[dl]:<14}"
              f"{WARNING_LEVELS[bl]:<14}{mark:<8}")
    print("-" * 64)
    print(f"三法结论完全一致：{consistent3}/{total} = {consistent3 / total * 100:.0f}%")


def main():
    print("=" * 64)
    print("  学生学业预警推理系统 · 知识表示与推理课程演示")
    print("=" * 64)
    print("  ① 归结演绎推理（确定性）  ② D-S 证据理论（不确定性）  ③ 贝叶斯网络（不确定性）")

    # 方法一：归结演绎推理
    res_results = show_resolution()

    # 确定性推理优化前后对比
    show_optimization()

    # 方法二：D-S 证据理论
    print("\n" + "=" * 64)
    print("【方法二：D-S 证据理论（不确定性）】")
    print("=" * 64)
    ds_results = run_ds_inference()

    # 方法三：贝叶斯网络
    print("\n" + "=" * 64)
    print("【方法三：贝叶斯网络（不确定性）】")
    print("=" * 64)
    bn_results = run_bn_inference()

    # 三方法一致性汇总
    show_consistency(res_results, ds_results, bn_results)

    print("\n" + "=" * 64)
    print("演示完成！如需查看图形化界面，请运行：python app.py")
    print("（浏览器打开 http://127.0.0.1:5000 ）")
    print("=" * 64)


if __name__ == "__main__":
    main()

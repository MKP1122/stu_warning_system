# -*- coding: utf-8 -*-
"""入口：装配 Flask 应用 + 启动参数。

代码按职责拆到 web/ 下，app.py 只保留「建应用、注册蓝图、跑起来」：

    web/store.py    语料 / 题库 / 指标 / 学生档案的读取与缓存
    web/context.py  推理上下文（懒建）与页面公共上下文
    web/batches.py  导入留档：把某次导入后的全量判级结论存一份（只写不读）
    web/imports.py  /import 上传页：上传 → 映射 → 试跑 → 入库
    web/pages.py    页面路由：/ /ask /corpus /qa /runs /desk /desk/export.csv
    web/api.py      JSON 接口：/api/ask /api/metrics /api/desk ...

三处刻意的取舍（说明保留在对应模块里）
--------------------------------------
1. mock 生成器每次提问重置种子 → web/api.py 的 /api/ask
2. 回答卡只下发 title / text / 角标 → web/store.py 的 public_ref
3. 统计按文件 mtime 缓存 → web/store.py 的各 *cache
"""
import argparse

from flask import Flask

from web.api import bp as api_bp
from web.context import STATE, get_context
from web.imports import bp as imports_bp
from web.pages import bp as pages_bp

app = Flask(__name__, static_folder="static", template_folder="templates")
app.json.ensure_ascii = False
# 上传表格走 /import，限制体积免得一个误传的大文件把内存吃满
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
# 演示页改样式时希望刷新就生效：Jinja 默认会缓存编译后的模板，非 debug 下
# 改了 html 不重启看不到，排查起来很费劲，这里直接打开自动重载。
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

app.register_blueprint(pages_bp)
app.register_blueprint(api_bp)
app.register_blueprint(imports_bp)


def main(argv=None):
    parser = argparse.ArgumentParser(description="第 7 步页面（Flask）")
    parser.add_argument("--live", action="store_true",
                        help="用真实模型回答；缺配置直接报错退出，不退回 mock")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)

    STATE["live"] = bool(args.live)
    if args.live:
        get_context()                 # 启动即验证配置，失败在此刻就退出
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""pytest 公共设置：把仓库根目录放进 sys.path（直接跑 pytest 也能 import 项目模块）。"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

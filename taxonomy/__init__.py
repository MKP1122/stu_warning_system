# -*- coding: utf-8 -*-
"""主线 B 分类框架：加载、校验与范式查询。"""
from taxonomy.load import (TAXONOMY_PATH, lineage_of_group, load,
                           paradigm_of_corpus_type, paradigm_of_group,
                           validate)

__all__ = ["TAXONOMY_PATH", "load", "validate", "paradigm_of_group",
           "paradigm_of_corpus_type", "lineage_of_group"]

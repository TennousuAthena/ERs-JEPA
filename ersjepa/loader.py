"""不规则来源的读取脚本。

压缩包、表格、MATLAB 导出这类没有统一格式的数据，每个来源写一个 .py，放在 <网盘上的项目文件夹>/loaders/；
数据集表里 layout 写 custom，loader 写文件名，record_re 写哪些原始文件里有波形（其余的当说明文件，一起存但不处理）。

脚本里要有两个函数：
  items(path, out)              path：下载好的一个原始文件。out：可以往里解包的临时目录（处理完自动删，用之前自己建）。
                                返回这个文件里有哪些记录：[dict(record=记录名, subject=受试者, session=, task=, run=, member=压缩包里的文件名, 其余自用)]。
                                同一个人的所有记录必须给同一个 subject，训练、验证、测试按它划分。
  read(path, item, out, rules)  读其中一条，返回 readers.Record。缺失的样本填 NaN，不要填 0。
"""
import importlib.util
import os
import re

_LOADED = {}


def load(path):
    if path not in _LOADED:
        spec = importlib.util.spec_from_file_location("loader_" + re.sub(r"\W", "_", os.path.basename(path)), path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _LOADED[path] = m
    return _LOADED[path]

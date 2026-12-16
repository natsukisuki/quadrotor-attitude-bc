# 归档脚本说明

在原项目根目录使用项目 Python 和现有 NumPy、pandas、Matplotlib、Pillow。Excel 使用 openpyxl 3.1.5，生成时独立安装在临时目录，未改项目环境。重建副本时可在临时路径安装。不需要重建就能阅读两份归档。

下列完整性检查和重建步骤适用于具备全部原始 NPZ 的实验机。仅从 Git 克隆的副本可在安装 openpyxl、Pillow 和 pdfinfo 后执行 `.venv/bin/python -B experiment_archive/scripts/check.py --github`，检查交付资料和链接。

只读检查命令如下。inventory.py 在有清单时检查路径、文件大小和 SHA-256。audit.py 逐条读取已保存的数组，核验历史汇总和评分。均不导入仿真或训练入口。

```bash
.venv/bin/python -B experiment_archive/scripts/inventory.py
.venv/bin/python -B experiment_archive/scripts/audit.py
```

下列重建步骤只建议在**项目副本**内进行，会更新副本的归档表图及生成的文档。保留现有目录骨架、手工文档和备份。data.py 为路径解析和共同队列定义，tables.py 写工作簿与同名 CSV，figures.py 按编号绘图。图谱的五列依次为图号、图名、相对路径、来源和读图说明。catalog.py 从图谱和表生成目录、索引、精选图解与组员副本，并同步根总结，先检查原总结是否仍匹配备份或归档版本。

```bash
deps=$(mktemp -d)
.venv/bin/python -m pip install --target "$deps" openpyxl==3.1.5
export PYTHONPATH="$deps" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
s=experiment_archive/scripts
.venv/bin/python "$s/tables.py"
.venv/bin/python "$s/figures.py" early failure analysis robust compare > "$deps/catalog.psv"
LC_ALL=C sort "$deps/catalog.psv" > "$s/figures.psv"
.venv/bin/python "$s/catalog.py"
.venv/bin/python "$s/check.py"
```

字体使用系统 Noto Sans CJK。T01、T09 从轨迹和预测文件复算，T10–T13 使用已有逐条计分并按统一范围重聚合。所有原始文件均为只读输入。重建不会重新训练、采集或开展闭环仿真。

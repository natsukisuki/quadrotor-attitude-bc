# 现场演示操作卡

请从 Git 克隆的仓库根目录打开终端。权重和仿真源码随仓库提供，首次使用按仓库首页说明创建 .venv。项目在 Ubuntu 20.04 图形桌面验证过。脚本只调用 `attitude_learning.closed_loop demo`，每次用 `mktemp` 在 `/tmp/attitude-demo.XXXXXXXX/run` 独立保存配置、清单与轨迹。结束后终端保留输出目录和实际步数。

```bash
cd "$(git rev-parse --show-toplevel)"
source .venv/bin/activate
demo=最终实验成果/experiment_archive/12_defense_demo/demo.sh
bash "$demo" pid settle
bash "$demo" mlp single
bash "$demo" mlp multi
bash "$demo" lstm sine
bash "$demo" lstm25 random
```

逐条执行即可。优先比较同一多轴动作 `bash "$demo" pid multi` 和 `bash "$demo" mlp multi`，再用 `bash "$demo" lstm sine` 说明历史输入。每次独立启动，初值和参考来自固定测试规格。第三个参数默认 gui，可改为 headless。脚本定位项目自带解释器，其他目录先回到项目根。

|第一参数|实际控制器及仓库权重|
|---|---|
|pid|官方姿态 PID，入口会校验并加载基础 MLP，所以也会打印其摘要哈希。动作工厂只调用 Expert|
|mlp|基础 MLP 第 211 周期，`checkpoints/phase3/best.pt`|
|lstm|首次微调 LSTM-10，种子 20261214，追加周期 581 最佳，`checkpoints/phase6_extra/LSTM-10_20261214/best.pt`|
|lstm25|首次微调 LSTM-25，种子 20261216，`checkpoints/phase6_extra/LSTM-25_20261216/best.pt`|

|第二参数|ID / 时长|预期现象|
|---|---|---|
|settle|15 / 1.25 s|从非零姿态回平，时间最短|
|single|46 / 3 s|Roll 换向，其他轴近零|
|multi|7 / 3 s|三轴同时转向并回零，适合直观演示|
|sine|203 / 4 s|持续跟踪，有相位滞后|
|random|194 / 4 s|组合参考后回零，首帧动作反号请看图|
|lag|168 / 4 s|PID 和基础 MLP 能跑满，RMSE 超 5°|

控制和物理步长固定 1/240 s，GUI 等待墙钟尽量接近模拟时间，机器慢时显示会滞后。显示帧率不代表控制频率。窗口主要看三维运动，定量差异用曲线。无高度和位置闭环，漂移符合设定。学习控制器只复用常数与执行链，无专家接管。

**现场排障**　若无 DISPLAY、xdpyinfo 不通或 OpenGL 窗口异常，回到本机桌面，先跑下面的无界面命令。正常完成应显示实际与计划步数相同、stop 为空。若版本或哈希检查失败，使用离线图，不跳过校验。等待 1.25–4 秒仿真结束自动退出，或在终端 Ctrl+C，重新执行同一命令会换新目录。不要把手动中止结果用于评分。

```bash
bash 最终实验成果/experiment_archive/12_defense_demo/demo.sh lstm multi headless
xdg-open 最终实验成果/experiment_archive/04_closed_loop/figures/F04-06.png
xdg-open 最终实验成果/experiment_archive/11_failure_cases/figures/F11-5022.png
xdg-open 最终实验成果/experiment_archive/11_failure_cases/figures/F11-5023.png
xdg-open 最终实验成果/experiment_archive/09_robustness/figures/F09-05.png
xdg-open 最终实验成果/experiment_archive/tables/EXPERIMENT_RESULTS.xlsx
```

失败工况仅展示已保存的[曲线和诊断](../11_failure_cases/README.md)，避免临场重新仿真。也可打开[图片浏览页](../figures_selected/FIGURE_GUIDE.md)与[技术问答](DEFENSE_QA.md)。GUI 实测组合和验证范围见[检查记录](../ARCHIVE_CHECK.md)。

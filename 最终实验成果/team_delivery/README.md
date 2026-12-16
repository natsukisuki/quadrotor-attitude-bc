# 组员取用指南 · 四旋翼姿态控制

在 GitHub 上可以直接阅读 Markdown。克隆仓库后，用浏览器打开 [20 张精选图册](figures_selected/index.html) 即可离线浏览。要复制中文图注或查看出处，打开[精选图解](figures_selected/FIGURE_GUIDE.md)。PNG 适合直接插入，PDF、SVG 适合放大。

1. 先读[核心结果](KEY_RESULTS.md)，再按需查[技术总结](PROJECT_SUMMARY.md)。其中路线图用 Mermaid，普通文本也能读出流程。
2. [Excel 工作簿](EXPERIMENT_RESULTS.xlsx) 第 16 表集中展示关键数据。第 17 表提供原始出处，[同名 CSV](tables/README.md) 便于自绘，[索引](EXPERIMENT_INDEX.md) 按研究问题定位。
3. 讨论失稳时先看[失败案例](failure_cases/README.md)的 #5022、#5023，再看 #194 和掉高对照。不要把失分、越界和姿态回正后的掉高混为一类。

**引用提醒**　基础 MLP 第 211 周期是单种子。微调 LSTM-25 的 37.83 ΔPWM 是三种子均值。泛化分母固定每种子 38 条，跟踪误差统一取共同 32 条。放宽 5 秒恢复分母为 PID 16 次、网络组 48 次。仅一个微调模型满足严格平台判据。

本目录可以独立阅读。源码、训练记录及原始文件路径相对于仓库根目录，部分大体积 NPZ 仅在实验机保存。T15 的图路径相对于 experiment_archive，直接浏览可用上方失败案例页。

# 参与 PocketRoute

小改动也欢迎。先选一个能单独验证的问题，例如测试全零量化组、让解码器拒绝损坏的输入，或比较保留不同通道数时的输出。请在改动说明中列出预期行为、复现命令和实际结果。

从仓库根目录按 [README](README.md) 构建 Release 并运行 CTest。涉及 Python 时也运行 `python tests/test_lab.py`。新模型使用单独的文件名，保留原始教师、学生、偏移模型和参考轨迹。

测性能可运行 `./build/pocketroute --bench models/student.prc --requests 2048 --rounds 40 --csv > build/run.csv`，然后执行 `python tools/bench_report.py build/run.csv`。将本地试验输出保存在 build 目录，避免覆盖 experiments 中的参考记录。

性能实验请记录机器、编译器、线程数、模型和输入、预热与重复次数。比较内核时保持模型结构一致，分别报告文件大小、运行时间和数值误差。准确率实验请区分 1,000 组留出数据与全部 10,000 组回归输入。

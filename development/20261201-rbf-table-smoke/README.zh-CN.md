# 径向表程序修复及力输出控制

径向表数值源码提交48ae951将四处自定义autograd上下文的ctx.metadata读写改为ctx._rbf_meta，保留原递归伴随、表区间、精度和阈值。

[controls/common.py](controls/common.py)保存本轮实际使用的力输出控制代码：启用真实forces，保留原stress配置，在能量VJP阶段保留原生求力图，finally恢复模型模式与输出标志。该诊断入口包含求力，不能作为纯能量性能切口。

此控制依赖原HPC模型工厂和support/legacy_common模块，作为实现修复的源码快照保存。内部CSV、日志、原数组及证据归档保留在原工作区，不包含在此次GitHub推送中。该修复不声明完整训练资格，完整三步及性能验收仍待完成。

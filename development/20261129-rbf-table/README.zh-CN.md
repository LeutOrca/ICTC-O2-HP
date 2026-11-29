# RBF径向表实现快照

分支`codex/rbf-radial-table-v8`从当前v7最新快照`7233ab549c886aaada7f4fa4123ccea57d873ba3`派生。新工作区复制该已提交Git tree，父工作区继续保留`codex/angular-stability-v7`。未修改原冻结版本、既有计量或历史失败。

当前只替换GaussianSmearing的在线RBF求值。下界0.05 Å，上界取原V3 cutoff（当前6 Å），候选1024区间。它不是可训练径向MLP的输出表，后续MLP、元素embedding和活动参数均保持。RBF本身无可训练参数，因此其常量表可跨MLP参数更新复用。

实现位于`src/ictc_o2_hp/rbf_table.py`和`rbf_table_triton.py`。采用FP32归一化五次Hermite系数，显式输入VJP及递归伴随保留传入余切的导数。CUDA表内逐边查询不计算exp，越界逐边解析求值。CPUTorch路径用于后续对照。新公开接口及安装入口见[说明](../../docs/RBF_TABLE.md)。

`variant.make_network(base_factory, ..., rbf_mode="table")`在原网络构造后替换`distance_expansion`，默认走表；`rbf_mode="online"`保留相同HP/模型/参数的在线对照。未来运行前必须选择本工作区的package源码，并独立冻结输入、控制和源码身份，不能继续沿用旧SOURCE.json冒充新候选。

本轮用户只授权建分支、复制快照和实现RBF表，未授权提交CPU/GPU作业。仓库要求Python/JSON聚合、哈希审计、构建和测试放在调度节点，所以本轮不执行Python导入、AST/编译、Torch/数值测试或性能测量。源码文本检查及Git diff whitespace检查不构成数值通过。

状态为IMPLEMENTED_UNTESTED。原局部epsilon、整网分量/relative-L2、完整VJP及真实力损失混合二阶门均保持，全部新资格待独立CPU-AMD/单A100回执。测试脚本保留节点/边界/完整数组、参数梯度连接、checkpoint键、缓存失效、推理后训练及非连续/空输入检查，不将小模型测试替代原V3验收。

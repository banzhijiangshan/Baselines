# Probing 训练诊断对照方法

供 [Probing-Agent](https://github.com/banzhijiangshan/Probing-Agent) 的故障归因、调查决策、可靠停止与开销实验使用。作者组件和按论文独立实现的方法分别报告。输出不能作为五套原论文系统的端到端排名。

## 来源与实现范围

| 方法 | 代码与依据 | 当前可执行范围 |
| --- | --- | --- |
| HESP-Selector | [作者仓库](https://github.com/lzwhehe/HESP/tree/eaabd0cbe5414bc74aa5f562cd79ab348c60efa3) · [论文](https://arxiv.org/abs/2609.33446) · MIT | 加载未改动的 Action、预期信息增益、按成本排序选择器。输入由适配方提供，不包括作者完整告警 Agent |
| SCOUT-C³ | [作者仓库](https://github.com/LMResiliency/lm-resiliency/tree/eabcc5f2a38ca671aca0c21a757b5f4636cf311c) · [论文](https://arxiv.org/abs/2608.11034) · BSD-3-Clause | 加载未改动的精确共识与统计异常判定。输入应来自等价副本，不含带外观测、受控重放和训练框架集成 |
| ARGUS-style | [论文第 6 节及附录 B](https://arxiv.org/html/2606.20374v2) | 迭代异常窗口、按并行角色比较阶段、对端等待核查、按内核分布定位离群值 |
| Diviner-style | [论文第 4、5 节](https://arxiv.org/html/2610.21281v1) | Lead 规划、独立查询、结构化证据、冲突复核、有限轮次追查和部分结论 |
| EROICA-style | [NSDI 论文第 4 节](https://www.usenix.org/system/files/nsdi26-guan-yu.pdf) | 迭代识别、全员同步采集计划、采集回执、关键路径及跨进程差异判定 |

后三项未查到与论文对应且可核验的作者公开代码。此处用公开描述独立实现实验所需机制，保留 style 后缀。作者私有平台、模型权重、集群和追踪器不在本仓库中。详见 [实现与论文对照](METHODS.md) 和 [验证记录](VALIDATION.md)。

## 快速运行

Python 3.9 及以上。在仓库根目录直接运行，三个独立实现与样例只用标准库，无需模型、加速卡和网络。JSON 既可读文件也可从标准输入读取，文件名换成单个减号即可。

~~~bash
python3 -m unittest discover -v
python3 -m baselines argus examples/argus.json
python3 -m baselines diviner examples/diviner.json
python3 -m baselines eroica examples/eroica.json
~~~

- ARGUS 样例应检出第 12 个零基步的尖峰，阶段分析指出 rank 3 的 compute 和其他三个进程的等待。L3 单独报告内核离群 rank。
- Diviner 样例先发现晚到，主计时源失败后读取备用源，最终支持 late 与 fetch，反驳 compute。把 budget 改为 2，可看到仅保留方向的部分结论。
- EROICA 样例缩短了历史长度，在步 3 触发，两端统一在步 5、6 采集，步 7 前恢复。命令行只计算计划，真实执行需要训练侧回调。

## 使用已有 Probing 数据

~~~bash
python3 -m baselines capture /path/to/timings.json --members 0 1 --ticks 5
python3 -m baselines.q26 /path/to/runs/q26
~~~

第一条命令按 trial 或 segment 分窗。每行需提供 rank、从 0 起的 tick、ar_ms 以及实际存在的 fetch_ms、compute_ms、dispatch_ms。传入调度器预期成员与步数。只投影白名单字段，缺失阶段保留缺失状态。一次提供一个已对齐的同角色组。多于两个 rank 时只运行 ARGUS 阶段分析。不可用窗口显式标记 unusable。

第二条读取具有完整训练证明的历史 Q26 日志，按每个阶段的真实步时重放 EROICA 计划，输出申请窗口、抑制数和覆盖缺口。不得将计划窗口数解释成实际采样成本。

## 复用两项原作者代码

由使用者在远程实验目录准备两个固定提交的源文件。以下命令以仓库根目录为工作目录。只下载三个已固定来源的文件及相应许可证。调用时适配器会先检查源码 SHA-256，版本不匹配将停止。SCOUT-C³ 额外要求当前环境可导入 PyTorch。

~~~bash
mkdir -p vendor/hesp vendor/scout
H=https://raw.githubusercontent.com/lzwhehe/HESP/eaabd0cbe5414bc74aa5f562cd79ab348c60efa3
S=https://raw.githubusercontent.com/LMResiliency/lm-resiliency/eabcc5f2a38ca671aca0c21a757b5f4636cf311c
curl -fsSL "$H/LICENSE" -o vendor/hesp/LICENSE
curl -fsSL "$H/hesp_research/hesp/core.py" -o vendor/hesp/core.py
curl -fsSL "$H/hesp_research/hesp/selectors.py" -o vendor/hesp/selectors.py
curl -fsSL "$S/LICENSE" -o vendor/scout/LICENSE
curl -fsSL "$S/lm_resiliency/detection/c3.py" -o vendor/scout/c3.py
export HESP_DIR="$PWD/vendor/hesp"
export SCOUT_C3="$PWD/vendor/scout/c3.py"
python3 -m baselines hesp examples/hesp.json
python3 -m baselines scout examples/scout.json
python3 -m unittest discover -v
~~~

已有完整 checkout 时，直接将 HESP_DIR 指向 hesp_research/hesp，将 SCOUT_C3 指向 lm_resiliency/detection/c3.py 即可。未配置环境变量时，相关测试明确跳过。原作者代码、历史数据、服务凭据、测试日志和权重不随仓库发布。

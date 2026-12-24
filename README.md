# ResidualRepair

**把被删层的残差拟合得更准，能否让模型答得更好？**

在 Mistral-7B-Instruct-v0.3 上固定 8 个剪枝位置、截距和秩 64，用两种方法近似各层的残差更新。低秩岭回归（RRR）在 8 个位置的留出误差均小于普通截断 SVD。将修复器接入模型后，主实验的问答 F1 差为 **−0.55 分**，按篇章配对的 95% 置信区间为 **[−1.42, +0.40]**。另两组校准样本的差值方向发生变化。

[实验结果与输出案例](results/README.md) · [方法和推导](docs/method.md) · [19 组实测数据](results/scores.csv) · [复现实验 Notebook](notebooks/Reproduce.ipynb)

![左图比较八个位置的局部误差，右图比较同一验证集上三组校准样本的问答 F1 差值](results/figures/local-vs-qa.png)

## 主实验

SQuAD 1.1 验证集共 48 篇文章、10,570 道题。每题贪心生成，最多 32 个新词元。F1 按整段答案的词级重叠计分。局部误差在未参与拟合的训练篇章上测量。

| 模型 | 相对残差均方误差 ↓ | F1 ↑ | 完全匹配率 ↑ |
|:--|--:|--:|--:|
| 完整模型 | — | 83.37 | 67.27% |
| 直接删除 8 层 | — | 19.81 | 1.94% |
| 仅加固定偏置 | 1.0164 | 24.44 | 10.06% |
| 截断 SVD | 0.8960 | 61.35 | 40.23% |
| 低秩岭回归 | 0.8496 | 60.80 | 41.21% |

SVD 相对直接删除提高 41.54 分，仍比完整模型低 22.02 分。两种低秩修复都提高了固定步解码吞吐，但这次变长批量问答的总耗时均未缩短。

## 复现

### 从逐题得分复算统计量

仓库提供 124,132 条逐题分数，覆盖 19 个配置。以下命令在仓库根目录执行，仅依赖 Python 和 NumPy，无需联网下载权重。

```bash
python tools/verify_tables.py
```

脚本按题号配对，复算全量与同题子集的指标、13 组配对差及首行评分的敏感性分析。已保存的逐题分数可用于复核统计量。要从文本重新判分，需要模型运行生成的原始预测文件。

### 从模型重新生成答案

实测环境为 Linux、Python 3.12.3、PyTorch 2.8.0+cu128、RTX 5090 32 GB、BF16。以下命令以已安装 CUDA 版 PyTorch 的独立环境为起点。依赖版本见 [requirements.txt](requirements.txt)。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m residualrepair --root RepairRun --batch 12 --until 5
```

[小型模型测试](tests/)覆盖回归目标、秩约束、连续修复器合并、KV 缓存、断点续跑及结果归档。正式实验校验模型和语料文件，按阶段保存至 `RepairRun/`。默认连续运行，每约六小时保存一次窗口结果。`--windows 1` 限制单次运行窗口数。`--deadline` 接受带时区的 ISO 8601 时间。源码和配置一致的运行可以从相同目录续跑。

[Notebook](notebooks/Reproduce.ipynb) 依赖完整仓库，默认只复算已发布的结果。`GPU_RUN=True` 启用完整推理。[独立文本入口](tools/text_runner.py) 用于带有冲突的可选视觉、音频或科学计算依赖的镜像，接受与主程序相同的参数。

### 独立核验新实验

```bash
python tools/audit_results.py RepairRun/Repair_FINAL.zip RepairRun/cache/dev-v1.1.json RepairRun/audit
python tools/replay_batches.py RepairRun/Repair_FINAL.zip RepairRun/cache/dev-v1.1.json RepairRun/cache/mistral/tokenizer.json RepairRun/audit/batch_work.json
```

第一条命令核对代码摘要、题目顺序与标注，重新计算 F1、完全匹配率、困惑度和配对区间。第二条按原始批量 12 还原每批解码步数，要求运行中没有自动缩小批量。归档不包含模型权重。运行时生成的预测、模型缓存和修复因子均不纳入版本控制。

## 研究范围与来源

本项目复现 [SHIFT-LLM](https://arxiv.org/abs/2608.25068) 的仿射修复思路，按 [ShortGPT](https://aclanthology.org/2025.findings-acl.1035/) 的 Block Influence 固定替换位置。比较实验采用相同截距下的两种低秩近似，另对输出长度和评分方式作事后检验。结果限于本仓库的模型、数据和推理配置。

模型来自 [Mistral AI](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)，语料来自 [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) 和 [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext)。原始数据及模型沿用各自许可。

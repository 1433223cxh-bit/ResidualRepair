# ResidualRepair

**只看结果**　打开 [实验分析](RESULTS.md) 或下载仓库并解压，双击 `index.html` 即可离线回放。演示页展示已保存的预测，无需配置 GPU。

**重新跑实验**　在 JupyterLab 打开 [主 Notebook](ResidualRepair-Mistral7B-AutoDL.ipynb)，先将 `DEADLINE` 改成自己的截止时间。原实验设置为北京时间 2026 年 12 月 28 日 00:00，超过该时间将无法启动实验。填 `""` 会取消日期限制。如果只想先跑约 6 小时，将 `WINDOWS` 设为 `1`。命令行示例中的日期也需相应修改。

在 Mistral-7B-Instruct-v0.3 上复现 [SHIFT-LLM](https://arxiv.org/html/2608.25068) 的仿射残差修复，检验普通截断 SVD 与固定偏置低秩岭回归在相同参数预算下的表现。预设主指标为 SQuAD 1.1 上的生成答案 token F1。另报告未见篇章上的局部误差、WikiText-2 困惑度和真实 KV 解码速度。实验设计、数学推导及局限见 [PLAN.md](PLAN.md)。

## 单卡实测

**Mistral-7B-Instruct-v0.3 · RTX 5090 · 124,132 条问答记录 · 19 个配置**

[交互式实验回放](index.html)　|　[结果解读](RESULTS.md)　|　[汇总数据](results/scores.csv)　|　[同题子集](results/subset.csv)

下载后双击 index.html 即可离线操作。也可把项目根目录作为静态站点。点击「查看这 2,048 道题的实际输出」切换层数、修复器与判分规则。「逐题回放」提供六个主方案的全量问答输出，支持按胜负筛选。

![同题不同判分规则的实测差异](preview.png)

- 删除 8 个解码块后，普通 SVD 残差修复将 SQuAD 验证集 F1 从 19.81 提至 61.35，完整模型为 83.37。RRR 的独立局部残差误差在 8 个位置都更低，主比较 F1 差为 −0.55，95% 区间 [−1.42, +0.40]。
- 在相同的 2,048 道题上，8 层 SVD 对直接删除的增益在统一改用首行评分后仍有 39.37 分，4 层的对应增益为 2.64 分。首行计分为事后诊断，不能替代实际在线停止测量。
- SVD 的固定步解码吞吐为 104.73 token/s，完整模型为 80.53 token/s。10,570 题批处理日志总时长约 570 秒与 562 秒。单请求固定步吞吐与变长批处理时长需要分开报告。

实验为方法级复现。所有文章级配对区间仅衡量给定配置和样本来源下的抽样不确定性。小型随机模型测试只检验程序实现。

### CPU 复核

在项目根目录运行以下命令。原始 GPU 输出、SQuAD dev-v1.1.json 和模型的 tokenizer.json 由运行者本地提供。公共输入路径见 inputs.py。原始逐题文件和模型均未打包。

```bash
python audit_results.py Repair_FINAL.zip RepairRun/cache/dev-v1.1.json verify_output
python replay_batches.py Repair_FINAL.zip RepairRun/cache/dev-v1.1.json RepairRun/cache/mistral/tokenizer.json verify_output/batch_work.json
```

audit_results.py 核对文件、模型配置记录、问题顺序、124,132 条预测的 F1 和 EM、汇总、13 组配对差的区间及校准不等式。replay_batches.py 仅需要 tokenizers 库，从输入长度、结束标志与原始输出长度重建批量生成步数。程序均不执行 ZIP 内代码。结果附在 results 目录，QA 的完整输出可在 index.html 内回放主方法，另可查看 4 层的同题对照。

**演示页中的参考答案来自 [SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/)（Rajpurkar、Zhang、Lopyrev、Li），按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 提供。** 对参考片段按题去重、重新排序，并附实测模型输出。演示页中改编的题库内容沿用该许可。

## 在 JupyterLab 中运行

单独上传 [ResidualRepair-Mistral7B-AutoDL.ipynb](ResidualRepair-Mistral7B-AutoDL.ipynb)。使用 Linux、Python 3.10–3.12 和带 CUDA 的 PyTorch 2.8.0+cu128，建议 RTX 5090 32 GB、48 GB 以上内存、数据盘 35 GB 以上空余。Run All Cells 会将文本依赖安装在项目子目录并校验下载的数据与模型。使用绝对截止时间的目的在于保护本次算力预算，日后复现需把 DEADLINE 换成自己的 ISO 8601 时间或留空。

默认每约 6 小时滚动保存一次，连续执行直到 5 个阶段完成或达到设定的截止时间。WINDOWS=1 限制一次只运行一个时间段。UNTIL=3 在主实验完成后结束。重新运行相同配置可跳过已完成的工作。每个问答文件 128 题，正在执行的一小段可能重算。运行目录不应由多个进程并发写入。

## 在命令行运行

先准备已能使用 CUDA 的 PyTorch。以下命令在当前 Python 环境下执行，建议先激活独立环境。脚本使用 Linux 文件锁防止重复启动。

```bash
python -m pip install -r requirements.txt
python test_repair.py
python test_pipeline.py
python experiment.py --root RepairRun --hours 6 --windows 0 --until 5 --deadline "2026-12-28T00:00:00+08:00"
```

测试命令可在 CPU 上运行。第一个验证岭回归损失公式、最优截断、连续合并、缓存、左填充和恢复。第二个用随机模型验证暂停、重入、五个阶段、结果统计和打包。两者都无需外网或模型权重。命令行复现时可使用 --deadline "" 取消日期限制。

下载失败时可将 SQuAD 的 train-v1.1.json、dev-v1.1.json 及改名为 wikitest.parquet 的 WikiText-2 raw test 分片放到 RepairRun/cache。模型文件放入 RepairRun/cache/mistral，或者指定 --model。需要官方的三分片版本。每个文件的来源和 SHA-256 均在 inputs.py。程序不会直接信任镜像返回的文件。

## 查看结果

| 位置 | 内容 |
|---|---|
| RepairRun/STATUS.json、events.jsonl | 当前任务、时间戳和进度事件 |
| RepairRun/Repair_stage_03.zip | 主实验结果，包含前两阶段 |
| RepairRun/Repair_demo.html | 从第三阶段起可离线打开，切换方法，按胜负筛选，逐题查看生成答案 |
| RepairRun/Repair_FINAL.zip | 全部 19 个条件的成绩、逐题预测、推理计时、配置、代码和演示页 |
| RepairRun/results/fits/、local_transfer.json | 各层校准目标及独立数据相对残差均方误差，后者位于 results 目录下 |
| RepairRun/results/summary.json、scores.csv | F1、EM、触顶率、PPL、速度与文章级配对重采样区间 |
| RepairRun/patches | 仅本地保存的 safetensors 修复因子，结果包不含这些文件 |

窗口和截止时间在任务安全检查点生效，不能替代云平台关机计划。只有 ALL_DONE 表示全部实验通过完整性检查。换实例时需保留运行目录、同版本软件与相同批量。结果 ZIP 仅供分析，不能单独恢复运行。

## 数据和范围

权重来自 [Mistral AI](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)，题库来自 [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/)（Rajpurkar 等，CC BY-SA 4.0），语言模型评测来自 [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext)。遵循各自的许可与署名要求。仓库不带模型权重和原始题库。演示页面中的参考片段再分发时请保留署名、许可和变更说明。


## AutoDL 依赖兼容

Notebook 对自检与正式实验使用同一个纯文本子进程。命令行环境混有不兼容的 SciPy 时，将主程序命令的 python experiment.py 换为 python runtime/text_runner.py RepairRun/deps_v1 experiment.py，并保留后续参数。第二个参数应指向安装过 requirements.txt 的依赖目录。原始实验源码不变。

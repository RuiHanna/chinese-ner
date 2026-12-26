# 中文命名实体识别课程设计

在 MSRA 中文 NER 数据上对比词典最长匹配、传统线性链 CRF、BiLSTM-CRF、BERT Token Classification、BERT-CRF 和 LLM Zero-shot。各方法统一输出 `text`、`label`、`start` 和 `end`。类别为 PER（人名）、LOC（地名）和 ORG（机构名）。字符位置按 Python 字符串的 Unicode 码点计数，从 0 开始，使用左闭右开区间。

## 1. Windows 环境

在仓库根目录执行。本机已配置仓库内的 `.conda` 环境时，直接执行以下命令。VS Code 可通过「Python: Select Interpreter」选择仓库中的 `.conda\python.exe`。

```powershell
conda activate .\.conda
python -m streamlit run app.py
```

新环境使用 Python 3.12。依赖对齐情感分类大作业的 PyTorch 2.7.1、Transformers 4.46.3、Tokenizers 0.20.3、huggingface-hub 0.36.2、NumPy 1.26.4、pandas 2.2.3 和 PyArrow 19.0.1。MSRA 预处理通过项目自己的下载脚本完成，`datasets` 由情感分类项目按需安装。

Windows 中如果 `conda activate` 提示 shell 尚未初始化，可以在 Anaconda Prompt 或执行过 `conda init powershell` 后重开的 PowerShell 中运行。

```powershell
conda env create -f environment.yml
conda activate chinese-ner
$env:PYTHONNOUSERSITE = "1"
```

本机安装 CPU 构建。

```powershell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

远程 Windows GPU 服务器默认沿用情感分类项目的 PyTorch CUDA 11.8 构建。先通过 `nvidia-smi` 检查服务器，可按显卡与驱动选择其他官方构建。 [PyTorch 安装版本说明](https://pytorch.org/get-started/previous-versions/)

```powershell
nvidia-smi
python -m pip install "torch==2.7.1+cu118" --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
```

有替代配置时，在子命令之前传入 `--config 路径`。配置中的相对数据和产物路径始终以仓库根目录为基准。

## 2. 数据准备、词典与 CRF

```powershell
python -m ner download
python -m ner prepare
python -m ner build-dictionary
python -m ner predict --method dictionary --text "李华在北京大学参加报告会。"
python -m unittest discover -s tests -v
```

默认使用 Hugging Face `levow/msra_ner` 加载器引用的 SIGHAN 2006 MSRA BIO 镜像。项目校验发布在该数据卡元数据中的 SHA-256，保留镜像指定的完整测试文件及其顺序。此镜像有 45,000 条非空训练句和 3,442 条非空测试句。不同公开预处理版本的句数可能不同，课程报告应标明使用的镜像及文件校验值。训练文件中缺失的标签按照该加载器的做法填 `O`。测试文件按严格 BIO 读取。默认预处理在训练来源中按完全相同的文本分组，先排除与测试文本完全重复的训练样本，再将约 10% 的唯一文本分到验证集。测试标签不参与切分、词典提取或训练。 [SIGHAN 2006 论文](https://aclanthology.org/W06-0115/) · [镜像加载器](https://huggingface.co/datasets/levow/msra_ner/blob/main/msra_ner.py) · [源文件和校验值](https://huggingface.co/datasets/levow/msra_ner/blob/refs%2Fpr%2F1/dataset_infos.json)

`data/processed` 生成 `train.jsonl`、`validation.jsonl`、`test.jsonl`、`statistics.json` 和 `manifest.json`。JSONL 每行有稳定的样本 ID、原文和逐字符 BIO 标签。清单包含种子、文件校验值和不放回抽取的测试子集 ID。默认子集 200 条，可在配置调整后重新预处理。

词典从 `train.jsonl` 的标注抽取实体及类别频次。推理采用从左到右的最长匹配，命中后跳到实体末尾。同一个词存在多个类别时优先使用训练频次高的类别，频次相同则按配置顺序选择。默认 `dictionary.min_length = 2`，可以减少常用单字的误检，也会漏掉单字实体。词表统计和已登录判定保留全部训练实体。

复核最短匹配长度时，先运行 `python -m ner evaluate --split validation --methods dictionary`。然后复制一份配置，将其中的 `min_length` 改成 1，将 `paths.results` 改成 `"artifacts/results_min1"`，用 `python -m ner --config config.min1.toml evaluate --split validation --methods dictionary` 复现原始规则。默认规则根据验证集 F1 选择。比较时读取各自输出目录中的 `validation/dictionary/metrics.csv`。

### 本机 CPU 训练 CRF

```powershell
python -m pip install python-crfsuite==0.9.12  # 已安装 requirements.txt 可跳过
python -u -m ner train-crf
python -m ner predict --method crf --text "李华在北京大学参加报告会。"
python -m ner evaluate --split subset --methods crf
python -m ner evaluate --split full --methods crf
```

CRF 使用当前字符、字符类型、左右各两个邻字、相邻二元组和句首句尾信息，学习字符特征与 BIO 标签的关系，以及相邻标签的转移权重。训练只读取 `train.jsonl`，使用 L-BFGS。正则化和最大迭代次数由 `config.toml` 的 `[crf]` 配置。权重和训练集校验信息保存在 `artifacts/crf/model.crfsuite` 和 `artifacts/crf/model.json`。Streamlit 页面读取本机模型和已保存的测试结果。[CRFsuite Python 接口](https://python-crfsuite.readthedocs.io/en/latest/pycrfsuite.html)

## 3. 神经网络模型训练、迁移与 CPU 推理

### Linux GPU 服务器训练 BiLSTM-CRF 和 BERT-CRF

在 Linux 仓库根目录使用之前训练 BERT 成功的 Python 环境。先更新代码并检查 CUDA。已有 `data/processed/train.jsonl`、`validation.jsonl` 和 `manifest.json` 时可直接复用。首次准备数据时运行 `python -m ner download` 和 `python -m ner prepare`。新环境先安装适合服务器驱动的 PyTorch CUDA 构建，再运行 `python -m pip install -r requirements.txt`。 [PyTorch 安装版本说明](https://pytorch.org/get-started/previous-versions/#v271)

```bash
git pull --ff-only
python -c "import torch, transformers, safetensors; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
mkdir -p artifacts/bilstm-crf artifacts/bert-crf
set -o pipefail
python -u -m ner train-bilstm-crf --device cuda 2>&1 | tee artifacts/bilstm-crf/train.log
python -u -m ner train-bert-crf --device cuda 2>&1 | tee artifacts/bert-crf/train.log
```

BiLSTM-CRF 默认从头学习字符向量，字符词表由训练集构建。BERT-CRF 使用与 BERT 基线相同的 `google-bert/bert-base-chinese` 预训练模型。它先将长句切窗编码，再把各窗口负责输出的字符分数拼回整句。两个模型都用线性层产生 BIO 分数，用同一个线性链 CRF 计算负对数似然，并用带 BIO 转移约束的 Viterbi 算法解码。

训练显示轮次、batch 进度、loss 和预计剩余时间，每轮按验证集实体级 F1 保存最佳权重。`[bilstm_crf]` 和 `[bert_crf]` 配置训练参数，默认分别训练 10 轮和 3 轮。BERT-CRF 默认在 CUDA 上启用 FP16，CRF 的分数计算保持 FP32。显存不足时，可以在配置中减小 `train_batch_size` 和 `eval_batch_size`，并按需增大 `gradient_accumulation`。BERT-CRF 可以复用服务器已有的 Hugging Face 缓存，也可以把 `[bert_crf].pretrained` 指向服务器上的完整预训练模型目录。

用 SCP 或 SFTP 把整个 `artifacts/bilstm-crf/` 和 `artifacts/bert-crf/` 复制回本机的同名目录。`best/` 包含模型权重、标签映射、训练数据校验信息，以及 BiLSTM 的字符词表或 BERT 的配置和 Tokenizer。文件夹外层保存训练日志、`history.csv`、`training.png` 和 `run.json`。本机默认使用 CPU 并离线加载这些文件。

```powershell
python -m ner predict --method bilstm_crf --text "李华在北京大学参加报告会。"
python -m ner predict --method bert_crf --text "李华在北京大学参加报告会。"
python -m ner evaluate --split subset --methods bilstm_crf bert_crf
python -m ner evaluate --split full --methods bilstm_crf bert_crf
```

评估会按样本 ID 和数据清单合并本机已有的对照结果。每次新训练若要保留旧产物，在配置副本中为对应的 `*_model` 和 `*_history` 设置独立输出路径。

### BERT 基线与 Windows 服务器

在 Windows GPU 服务器拉取相同 Git 提交，在仓库根目录执行下面的命令。根据 `nvidia-smi` 显示的驱动兼容性和 GPU 型号，选择 PyTorch 2.7.1 对应的 `cu118`、`cu126` 或 `cu128`。脚本默认使用专用 Conda 环境 `chinese-ner-gpu`，会安装指定的 CUDA 构建、检查依赖并实测 GPU 运算。 [PyTorch 安装版本说明](https://pytorch.org/get-started/previous-versions/#v271)

```powershell
nvidia-smi
.\scripts\remote-bert.ps1 -Action Setup
.\scripts\remote-bert.ps1 -Action Check
```

把本机生成的 `data/processed/train.jsonl`、`validation.jsonl` 和 `manifest.json` 放到远程相同路径，然后启动训练。数据与权重目录已被 Git 忽略，可以用 WinSCP 或 SCP 传输。

```powershell
.\scripts\remote-bert.ps1 -Action Train
```

服务器能直接下载 MSRA 时，也可以用同一份配置当场准备数据。脚本强制 CUDA 训练，缺少 GPU 时停止并报错。

```powershell
.\scripts\remote-bert.ps1 -Action Train -PrepareData
```

也可以复用已有的 Python 3.12 Conda 环境。将下方路径设为远程机器上的环境目录。把情感分类使用的 `datasets==3.6.0` 与本项目依赖一起交给 pip 解析，再用 `-CondaPrefix` 调用训练脚本。安装会修改该环境的依赖版本，已有训练结束后再执行。

```powershell
$envPath = "E:\YRH\conda_envs\yrh-zuoyepy312"
conda run -p $envPath python -m pip install -r requirements.txt "datasets==3.6.0"
conda run -p $envPath python -m pip check
.\scripts\remote-bert.ps1 -Action Check -CondaPrefix $envPath
.\scripts\remote-bert.ps1 -Action Train -CondaPrefix $envPath -PrepareData
```

首次训练会拉取 Hugging Face 预训练权重和分词器。远程机器无法访问 Hugging Face 时，拷贝完整的预训练模型目录，并将服务器配置副本中的 `[bert].pretrained` 改成服务器本地目录。自定义配置通过 `-Config config.remote.toml` 传给脚本。在只能执行命令而无法运行 PowerShell 脚本的环境中，可在 Conda 环境中执行同一训练入口：

```powershell
conda run --no-capture-output -n chinese-ner-gpu python -m ner train-bert --device cuda
```

训练使用 Hugging Face 的 `google-bert/bert-base-chinese` 和线性分类头。每个原始字符对应一个模型位置，超出单个窗口的文本按字符切窗，重叠上下文只参与编码。交叉熵忽略特殊位置、补齐位置和仅作上下文的字符。验证与推理都先拼回整句 BIO，再计算实体指标。混合精度在 CUDA 上启用，梯度累积和批大小均可配置。每轮训练后只以验证集实体级 F1 选择最佳模型。固定随机种子并记录环境，同一配置在不同硬件上可能出现数值差异。 [bert-base-chinese 模型卡](https://huggingface.co/google-bert/bert-base-chinese)

训练时会显示当前轮次、已完成的 batch 数、当前轮累计平均训练 loss 和预计剩余时间。直接在终端运行时进度条会在同一行刷新。通过 `tee` 保存日志时，进度会按约 10 秒的间隔写成独立行。完成本轮训练后会显示验证状态，验证指标与训练曲线随轮次保存。以下命令在 Linux 仓库根目录运行。

```bash
mkdir -p artifacts
set -o pipefail
python -u -m ner train-bert --device cuda 2>&1 | tee artifacts/bert-train.log
```

训练结束后，用 SCP 或 SFTP 将整个 `artifacts/bert/` 复制回本机仓库的相同路径，其中 `best/` 包含权重、Tokenizer、模型配置与标签映射，外层有 `history.csv`、`run.json`、`training.png`。CPU 推理由本地目录直接加载。若要保留多次训练，给各次运行指定独立的 `bert_model` 和 `bert_history` 路径。

```powershell
python -m ner predict --method bert --text "李华在北京大学参加报告会。"
```

## 4. LLM 推理

项目已配置 DeepSeek 官方 OpenAI 兼容接口和 `deepseek-flash`，默认关闭思考模式并启用 JSON 输出。API 地址、模型、温度、分段大小都在 `config.toml` 的 `[llm]` 中。可在本机仓库根目录打开 `.env`，首次克隆时从 `.env.example` 复制一份。只需填写这一行，环境变量优先于文件。

```dotenv
NER_API_KEY=你的DeepSeek密钥
```

保存后，在页面右上角点击「模型配置 → 重新检查配置」。已配置表示本机检测到凭据。选中大语言模型并点击「开始识别」才会按需调用 API。批量评价前，可以先用单条文本确认接口与返回格式。 [DeepSeek API 文档](https://api-docs.deepseek.com/zh-cn/)

```powershell
python -m ner predict --method llm --text "李华从上海前往北京大学。" --show-validation
```

DeepSeek 使用 `ner/offsets.py` 中的零样本提示，按出现次序逐项返回 `text`、`label`、`start` 和 `end`。窗口内的下标从 0 开始，左闭右开。同名实体只要原始下标正确，就逐次保留。若下标错误或缺失，仅当该文本在当前窗口内恰好出现一次时才纠正。系统不改类别，不扩展实体，不猜测同名文本的位置。无效项被过滤，重复项只保留一份。重叠按起点靠前、同起点较长、同区间按类别字母序的规则处理。

连接错误、限流、服务端错误和整体响应解析失败走有限重试。成功响应按接口和完整请求内容缓存到 SQLite。旧版两字段提示与本版的缓存键不同，首次使用新版可能产生费用。命中缓存时重新执行相同校验，密钥不写入结果。

长文本每 96 个字符分段，两侧各带最多 12 个字符的上下文。每段只保留起点属于本段的实体，并将下标恢复到原文坐标。分段可独立命中缓存，实际请求次数包含重试。跨段且超出上下文的长实体仍可能出现边界误差。

默认种子 42 的 200 条测试子集包含 `test-000512`。该样本有 2,427 个字符，包含 643 个实体，占子集 921 个实体的约 70%。按实体微平均时，这条样本影响很大。报告中应同时列出完整测试集结果，并注明子集与全量的类别分布差异。

## 5. 实验与界面

本次实验的六方法指标和 DeepSeek 校验前后对照分别保存在 [完整测试集](reports/full/) 与 [固定 200 条](reports/subset/) 的 CSV 文件中。校验前后均来自同一批四字段响应。公开汇总只含统计值，原文、逐条预测、缓存和密钥均保存在本机。

备齐六种方法的全量和子集预测后，在仓库根目录运行 `python -m scripts.verify_report`。该命令不访问 API，逐条核对 ID、原文、实体级计数和两个范围的 DeepSeek 响应，并重算 BERT 配对命中、纠偏新增与损失的匹配数、固定子集中实体最密集的一条及其余样本的得分。输出为 `artifacts/results/report_checks.json`，此次报告的汇总副本见 [report_checks.json](reports/report_checks.json)。

```powershell
# 本机词典和 CRF 基线
python -m ner evaluate --split full --methods dictionary crf
python -m ner evaluate --split subset --methods dictionary crf

# 权重传回本机后，评价本地方法的完整测试集
python -m ner evaluate --split full --methods dictionary crf bilstm_crf bert bert_crf

python -m ner evaluate --split subset --methods dictionary crf bilstm_crf bert bert_crf

# 以下全量命令可能付费。只在需要生成全量结果时执行
python -m ner evaluate --split full --methods llm --llm-workers 48

# 按原有样本 ID 从全量预测离线提取固定子集，无需密钥
python -m ner evaluate --split subset --methods llm --from-full
python -m streamlit run app.py
```

批量评估用 `--llm-workers` 指定并发数。先验证一个样本，再启动并发，按样本原顺序输出。若只想在线评估 200 条，可单独执行 `python -m ner evaluate --split subset --methods llm`。从全量提取的子集不产生第二轮网络耗时。

两次评价使用同一批响应。校验前将原始下标换算到全文，排除起点合法但只属于相邻窗口的上下文项。每个金标至多匹配一次，四字段须一致。错位、缺项、重复等未匹配候选计入 FP，未命中的金标计入 FN。校验后使用纠偏、过滤、去重及消解重叠后的实体，六方法主表采用这一结果。每个范围的 `llm/predictions.jsonl` 保留原始窗口及最终预测，`llm/validation_comparison.csv` 和 `llm/summary.json` 提供前后指标。窗口校验次数含上下文，不能直接当作新增的正确实体数。

评价要求实体的起点、终点与类别完全匹配。整体指标按实体累计 TP、FP、FN 后做微平均。已登录实体定义为训练集中出现过的「原文字符串、类别」组合，预测和金标分别按同一词汇表分组。错误分析优先配对边界相同但类别错误的实体，其次匹配同类别中位置重叠的实体，余项归为漏检和误检。不同错误类型的配对只用于案例分析。

`artifacts/results/full` 与 `artifacts/results/subset` 各自保存每个方法的预测、错误案例、CSV 指标、JSON 摘要和比较图。图表只合并数据清单和样本 ID 一致的结果。本地方法的测速为单文本调用，包含特征提取或编码及解码，模型加载时间单列。LLM 的未缓存耗时包含网络往返、服务推理和重试，缓存命中单独记数。运行前可在 `[experiment].network_notes` 记录本机网络连接条件。

「实体识别」默认使用本地词典处理示例。选择多个方法时，实体对照表按原文位置并列显示各方法的类别，下面可以查看各方法的高亮文本和下载 JSON。「实验分析」和「错误案例」可在完整测试集与固定测试子集之间切换。实验图展示整体指标、分类别 F1、已登录与未登录表现以及可用的训练曲线。错误案例支持按类型和关键词筛选，逐条对照标注与预测。页面中的每个实体均使用从零开始的左闭右开区间。

## 代码入口

| 路径 | 内容 |
| --- | --- |
| `ner/data.py` | 下载、划分、BIO 解析和统计 |
| `ner/entities.py`、`ner/evaluation.py` | 实体格式、位置校验、评价和误差配对 |
| `ner/dictionary.py` | 词典抽取与最长匹配 |
| `ner/crf.py` | 线性链 CRF 字符特征、训练和推理 |
| `ner/bert.py`、`ner/train.py` | BERT 字符对齐、推理和神经网络训练流程 |
| `ner/neural_crf.py`、`ner/sequence_crf.py` | BiLSTM-CRF、BERT-CRF、BIO 约束及 Viterbi 解码 |
| `ner/llm.py`、`ner/offsets.py` | 提示词、四字段校验、重试和缓存 |
| `ner/experiment.py`、`ner/plots.py` | 对照实验、性能记录和图表 |
| `app.py` | Streamlit 界面 |

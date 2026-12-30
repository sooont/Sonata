# 用 Sonata 跑 Mistral 文本模型

先选 [Ministral 3 3B Instruct BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) 或 [Mistral 7B Instruct v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)。前者适合先体验异步调度和四路聊天，后者适合检查短回答的首 token 延迟。两者都从官方 safetensors 加载。服务默认保留浮点权重，显式加 `--w4 128` 才在加载时执行 Sonata 的 4 bit 量化。

## 先看这台机器能做什么

建议新建 Python 3.10 或更高版本的虚拟环境，按显卡和系统选好 PyTorch 版本。在项目根目录执行以下命令。前两条检查不需要模型，最后一条只显示计划。

~~~bash
python -m pip install .
sonata doctor
sonata models
sonata fetch Ministral-3-3B-Instruct-2512-BF16 --plan-only
~~~

| 目录标记 | 实际验证的内容 |
|---|---|
| `generation` | 完整权重已加载，跑过文本生成。不同型号的测试时长、精度和硬件可能不同 |
| `headers` | 用官方文件头检查文本张量的名字、尺寸、类型和字节数。尚未证明能完整生成 |
| `unsupported` | 该版本缺少相应算子，或属于不能单独使用的草稿模型 |
| `other-task` | 音频、向量、时序预测等任务，当前文本接口不处理 |

[目录](../sonata/mistral_models.json) 收录 72 份固定版本的配置。通用文本加载器核对了其中 55 份的 1,616 个权重文件头，涉及 284,166 个文本张量。另有一条独立的 [Nano 路径](../systems/nano/README.md)。图像与语音没有参加这些测试。检查文件头不读取完整权重，也不测试模型能力。

## 跑通第一个回答

先阅读模型卡和许可证。以下命令下载约 7.17 GiB 的权重及分词器，校验配置和文件头，然后生成一条回答。首次下载需要网络，后续推理从本地读取。已有对应格式的本地文件时可跳过下载。

~~~bash
python -m pip install ".[chat]"
sonata fetch Ministral-3-3B-Instruct-2512-BF16 --output models/mini
sonata doctor models/mini --headers
sonata generate models/mini --chat --prompt "请用两句话解释什么是缓存。"
~~~

`auto` 先按当前可用显存放置连续层，必要时再用主存。可以在同一命令后面加 `--plan-only` 查看每段负责的层和估算的内存。显存还需容纳临时工作区和 CUDA Graph。只用 CPU 时可加 `--devices cpu --threads 8`，此时浮点默认使用 FP32，内存需求会大于下载体积。

## 四路聊天

只需在第一台终端启动服务，在第二台终端运行 `sonata chat`。默认端口 8090，地址为 `http://127.0.0.1:8090/v1`。首次启动会创建本机密钥文件 `~/.sonata/access.key`，客户端默认读取该文件。不要把密钥写入仓库。服务只监听本机，支持文本聊天、流式返回和模型列表等常用接口。

~~~bash
sonata serve-text models/mini --slots 4 --capacity 2048
~~~

以下是双 RTX 4080 SUPER 的实验设置。每张卡放完整的 W4 模型，并独立服务两个请求。每路 2,048 个位置由输入和输出共享。Linux 上的实测环境为 PyTorch 2.11、CUDA 13、Triton 3.6。可选内核要求支持 BF16 的 NVIDIA GPU 和兼容的 PyTorch 算子。Windows 上可先用上面的浮点命令。

~~~bash
sonata serve-text models/mini --devices cuda:0,cuda:1 --replicas --slots 4 --capacity 2048 --threads 6 --w4 128 --join-ms 5 --prompt-buckets 64 96 128 --chunk 512 --fast-prefill --split-kv
~~~

- `--join-ms 5` 允许同张卡的两个空槽在首轮短暂等候，以便合并输入。已有请求在生成时，新请求分块插入。
- `--prompt-buckets` 为短输入预录执行图，按最长请求选择能装下的长度。右侧填充的数据不能影响有效位置。
- `--fast-prefill` 在读长输入时只临时展开当前矩阵。生成单个 token 时直接算紧凑的 W4 权重。
- `--split-kv` 让线程块分别读取 64 个历史位置，再合并局部注意力。它只改变计算方法，不删除历史 token。并行归约会改变浮点舍入。
- `sonata chat` 内输入 `/reset` 清空历史，`/quit` 退出。加 `--max-tokens 2048` 前应确认上下文容量足够，服务端对超长输入会直接报错。

## CPU 和 GPU 怎样合作

如果一张卡放不下整个模型，先试按层划分。3B 有 26 层，下面让第一张卡算 10 层，CPU 算 6 层，第二张卡再算 10 层。各段保留自己的权重和上下文，中间结果跨设备传递。两条请求能在不同段落交错运行。同一条请求仍须按依赖顺序经过各层。

~~~bash
sonata generate models/mini --devices cuda:0,cpu,cuda:1 --layers 10 6 10 --execution queued --chat --prompt "解释 NUMA。" --prompt "为什么要做批处理？"
~~~

Mixtral 还有两种选择。用 `--cpu-experts bfloat16` 把路由专家整个放在主存，传输激活、路由信息和计算结果。用 `--expert-cache-mib 4096` 则限定每个阶段的常驻专家空间，让异步搬运线程取回需要的权重。两者择一，当前均不能和通用版 W4 重打包同用。按层、按专家和整模副本是不同的性能实验。

如需运行 Mistral 5 Nano Preview，请按 [Nano 构建说明](../systems/nano/README.md) 获取指定权重、生成量化文件并编译运行库，再用 `sonata serve` 和 `--preset dual-ada`。该预设以两张 16 GiB Ada GPU 为目标。Nano 的推理过程含思考 token，正文到达速度要单独看。

## 如何复核性能

用下面的命令可以离线重算所有已发布的摘要。四路都要达标时，先算每路正文 token 数除以从发请求到完整结束的秒数，再取每组最慢的一路。还要看四条回答是否同时自然结束。短回答很容易受首个 token 等待时间影响。

~~~bash
python -B systems/mistral/verify.py
python -B systems/nano/check_results.py
~~~

[实验说明和复现命令](../systems/mistral/README.md) 包含两组日常问题、错峰请求、代码长输入和单层专家实验。[原始统计](../systems/mistral/data/http.json) 保留每一路的时间、首 token、正文计数、结束原因与重叠时间。3B 的 W4 组长从 128 缩到 32，在 1,876 个位置上与 BF16 的首选 token 一致率由 78.52% 提高到 84.22%。这个指标只能反映量化后的输出分布变化。它不能证明模型在数学、代码等任务上的能力保持不变。

# 用 Sonata 跑 Mistral 系列模型

先选 [Ministral 3 3B Instruct BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) 或 [Mistral 7B Instruct v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)。前者适合先体验异步调度和四路聊天，后者适合检查短回答的首 token 延迟。两者都从官方 safetensors 加载。服务默认保留浮点权重，显式加 `--w4 128` 才在加载时执行 Sonata 的 4 bit 量化。

## 先看这台机器能做什么

建议新建 Python 3.10 或更高版本的虚拟环境，按显卡和系统选好 PyTorch 版本。在项目根目录执行以下命令。前两条检查不需要模型，最后一条只显示计划。

~~~bash
python -m pip install .
sonata doctor
sonata models
sonata models --task text --tested
sonata models --vision-layout --max-weight-gib 10
sonata fetch Ministral-3-3B-Instruct-2512-BF16 --plan-only
~~~

| 目录标记 | 实际验证的内容 |
|---|---|
| `generation` | 完整权重已加载，跑过文本生成。不同型号的测试时长、精度和硬件可能不同 |
| `headers` | 用官方文件头检查文本张量的名字、尺寸、类型和字节数。尚未证明能完整生成 |
| `*-headers` | 草稿、语音、时序或向量模型的权重结构通过检查 |
| `*-run` | 对应任务已跑过完整权重，仍需结合输入和测试记录判断适用范围 |

[目录](../sonata/mistral_models.json) 收录 72 份固定版本配置，共核对 1,743 个 safetensors 文件头。59 份文本权重中有 34 份带已核验结构的图像编码器。另有 4 份语音输入、1 份语音合成、1 份向量、4 份时间序列预测和 3 份草稿权重。下载前先用 `sonata models --task text --tested` 确认哪些版本有完整生成记录。列表里的 GiB 只表示权重文件大小。

统计范围不含同一模型的 GGUF、ONNX 重打包版本，也不含需单独授权的模型、语种识别工具、物理模拟和纯在线服务。模型能完整运行、输出和参考实现一致、回答质量高、每路速度达标是四项独立结论。

## 下载前先估算内存

`sonata fit` 用随包提供的模型尺寸估算服务常驻开销，不下载权重。下面假设当前有 160 GiB 可用主存和两张各有 16 GiB 可用显存的卡。第一条命令筛选实测过的文本版本，第二条检查双卡分层放置的 Mixtral，第三条给出压缩专家配合低秩 KV 时的布局。

~~~bash
sonata fit --ram-gib 160 --gpu-gib 16 16 --slots 4 --capacity 8192 --tested --fits-only
sonata fit Mixtral-8x7B-Instruct-v0.1 --ram-gib 160 --gpu-gib 16 16 --slots 4 --capacity 8192 --w4 128
sonata fit Mistral-Small-4-119B-2603-NVFP4 --ram-gib 160 --gpu-gib 16 16 --capacity 8192 --cpu-experts packed --latent-kv --json
~~~

仅指定主存会模拟纯 CPU。省略两类容量时读取本机可用内存，检测显卡需要安装 PyTorch。估算沿用服务端的层分配和缓存计算逻辑，不包括转换时的临时张量、图录制和算子工作区。看到 `mapped experts` 时，数字表示映射文件覆盖的专家权重量，其中真正进驻物理内存的页面随访问而变化。模型可装入只是内存估算，无法据此推断吞吐。

## 跑通第一个回答

先阅读模型卡和许可证。以下命令下载约 7.17 GiB 的权重及分词器，校验配置和文件头，然后生成一条回答。首次下载需要网络，后续推理从本地读取。已有对应格式的本地文件时可跳过下载。

~~~bash
python -m pip install ".[chat]"
sonata fetch Ministral-3-3B-Instruct-2512-BF16 --output models/mini
sonata doctor models/mini --headers
sonata generate models/mini --chat --prompt "请用两句话解释什么是缓存。"
~~~

安装 `.[chat]` 后，命令行与服务端优先使用 Mistral 原生分词器。59 个版本的 [分词检查](../systems/mistral/data/tokenizers.json) 包括 236 个普通样例、184 个单轮对话和 46 个多轮输入。Mamba-Codestral 通过 `/v1/completions` 做续写。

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

对于官方 MXFP4 和 NVFP4 格式的专家，Linux 用户还可试 `--cpu-experts packed`。首次运行会用本地 g++ 和 OpenMP 编译随包提供的 [CPU 内核](../sonata/cpu_fp4.cpp)。在支持 AVX-512 的机器上，它每次读 8 字节，取出 16 个 4 bit 编码，在寄存器里查表、乘组缩放系数，再和激活做 FP32 点积。专家权重留在只读文件映射里，加载时无需为所有专家分配展开后的浮点矩阵。主存不够时，读盘和缺页仍可能拖慢推理。

~~~bash
sonata generate models/nano --devices cpu --threads 12 --cpu-experts packed --prompt "The capital of France is" --max-new-tokens 8
~~~

上例使用本地的 `NemoChonk-Nano-95B-A7B-Preview`。在 12 线程的两次短测试中，分块大小 64 和 2 的 8 个输出 token 与原来的 2 GiB 专家缓存路径逐个一致，加载后的耗时分别为 12.98 秒和 9.45 秒。原路径两次为 66.33 秒和 73.07 秒。重复运行、文件页缓存和机器负载都会影响耗时。[生成记录](../systems/mistral/data/probes.json)

当全部专家都能以 W4 装进显存时，可在 `--w4 128` 后加 `--routed-w4`。每个 CUDA 任务直接从设备内存读取本轮专家编号，最多支持 16 行解码。多行提示仍可复用同一份压缩矩阵。对于 Mistral 4 的低秩注意力，还能单独试 `--latent-kv`，用更多计算换取更小的 KV 缓存。此功能要求保留浮点 KV 投影，不能和 W4 重打包同时开启。

如需运行针对两张 16 GiB Ada GPU 调过的专用 Nano 后端，请按 [Nano 构建说明](../systems/nano/README.md) 获取指定权重、生成量化文件并编译运行库，再用 `sonata serve` 和 `--preset dual-ada`。Nano 的推理过程含思考 token，正文到达速度要单独看。

## 图片、预测、向量和语音

以下是不同入口的用法。先查看原模型许可，再用 `sonata fetch` 将模型下载到对应目录。目录名可以自定。每个任务的完整权重实测情况由 `sonata models --tested` 和各自测试记录给出。

~~~bash
sonata generate models/mini --image circle.png --prompt "圆形是什么颜色？"
sonata fetch Timestral-5M --output models/timestral
sonata forecast models/timestral --series observations.json --horizon 16 --all-quantiles
~~~

`observations.json` 可以写成 `[1,2,null,4,5,6,7,8]`，其中 `null` 表示缺失值。多变量输入用二维数组，每行一条序列。四个 Timestral 尺寸的 [20 组测试](../systems/mistral/data/forecast.json) 共 5,632 个中位预测值都与参考实现一致。这个结果不能判断未来数据的预测精度。

图片问答一次读一张本地图片。[Pixtral 的 6 个测试](../systems/mistral/data/image_parity.json) 首个 token 都和独立参考一致。两张白底彩色圆形都答对，两张小尺寸纯色图都答成了白色。

~~~bash
python -m pip install ".[embed,audio]"
sonata embed models/embed --text "一辆自行车"
sonata transcribe models/vox --audio speech.wav
sonata speak models/tts --text "Good morning." --output morning.wav
~~~

向量模型使用 `Mistral-Multimodal-Embed-1B`，也能接收 `--image` 或按时间排序的 `--frames`。转录使用本地音频文件，包括标有 Realtime 的检查点。合成使用 [Voxtral 4B TTS](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) 的指定预置声音，该模型权重有非商用限制。草稿模型须和对应主模型配对，`sonata models --task draft --json` 可以查看对应关系。

## 如何复核性能

四路验收时，先算每路正文 token 数除以完整请求时间，然后取四路最慢值。v0.9.0 的 3B、7B 双卡复本在 16 组短请求中都达到每路 100 token/s。最低值分别是 111.15 和 102.59。3B 的输出上限为 3,072 个 token，7B 为 2,048，两者均有 64 个自然结束的回答。这里每张卡都存有完整模型，不能外推到卸载专家的大模型。用下面的命令可以离线重算这些摘要。

~~~bash
python -B systems/mistral/verify.py
python -B systems/nano/check_results.py
~~~

[实验说明和复现命令](../systems/mistral/README.md) 包含两组日常问题、错峰请求、代码长输入和单层专家实验。[原始统计](../systems/mistral/data/http.json) 保留每一路的时间、首 token、正文计数、结束原因与重叠时间。3B 的 W4 组长从 128 缩到 32，在 1,876 个位置上与 BF16 的首选 token 一致率由 78.52% 提高到 84.22%。这个指标只能反映量化后的输出分布变化。它不能证明模型在数学、代码等任务上的能力保持不变。

# 用 Sonata 跑 Mistral 系列模型

[论文依据与实验设计](research.zh.md) · [数据与英文复现命令](../systems/mistral/README.md)

先选 [Ministral 3 3B Instruct BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) 或 [Mistral 7B Instruct v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)。前者适合先体验异步调度和四路聊天，后者适合检查短回答的首 token 延迟。两者都从官方 safetensors 加载。服务默认保留浮点权重，显式加 `--w4 128` 才在加载时执行 Sonata 的 4 bit 量化。

## 先看这台机器能做什么

建议新建 Python 3.10 或更高版本的虚拟环境，按显卡和系统选好 PyTorch 版本。在项目根目录执行以下命令。前两条检查不需要模型，最后一条只显示计划。

~~~bash
python -m pip install .
sonata doctor
sonata models
sonata models --summary
sonata models --task text --tested
sonata models --task vision --tested
sonata models --task score --tested
sonata models --vision-layout --max-weight-gib 10
sonata fetch Ministral-3-3B-Instruct-2512-BF16 --plan-only
~~~

| 目录标记 | 实际验证的内容 |
|---|---|
| `generation` | 完整权重已加载，跑过文本生成。不同型号的测试时长、精度和硬件可能不同 |
| `headers` | 用官方文件头检查文本张量的名字、尺寸、类型和字节数。尚未证明能完整生成 |
| `*-headers` | 草稿、语音、时序或向量模型的权重结构通过检查 |
| `*-run` | 对应任务已跑过完整权重，仍需结合输入和测试记录判断适用范围 |

[目录](../sonata/mistral_models.json) 收录 72 份固定版本配置，共核对 1,743 个 safetensors 文件头。其中 59 份用文本解码器，按用途分为 58 份语言模型和 1 份 Shieldstral 分类模型。34 份带已核验结构的图像编码器，属于交叉统计。另有 4 份语音输入、1 份语音合成、1 份向量、4 份时间序列预测和 3 份草稿权重。下载前先用 `sonata models --task text --tested` 确认哪些版本有完整生成记录。列表里的 GiB 只表示权重文件大小。

统计范围不含同一模型的 GGUF、ONNX 重打包版本，也不含需单独授权的模型、语种识别工具、物理模拟和纯在线服务。模型能完整运行、输出和参考实现一致、回答质量高、每路速度达标是四项独立结论。

### 结构、真实权重切片与完整推理

[结构检查](../systems/mistral/data/shapes.json) 用官方配置和文件头，在 PyTorch 的 meta 设备走一遍实际尺寸的前向路径。MoE 用预设编号选择专家，能检查矩阵尺寸和缓存衔接，无法证明路由分数正确。

[切片检查](../systems/mistral/data/slices.json) 为每份权重取一个矩阵的前 128 行，保留完整输入宽度和对应缩放系数。总计读取 42,958,848 个权重。用 NumPy 独立按位解码，再用 FP64 投影 4 条固定输入向量。Sonata 的 FP32 投影与它对比，72 项中最大的相对 L2 误差为 `5.46×10⁻⁷`。另将相同切片转为 BF16，用 Sonata 按 128 个值一组转 W4，投影误差中位数为 12.50%，最低 8.30%，最高 29.12%。这些数字只能说明这组选定矩阵的误差，无法推算成答题正确率。范围读取只校验对应字节，仍需单独核对完整分片。

[复现实验](../systems/mistral/README.md#what-a-check-proves) 用约 73 MB 权重加文件头就能在普通电脑上复核切片。真正需要整套权重才能得到的运行记录，由 `--tested` 单独筛出。对照同一任务时可加 `--task`，例如 `vision` 只列实际接收过图像的版本。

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

### 8B 参考实现实际用了什么精度

使用官方 FP8 权重对照时，Transformers 5.7 即使收到 FP32 参数，实际的输入嵌入和输出头仍为 BF16。Sonata 把这两个张量的真实精度[记入对照数据](../systems/mistral/README.md#what-precision-did-the-reference-actually-use)。下面是未加 W4 时的结果。

- 相同的 10 token 提示下，三种配置的 8 步贪心结果都一致。Sonata 和参考都用 BF16 时，参考走 eager 的最大总变差距离为 0.01251，固定 SDPA 数学后端后为 0.02883。选中同一 token 仍可能对应不同的概率分布。
- 两张纯色图都回答了对应颜色。每张图的 39 个提示位置上，首选 token 和参考一致的有 36 到 39 个。这里检验了视觉输入路径，无法据此判断通用视觉能力。

### 8B 词表投影需要多长时间

Ministral 3 8B 的输出层有 131,072 行，每行 4,096 个 BF16 数，单独一张矩阵占 1 GiB。只生成两个新 token 时，也要给整张词表打分。实验选项 `--w4 128 --refine-head 128` 保留原矩阵，额外放一份约 272 MiB 的 W4 副本。先用 W4 选出 128 行，读取这些行的 BF16 权重重算，然后覆盖相应分数。其余行保留 W4 分数。若原本最优的行在初筛时被漏掉，这个方法无法保证恢复。

[固定隐藏状态](../systems/mistral/data/head.json)，每次两路，4 条提示各取 24 个位置。原始输出层用时中位数为 1.5018 毫秒，W4 为 0.4025 毫秒，加上重算为 0.4431 毫秒。相对同一批隐藏状态的 BF16 输出层，W4 的首选 token 一致数为 93/96，重算后为 96/96，概率分布的最大总变差距离由 0.115 降到 0.00214。隐藏状态本身来自 W4 主干，不能据此推断完整模型与 BF16 等效。

~~~bash
sonata serve-text models/mini8 --devices cuda:0,cuda:1 --replicas --threads 6 --slots 4 --capacity 4096 --chunk 256 --w4 128 --split-kv --fast-prefill --prompt-buckets 128 256 --refine-head 128
~~~

[同两组短输入的四路测试](../systems/mistral/data/http.json)使用相同种子与 2,048 token 的输出上限。每组取四路中正文速度最慢的一路，计入首 token 等待。移除最后一个选项后，16 批中 0 批达到每路 100 token/s，中位数 93.26，最低 86.77，61/64 次自然结束。加上重算后 14/16 批达标，中位数 104.24，最低 90.66，59/64 次自然结束。其中同时达标且四路都自然结束的是 11/16 批。两种配置会改变采样分布与回复长度。

再把短提示分桶改为 `--prompt-buckets 64 96 128 256` 后，15/16 批达标，中位数为 106.21，最低 99.55，首 token 中位等待从 78.62 降到 72.91 毫秒。58/64 个回答自然结束，同时满足速度和四路自然结束的批次为 10/16。使用完全一样的种子，改变填充长度仍会改变数值舍入和后续采样路径。

#### 根据激活幅度缩放，误差一定会降吗

[AWQ 的公式 4 和 5](https://arxiv.org/html/2306.00978v5)给出了一种搜索方法。对权重矩阵的一列乘上系数 $s$，对输入向量对应的分量除以 $s$，理想浮点乘积保持不变。做 W4 舍入后，组内哪些数能精确表示随之改变。Sonata 取每个输入通道激活绝对值的均值，再取 $\alpha$ 次幂。把所有通道的尺度同时除以最大值和最小值的几何平均数，控制数值范围。

[输出层的校准实验](../systems/mistral/data/scaling.json)固定 8 条校准提示和另外 8 条验证提示，每条采集 24 个位置。用自己的 W4 量化器测试从 0 到 1 的 9 档指数，组长 128。校准均方误差在 $\alpha=0$ 时最低，为 0.02292，$\alpha=1$ 时为 0.04535。算法选中了原始 W4，记录中的 `scaled` 和 `plain` 因此相同。这只检验了 8B 输出层在这组数据上的表现。

在 192 个验证位置上，W4 与 BF16 输出层的首选 token 一致 188 次。重算前 128 个候选后达到 192 次，平均总变差距离由 0.01534 降到 0.000294。此处比较的是相同隐藏状态下的输出分布，无法替代任务准确率。

[另外三层的投影](../systems/mistral/data/channels.json)使用相同的 8 条校准输入和 8 条留出输入。固定原先 W4 解码器的激活，单独换掉一个矩阵，对比它和 BF16 矩阵的输出。下表是留出集的相对 L2 误差，分母为 BF16 输出的范数。按校准集均方误差选指数，层号从零开始。

| 层 | QKV | 注意力输出 | 门控与上投影 | 下投影 |
|---:|---:|---:|---:|---:|
| 0 | 3.84% → 3.84% | 5.05% → 3.22% | 7.13% → 6.71% | 5.81% → 5.86% |
| 16 | 5.17% → 4.97% | 12.15% → 11.88% | 6.19% → 6.14% | 8.74% → 8.59% |
| 33 | 5.79% → 5.71% | 6.57% → 6.30% | 3.49% → 3.46% | 7.16% → 6.59% |

12 个矩阵有 10 个误差下降，1 个不变，1 个增大。按各自基线算误差降幅，中位数为 2.00%。第 0 层下投影给出了反例，校准时选出的指数 0.375 没有在留出集上取得改善。这个实验没有把一层的量化误差传入下一层，也没有更改 HTTP 服务的默认量化方式。

#### 是否要融合解量化和矩阵乘法

[合成输入的单层微基准](../systems/mistral/data/prefill_projections.json)中，4 种投影尺寸配 3 种输入长度。7 种融合内核配置中取最快的一个，仍只有 1/12 种尺寸组合快于临时展开矩阵再调用乘法。以 128 行输入为例，QKV、注意力输出、门控与上投影、下投影四次计时的中位数相加，临时展开为 1.563 毫秒，最快的统一融合配置为 2.764 毫秒。事先把 W4 矩阵展开成 BF16 并保留在显存中为 0.844 毫秒。合成测试没有计入注意力和服务调度。

`sonata serve-text` 的 `--expanded-w4-mib` 允许每张卡额外用指定大小的显存预存部分矩阵。搭配 `--w4` 和 `--fast-prefill` 使用，默认值为 0。它保存的是从 W4 展开的值，无法恢复量化时丢失的信息。读短块或逐步解码时仍用紧凑权重。可以先用 `sonata fit` 和同名选项估算开销。这个选项不存储用户消息，也不复用请求之间的 KV。

[8B 完整模型的固定输入回放](../systems/mistral/data/expansion.json)每次两路，预录宽度 64、96、128、256，实际长度各为宽度减 13 和减 2。每张卡的预算设为 5,120 MiB，实测单卡预填中位用时从 55.60、64.08、66.68、111.66 毫秒降到 46.44、54.93、57.45、102.32 毫秒。每种宽度取两路各 8 步，共 64 个位置，整张词表分数逐值一致。单卡 PyTorch 分配峰值由 7.30 增至 12.34 GiB。

回到四路 HTTP，保留四档输入宽度，每卡预存 5 GiB 后，首 token 中位等待由 72.91 降到 63.15 毫秒，每批最慢一路中位数从 106.21 增至 107.31 token/s。过线批次仍为 15/16，最低为 99.22。57/64 个回答自然结束，同时四路达标且都自然结束的有 9/16 批。虽然固定输入的分数一致，独立请求的到达顺序和分组不同，回复长度仍有变化，不能把整个速度差归因于预存。

#### 采样也会让 GPU 等待吗

服务端每步要拿回选中的 token，才能继续下一步。加上 `--capture-sampling` 后，GPU 复用单行和满批的计算图，CPU 仍然给每个请求维护自己的随机数流。中间批大小用常规路径，候选集概率不足时回到完整排序。

[固定分数和种子的双卡测试](../systems/mistral/data/sampler.json)中，1,920 次选择都与原实现一致，随机数流的最终状态也一致。1,344 次走预录形状，576 次走三行回退。每卡两路时，分布集中、需要全排序和混合贪心三种情况，采样往返中位耗时分别由 387、928、731 微秒降至 206、706、451 微秒。这里含取回 token 的时间，完整请求还要算模型、队列和网络。

[8B 四路完整请求](../systems/mistral/data/http.json)中，`sampler_8b` 在 `expand_8b` 的基础上开启了采样图。两组短输入共 64 条，每条 30 到 121 个输入 token，输出上限 2,048。16 批四路速度全部超过每路 100 token/s，每批最慢一路的中位数 110.69，最低 103.09，首 token 中位等待 64.73 毫秒。58 条自然结束，10/16 批同时达到速度目标且四路都自然结束。两次请求长度可能不同，无法把 107.31 到 110.69 的全部变化归因于采样图。

~~~bash
sonata serve-text models/mini8 --devices cuda:0,cuda:1 --replicas --threads 6 --slots 4 --capacity 4096 --chunk 256 --w4 128 --split-kv --fast-prefill --prompt-buckets 64 96 128 256 --refine-head 128 --expanded-w4-mib 5120 --capture-sampling
~~~

这条命令按两张 16 GiB 显卡测试，一张卡上的模型服务两路。CPU 做调度与随机数管理。权重计算在 GPU 上完成。CPU 专家卸载的结果见下文 Mixtral 和 Nano。

## CPU 和 GPU 怎样合作

如果一张卡放不下整个模型，先试按层划分。3B 有 26 层，下面让第一张卡算 10 层，CPU 算 6 层，第二张卡再算 10 层。各段保留自己的权重和上下文，中间结果跨设备传递。两条请求能在不同段落交错运行。同一条请求仍须按依赖顺序经过各层。

~~~bash
sonata generate models/mini --devices cuda:0,cpu,cuda:1 --layers 10 6 10 --execution queued --chat --prompt "解释 NUMA。" --prompt "为什么要做批处理？"
~~~

Mixtral 可以用 `--cpu-experts bfloat16` 把路由专家整个放在主存，传输激活、路由信息和计算结果。用 `--expert-cache-mib 4096` 则限定每个阶段的常驻专家空间，让异步搬运线程取回需要的权重。两者择一，当前均不能和通用版 W4 重打包同用。按层、按专家和整模副本是不同的性能实验。

如果本机使用 Linux，并装有 g++ 和 OpenMP，可以给原始 BF16 的 Mixtral 试 `--cpu-experts bf16-fma`。CPU 每次读取一小段 BF16 权重，把高 16 位放到 FP32 对应位置，补零后用向量指令执行乘加。权重数值保持原样，激活和累加器使用 FP32。它同时处理最多四行输入，让多个 token 复用同一份权重。8×7B 的专家文件映射约 84 GiB。若主存装不下常用页面，访问存储的时间可能占主导。

~~~bash
sonata fit Mixtral-8x7B-Instruct-v0.1 --ram-gib 96 --gpu-gib 16 --cpu-experts bf16-fma
sonata generate models/mix --devices cpu --dtype float32 --cpu-experts bf16-fma --threads 12 --chat --prompt "简要解释天空为什么是蓝色的。"
~~~

[8 线程矩阵实验](../systems/mistral/data/bf16.json) 采用随机 BF16 权重。每项计时预热一次、重复七次。单行输入、输出矩阵为 14,336 × 4,096 时，中位时间为 3.44 毫秒，预先展开为 FP32 的对照为 6.06 毫秒。矩阵转为 4,096 × 14,336 时，分别为 6.00 和 12.81 毫秒。单个矩阵的计时没有计入注意力、路由或传输。

### Mixtral 8×7B 的完整权重实验

[单路记录](../systems/mistral/data/probes.json) 的输入是 `Explain why the sky looks blue in one short sentence.`。使用 Instruct v0.1 的完整 19 个分片，共 93.41 GB。两张 RTX 4080 SUPER 各跑 16 层，CPU 是两颗 Xeon Platinum 8168。以下每行只有一次，首 token 和生成列均从加载完成后开始计时。24 个 token 全部碰到上限。

| 专家计算位置与格式 | 加载秒数 | 首 token 秒数 | 生成 24 个 token 秒数 |
| --- | ---: | ---: | ---: |
| 纯 CPU，12 线程 BF16-FMA | 4.27 | 16.01 | 29.65 |
| 双卡，按需搬 BF16 专家，每卡缓存 4 GiB | 0.85 | 17.45 | 114.04 |
| CPU 用 12 线程算 BF16 专家，双卡负责注意力等 | 1.95 | 5.14 | 19.23 |
| 双卡，加载时按 128 个值一组转 W4 | 59.03 | 6.02 | 7.82 |

这里四种方案都用 128 个 token 的分块上限。W4 第一次执行包含即时编译，CPU 权重通过文件映射访问，加载耗时也不包含后续的缺页。每卡的 4 GiB 缓存只能存 12 个完整专家。这次两卡合计 1,724 次未命中、0 次命中，需要读取约 607 GB 的源张量。该计数根据权重形状和数据类型计算，实际总线流量还需要单独测量。CPU 计算专家可让权重留在主存。

[参考对照](../systems/mistral/data/mixtral.json) 使用 Transformers 5.7.0 的 BF16 前向，按层把原始权重放在一张卡上。沿上述生成历史检查，每种方案都在 24 个位置选中了参考的首选 token。这是同一问题、同一段未完成的输出，无法据此判断任务准确率。

[四路纯 CPU 离线批次](../systems/mistral/data/offline.json) 用 24 线程，每路生成 16 个 token。首 token 约 28.30 秒，后续解码每路约 0.69 token/s，含首 token 每路约 0.32 token/s。另一组双卡 W4 实验只计预热后的 32 步固定历史回放。逐专家执行、设备端路由、设备端路由加 CUDA Graph 三种方式的每路中位数为 14.62、22.20 和 25.72 token/s。各自重复三次。后两者输出逐值相同。与第一种比较时，四路共 132 个位置首选 token 相同，概率分布的最大总变差距离仍达 0.291。这些回放速度不包含提示处理、采样和 HTTP 开销。

对于官方 MXFP4 和 NVFP4 格式的专家，Linux 用户还可试 `--cpu-experts packed`。首次运行会用本地 g++ 和 OpenMP 编译随包提供的 [CPU 内核](../sonata/cpu_fp4.cpp)。在支持 AVX-512 的机器上，它每次读 8 字节，取出 16 个 4 bit 编码，在寄存器里查表、乘组缩放系数，再和激活做 FP32 点积。专家权重留在只读文件映射里，加载时无需为所有专家分配展开后的浮点矩阵。主存不够时，读盘和缺页仍可能拖慢推理。

~~~bash
sonata generate models/nano --devices cpu --threads 12 --cpu-experts packed --prompt "The capital of France is" --max-new-tokens 8
~~~

上例使用本地的 `NemoChonk-Nano-95B-A7B-Preview`。在 12 线程的两次短测试中，分块大小 64 和 2 的 8 个输出 token 与原来的 2 GiB 专家缓存路径逐个一致，加载后的耗时分别为 12.98 秒和 9.45 秒。原路径两次为 66.33 秒和 73.07 秒。重复运行、文件页缓存和机器负载都会影响耗时。[生成记录](../systems/mistral/data/probes.json)

当全部专家都能以 W4 装进显存时，可在 `--w4 128` 后加 `--routed-w4`。每个 CUDA 任务直接从设备内存读取本轮专家编号，最多支持 16 行解码。多行提示仍可复用同一份压缩矩阵。对于 Mistral 4 的低秩注意力，还能单独试 `--latent-kv`，用更多计算换取更小的 KV 缓存。此功能要求保留浮点 KV 投影，不能和 W4 重打包同时开启。

### 常用专家留在显存能省多少时间

`--cpu-experts bf16-fma --hot-experts 2` 让每个放在 CUDA 的路由层按首次分块的激活次数挑选最多两个专家，没填满的空位留给后续输入。选满后固定到模型关闭。CPU 仍持有源权重。命中时先把计算交给 GPU，空出来的时间用来执行 CPU 上的其余专家，再按原顺序合并结果。服务预热时不挑专家，首个用户的提示仍会影响后续请求。

[Mixtral 复测](../systems/mistral/data/hot.json) 固定同一颗 CPU 的 12 个物理核，两张卡各 16 层。先用一条输入选择常驻专家，接着用没参与选择的三条输入轮换测试顺序。每条固定相同历史，跑 16 步，解码速度不计首个 token。

| 每层常驻数 | GPU 处理的专家行数，含提示 | 单路解码中位数 | 单独加载的每卡分配峰值 |
|---:|---:|---:|---:|
| 0 | 0 / 7,936 | 2.47 token/s | 1.51 GiB |
| 1 | 1,269 / 7,936 | 2.77 token/s | 6.76 GiB |
| 2 | 2,373 / 7,936 | 3.14 token/s | 12.01 GiB |

三档各 48 次首选 token 都与基线相同。轮换测试共用已装好的 21 GiB 专家池，表中显存取自分别启动的三个进程。单独启动时同一输入的解码速度是 1.67、1.97、2.23 token/s，各 24 步均与 BF16 参考一致。缺页、装入专家的开销和输入内容都会影响速度。

### Nano 的结果能复现吗

[Nano 在不同进程中的首轮用时](../systems/mistral/data/nano_hot.json)变化很大。先前无常驻的热跑约 5.00 token/s，在一次重新加载后常驻 16 个专家仅 0.75 token/s。这不能把差异单独归因于常驻数量。新版 MXFP4 解码用指数和 4 bit 编码联合查表，修复了原 GPU 展开路径的非法内存访问，16 步首选与两个基线相同。

[同进程复测](../systems/mistral/data/hot.json)在 28 个路由层各保留 16 个专家的池，共 5.25 GiB。按 0、8、16 个名额轮换启用，在三条留出提示上各跑 12 步。CPU 直接计算 MXFP4，常驻权重展开成 BF16。表中只算首 token 之后的单路解码速度。

| 每层启用数 | GPU 处理行数，含提示 | 解码中位数 | 固定历史首选 token 一致 |
|---:|---:|---:|---:|
| 0 | 0 / 34,720 | 5.553 token/s | 36/36 |
| 8 | 7,684 / 34,720 | 5.717 token/s | 36/36 |
| 16 | 11,102 / 34,720 | 5.786 token/s | 36/36 |

这里测的是通用混合后端。两卡各放 20 层，CPU 使用同一颗处理器的 12 个物理核。专用 Nano 服务使用不同的执行路径。预热和文件页缓存状态也会影响结果，当前保持按需开启。

### 显存一样，应该给哪一层多放几个专家

[同预算对照](../systems/mistral/data/placement.json)使用 Mixtral 的 BF16 权重。每张卡固定放 32 个专家，占 10.5 GiB。4 条校准提示各取 12 步解码，记录每层选择的专家对。每层固定一对专家，用同一条随机向量分别测量 GPU 命中 0、1、2 个专家的总用时，包含主存交接和 CPU 计算。跨层中位数为 7.94、4.43、1.25 毫秒。

对一个候选集合，先数每个 token 选中的两个专家有几个在集合里，查表后求均值。每层有 8 个专家，可以枚举全部 256 种子集。对每种容量留下代价最低的集合，再用动态规划分配每张卡的 32 个位置。代码见 [residency.py](../sonata/residency.py)。专家多于 10 个时只比较按频次排序的前若干个，不能保证找到全局最优布局。

| 分配策略 | GPU 处理的专家行数，含提示 | 单路解码中位数 | 固定历史首选 token 一致 |
|---|---:|---:|---:|
| 每层两个，层内按频次 | 4,668 / 15,872 | 3.896 token/s | 96/96 |
| 全卡按频次 | 4,686 / 15,872 | 3.843 token/s | 96/96 |
| 全卡按预计耗时 | 4,552 / 15,872 | 3.943 token/s | 96/96 |

同样的三条留出输入各跑两轮，第二轮改变顺序。按耗时分配在 6 次配对中快了 5 次，单次变化从 −2.30% 到 +3.42%。校准花了 60.41 秒，测表花了 10.92 秒，切换常驻权重另计。表中只算首 token 之后的 15 步，不能代表四路服务。收益很小，单凭 GPU 命中率也判断不了延迟。当前只在基准脚本里应用跨层分配。

### 双卡按层分工时减少等待

`--pipeline-groups 4` 把四个槽位分成四组，分别持有 KV。A 组进入第二张卡，B 组就能在第一张卡开始计算。每次交接用 CUDA 事件保证依赖。它需要至少两个 CUDA 阶段和图捕获，不能与复本、提示分桶或纯 CPU 同时使用。

[固定历史回放](../systems/mistral/data/pipeline.json) 的 Mixtral W4 双卡四路每次跑 32 步，重复五次。分 1、2、4 组的每路中位数分别是 25.64、30.23、31.25 token/s。132 个固定位置和 16 个长短不齐的位置都没出现首选 token 变化，但概率分布最大总变差距离达到 0.112。换成小型合成网络，四组反而慢 52.7%。

[四路 HTTP](../systems/mistral/data/http.json) 每种方案各跑 6 批。分 4 组后每批最慢一路的正文速度中位数从 22.20 提高到 25.63 token/s，最低从 21.62 到 25.00。首 token 中位延迟从 378.31 增至 395.16 毫秒。输出上限为 640 个 token，自然结束分别有 22/24 和 21/24，长度有变化。两种方案都未达到每路 100。详见[复现命令](../systems/mistral/README.md#overlap-for-a-model-split-across-two-cards)。

### 对齐 Mistral 4 的注意力分数

同一份输入在不同版本的参考实现上可能选中不同的 token。Leanstral、Mistral Large 3 和 Mistral Small 4 用到的低秩注意力有两种缩放约定。生成命令和服务端都支持 `--mla-scale`。

| 选项 | 注意力分数乘数 | 复现目标 |
|---|---|---|
| `base`（默认） | $1/\sqrt{d}$ | [Transformers 5.7.0](https://github.com/huggingface/transformers/blob/v5.7.0/src/transformers/models/mistral4/modeling_mistral4.py) 和现有 Sonata 默认值 |
| `yarn` | $g^2/\sqrt{d}$ | [Transformers 5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/mistral4/modeling_mistral4.py) 对上述模型的行为 |

这里 $d$ 是查询与键的单头维度，$g=1+0.1m\ln(\max(f,1))$，$m$ 和 $f$ 分别取自 `mscale_all_dim` 与 `factor`。这个额外乘数作用于 softmax 之前的分数。它和每个位置上的旋转变换是两步独立计算。两条路径都可以使用普通 KV 或 `--latent-kv`。默认值不随本机安装的 Transformers 版本变化。

[缩小模型对照](../systems/mistral/data/variants.json) 保留了 54 份配置的头维度、分组比、位置编码参数等，用随机权重分别对齐上述两个版本。每个版本有 126 次对照、2,898 个预测位置，首选 token 全部相同。只换成另一种缩放时，同样的输入有 22 个位置发生变化。测试在部分用例中将位置编号移至 YaRN 边界和上下文末尾，每次实际计算 23 个 token。这组实验只验证计算路径，不能证明全量权重的准确率、长文档容量或速度。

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
sonata fetch Mistral-Multimodal-Embed-1B --output models/embed
sonata embed models/embed --stream-weights --text "一辆自行车"
sonata embed models/embed --stream-weights --image bicycle.jpg
sonata embed models/embed --stream-weights --frames frame1.jpg frame2.jpg frame3.jpg
sonata transcribe models/vox --audio speech.wav
sonata speak models/tts --text "Good morning." --output morning.wav
~~~

[1B 向量模型的完整权重测试](../systems/mistral/data/embed.json) 覆盖三条文本、三张图片和一组三帧输入。每次返回 1,024 维单位向量。三张纯色图分别匹配到了同色文字。这个例子演示跨模态检索，无法衡量真实图片的检索质量。

加上 `--stream-weights` 后，矩阵以原有格式映射到主存，计算时逐个转换到目标类型。词表只取输入所需的行。适合主存或显存紧张、偶尔查一次的情况，重复查询会多次转换或传输。在四号机的两段 CPU 测试中，两种 FP32 路径对这 7 条输入给出逐值一致的结果。与发布方参考实现的最大绝对误差为 $8.36\times10^{-6}$。Windows 上的流式矩阵路径也通过了相同的三色匹配。

向量模型使用 `Mistral-Multimodal-Embed-1B`，也能接收 `--image` 或按时间排序的 `--frames`。转录使用本地音频文件，包括标有 Realtime 的检查点。合成使用 [Voxtral 4B TTS](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) 的指定预置声音，该模型权重有非商用限制。草稿模型须和对应主模型配对，`sonata models --task draft --json` 可以查看对应关系。

### Voxtral 音频结束与转录错误

[4B Realtime 的两段合成语音](../systems/mistral/data/audio.json)使用 CPU FP32，Sonata 和 Transformers 共用前处理后的音频特征。两段输出分别为 46 和 84 个 token，包含控制符，两端逐一相同。第一段原句中的 nine 被两端都识别成了 night，第二段文字与原句一致。这能检验实现差异，无法评估真实说话人的识别率。

文件转录返回 `finish_reason`。`eos` 表示模型输出了结束符，`audio_end` 表示音频位置已用完，`length` 表示先碰到输出上限。两份早期记录中的 `finished` 只表示是否出现结束符。

### Shieldstral 文档与图像分类

安装 `.[chat]` 后，用 [Shieldstral](https://huggingface.co/mistralai/Shieldstral-1.0-3B) 的本地目录运行下列命令。

~~~bash
sonata score models/shield --query "Does the document mention a train?" --document "A train arrives at noon."
sonata score models/shield --query "Is the image mostly red?" --image patch.png
~~~

每次只做一次前向判断，从最高的 20 个分数里各取一个最强的 yes 和 no，再归一化。若 `both_in_top20` 为假，分数可能饱和到 0 或 1，不能直接当成可信概率。[四个输入](../systems/mistral/data/shield.json) 各跑两种系统提示、两种分块，16 次首选 token 均与 Transformers 相同。两者共用相同输入 ID 和像素。用官方提示时 yes 分数最大相差 `2.80×10⁻⁶`。在“图片是否以红色为主”这个问题上，红图和蓝图的 yes 分别只有 0.480 和 0.427，两个实现都误判了红图。

## 如何复核性能

四路验收时，先算每路正文 token 数除以完整请求时间，然后取四路最慢值。v0.9.0 的 3B、7B 双卡复本在 16 组短请求中都达到每路 100 token/s。最低值分别是 111.15 和 102.59。3B 的输出上限为 3,072 个 token，7B 为 2,048，两者均有 64 个自然结束的回答。这里每张卡都存有完整模型，不能外推到卸载专家的大模型。用下面的命令可以离线重算这些摘要。

~~~bash
python -B systems/mistral/verify.py
python -B systems/nano/check_results.py
~~~

[实验说明和复现命令](../systems/mistral/README.md) 包含两组日常问题、错峰请求、代码长输入和单层专家实验。[原始统计](../systems/mistral/data/http.json) 保留每一路的时间、首 token、正文计数、结束原因与重叠时间。3B 的 W4 组长从 128 缩到 32，在 1,876 个位置上与 BF16 的首选 token 一致率由 78.52% 提高到 84.22%。这个指标只能反映量化后的输出分布变化。它不能证明模型在数学、代码等任务上的能力保持不变。

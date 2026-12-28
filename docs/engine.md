# 从一条请求到四槽混合推理

从仓库根目录运行。先按 [README](../README.md) 编译 CPU 版本。尝试只改一个参数，把槽位从 4 减到 1，看第 5 个请求何时能开始。标准输出是按提交顺序排列的答案，逐轮记录写到标准错误。

~~~sh
./build/pocketroute --batch models/shift.prc 3702= 0007= 1111= 0123= 2026= --slots 4 --chunk 2 --trace
~~~

~~~text
3702= 3207
0007= 8234
1111= 2345
0123= 4444
2026= 7436
~~~

## 一个可嵌入的 C++ 调度器

~~~cpp
#include "engine.hpp"
#include <iostream>

int main() {
    auto model = pr::Model::load("models/student.prc");
    pr::Engine engine(model, 4, 2);
    auto first = engine.submit({3, 7, 0, 2, 10}, 4);
    auto other = engine.submit({0, 0, 0, 7, 10}, 4);
    engine.tick();                      // 每路先缓存两个位置
    engine.cancel(other);               // 其余请求的 KV 保持原状
    engine.submit({1, 2, 3, 4, 10}, 4);
    while (!engine.empty()) {
        auto t = engine.tick();
        for (int i = 0; i < t.count; ++i) {
            const auto& event = t.events[i];
            if (event.id == first) std::cout << event.step.next();
        }
    }
    std::cout << '\n';                  // 2073
}
~~~

| 决策 | 源码 | 约定 |
|---|---|---|
| 让下一个请求占用空槽 | [Engine::tick](../include/engine.hpp) | 先进先出，每轮开始时补位，最多 4 个活跃请求 |
| 生成当前位置的路由 | [Session::route](../include/pocketroute.hpp) | RMSNorm、注意力、残差、路由打分、top-2 |
| 把输入按专家号归组 | [Dispatch::append](../include/engine.hpp) | 一个任务由本轮行号和 top-2 分支号唯一确定 |
| CPU 重用权重 | [Projection::grouped](../include/pocketroute.hpp) | 每行按列顺序累加，先解一次权重再供多条输入使用 |
| GPU 并行 | [grouped_moe](../src/cuda_experts.cu) | 每个非空 GPU 专家一个线程块，块内共享中间激活 |
| 合并与重新采样 | [Engine::tick](../include/engine.hpp) | 两支都完成后再按路由排名加权，取最大 logit |
| 取消、故障恢复 | [tests/engine.cpp](../tests/engine.cpp) | 测试覆盖等待中、生成中、重新占槽和失败重试 |

模型由调用方持有，在所有会话结束前保持不变。一个调度器由一个线程驱动，只在两轮之间提交或取消请求。请求 ID 从 1 递增，槽号从 0 开始且会复用。当后端抛出异常，本轮没有已提交的输出。每路 KV 只追加，因此退回本轮前的长度即可复用旧前缀。新占用的槽仍归当前请求所有。设备出错时可先检查故障，再使用 CPU 后端重试。

### 每轮可以先做多少工作

一次 tick 允许每路处理最多 chunk 个只写 KV 的前缀位置，再算至多一个生成位置。只有前缀足够短的请求会进入本轮专家计算。一个槽还在读前缀时，其他槽能先输出。这里使用的单层模型直接从位置嵌入和 token 嵌入得到 K、V。若改成多层 Transformer，需要先计算前层的隐藏表示，不能原样跳过所有前缀的 MLP。

长度为 L 的提示要生成 N 个 token，只需写入 L + N − 1 个位置。最后一个提示位置已经预测出第一个新 token。因而示例的 5 个输入位置和 4 个输出刚好能装进 8 个位置的上下文。词表 ID 0 到 9 表示数字，10 表示等号。随附训练任务只覆盖四位数加等号。调度回归会使用其它长度的合法输入，检查的是和逐路执行的一致性。

### 读一次权重到底省了什么

第二轮有八份分支工作。设四个专家的输入数 n 分别为 2、1、2、3，某个投影单份权重有 P 个系数。串行逐请求需要解码 8P 次。按专家归组后需要解码 4P 次，乘加仍为 8P 次。少解包不一定能加快整机，实际时间还包括收集输入、拷贝、同步和回填。CPU 缓存命中也会改变内存流量。在较小的模型上，单路标量路径有可能更快。

## 选两个专家放到 GPU

下面是 Linux、NVIDIA L40 的构建示例，需要 CUDA Toolkit、支持 C++17 的编译器和 CMake 3.20+。其它显卡请设置与设备相符的架构编号。启用 CUDA 的测试需要可用的 GPU。CPU 构建不依赖 CUDA。

~~~bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DPOCKETROUTE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-cuda --parallel 4
ctest --test-dir build-cuda --output-on-failure
CUDA_VISIBLE_DEVICES=0 ./build-cuda/pocketroute --batch models/shift.prc \
  3702= 0007= 1111= 0123= 2026= --chunk 2 --gpu-mask 5 --trace
~~~

| 十进制掩码 | 二进制 | GPU | CPU |
|---|---|---|---|
| 0 | 0000 | 无 | 0、1、2、3 |
| 5 | 0101 | 0、2 | 1、3 |
| 10 | 1010 | 1、3 | 0、2 |
| 15 | 1111 | 0、1、2、3 | 无路由专家 |

掩码决定权重放在哪里。每个 token 选哪两个专家仍由模型决定。注意力、路由、输出层、KV 和调度都在 CPU。GPU 权重在后端初始化时复制一次，CPU 仍保留完整权重。W4 权重在 GPU 上也保留打包形式，缩放系数加载时转为 FP32。

1. 只收集选中 GPU 专家的任务，在页锁定的主机缓冲中准备本轮激活和索引。
2. 将输入拷贝、CUDA 内核和结果回传依次提交给同一条非阻塞流。每个块有 64 个线程，每个线程负责一个输出坐标，最多共享四条输入的权重。
3. 主线程同时算 CPU 专家。若本轮无 GPU 专家，完全走 CPU 路径。
4. 等待 GPU 完成，再按请求和分支回填，最后按 top-2 排名合并。这使结果不依赖两个设备的完成顺序。

单个后端实例只使用一张卡。初始化、执行和释放期间不切换当前 CUDA 设备。这个实验按固定掩码切分专家，暂未实现按热点换入和跨卡通信。小模型用来验证执行路径，GPU 启动和数据搬运成本可能远大于计算本身。

## 如何验证

- [CPU 回归](../tests/engine.cpp)在三个模型上分别覆盖 1～4 个槽、四种前缀块大小和 16 种专家划分。划分测试在 CPU 上执行两份互补集合。每个模型 36,864 次请求、102,272 次输出，逐步对照单路的路由、logits、预测值与 KV 位置。这里重复了相同合成输入，次数不代表独立样本量。
- [CUDA 回归](../tests/device.cpp)直接比较 CPU 和混合后端，覆盖 15 个非零掩码、所有有序的 top-2 组合、1 到 4 路、原始存储和展开存储。数值检查阈值为 2e−5 × (1 + max(|a|, |b|))，还会检查每轮的专家选择和生成 ID。
- 使用 CUDA 12.6、SM 89 和 GCC 11.4，在两张 L40 上分别单卡运行。每卡每个模型比较 243,600 个数值，其中完整调度产生 1,200 次输出。本次共比较 1,461,600 个数值，观察到最大绝对误差为 0。编译选项关闭 CUDA 浮点乘加融合。跨硬件、编译器或不同输入可能出现浮点差异。
- 当前 CI 执行无 GPU 的 C++ 和 Python 测试。要单独复现设备检查，可依次运行下列命令，每次使用一张空闲的卡。

~~~sh
./build-cuda/check_device models/reverse.pr
./build-cuda/check_device models/student.prc
./build-cuda/check_device models/shift.prc
~~~

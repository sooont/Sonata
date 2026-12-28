# PocketRoute

A small C++17 MoE inference engine you can read end to end. Run four independent sequences, reuse packed W4 weights across requests, or place selected experts on one CUDA device. Includes three trained toy checkpoints and a PyTorch compression lab.

[四路调度与 CUDA](docs/engine.md) · [量化格式](docs/format.md) · [剪枝和蒸馏](docs/compression.md) · [性能测量](docs/benchmark.md)

一个可以从训练脚本读到点积内核的单层 MoE 推理项目。输入 `3702=`，倒序模型生成 `2073`，另一份权重生成倒序后逐位偏移的 `3207`。任务规则只在训练和测试中使用，C++ 推理靠模型权重逐步选出符号。

| 随附模型 | 参数数 | 文件大小 | 专家中间宽度 | 专家权重 |
|---|---:|---:|---:|---|
| [教师](models/reverse.pr) | 17,472 | 69,892 B | 48 | FP32 |
| [学生](models/student.prc) | 5,696 | 16,135 B | 8 | 4 位编码，每 8 个权重共用一个 FP16 缩放系数 |
| [倒序加偏移](models/shift.prc) | 17,472 | 29,959 B | 48 | 与学生相同的 W4 格式 |

## 一轮里发生了什么

四个请求分别选两个专家。把八份工作按专家号归组，只把每份权重解包一次供同组请求使用。每条请求有独立的 KV 缓存，结果按原来的 top-2 顺序合并。默认只需要 CPU。可选的 CUDA 后端会在 GPU 上常驻指定专家，CPU 可以同时算其余专家。

```sh
./build/pocketroute --batch models/shift.prc 3702= 0007= 1111= 0123= 2026= --chunk 2 --trace
```

```text
tick=1 active=4 queued=1 prefix=8 emitted=0 fan_in=0,0,0,0
tick=2 active=4 queued=1 prefix=8 emitted=4 fan_in=2,1,2,3
  request=1 slot=0 KV=5 experts=3,2 token=3
```

第 2 轮的最后一列表示 0～3 号专家分别接到 2、1、2、3 条输入。第 5 个请求在排队。用 [Engine::tick](include/engine.hpp) 可以在两轮之间提交新请求或取消某一路。随附模型的上下文只有 8 个位置，用来研究计算与调度。项目当前支持 PR01、PRC1 两种格式，无法加载 GGUF 或运行 DeepSeek。

**先做两个对照。** 关闭专家，倒序模型依然全部答对，偏移模型只答对 100/10,000。保留相同的专家数值，只改变展开时机与前缀计算，学生在 EPYC 9654 单核热运行下整次请求的配对加速比约 1.91×。这两个结果都仅适用于随附的微型模型和实验条件。

- [消融实验](docs/shift.md) · 一次看懂专家在哪里改变了答案。
- [性能实验](docs/benchmark.md) · 同一个模型的四条执行路径，附代码与逐轮数据。
- [工作集与 NUMA](labs/working_set/README.md) · Linux 可选实验，比较标量和 AVX-512 实现，观察矩阵变大后 W4 与展开权重的速度变化。普通推理无需 AVX-512。

教师最后四步的轨迹如下。

```text
prompt  in='='  KV=5  experts=0:0.699 3:0.301  out=2
decode  in='2'  KV=6  experts=0:0.958 3:0.042  out=0
decode  in='0'  KV=7  experts=2:0.846 3:0.154  out=7
decode  in='7'  KV=8  experts=2:0.912 0:0.088  out=3
2073
```

## 跑起来

在项目根目录执行。以下命令使用 CMake 3.20+ 和 C++17 编译器。全量测试用 Release 构建。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Linux / macOS 单配置构建

```sh
./build/pocketroute models/reverse.pr 3702= --trace
./build/pocketroute models/student.prc 3702= --trace
./build/pocketroute models/shift.prc 3702= --no-experts
./build/pocketroute models/shift.prc 3702=
./build/pocketroute --batch models/student.prc 3702= 0007= 1111= 0123= --trace
./build/pocketroute --bench models/student.prc
```

Windows PowerShell 使用 Visual Studio 生成器

```powershell
.\build\Release\pocketroute.exe models\reverse.pr 3702= --trace
.\build\Release\pocketroute.exe models\student.prc 3702= --trace
.\build\Release\pocketroute.exe models\shift.prc 3702= --no-experts
.\build\Release\pocketroute.exe models\shift.prc 3702=
.\build\Release\pocketroute.exe --batch models\student.prc 3702= 0007= 1111= 0123= --trace
.\build\Release\pocketroute.exe --bench models\student.prc
```

也可以从项目根目录无参数运行可执行文件，再键入四个数字。前导零有意义。命令行参数模式的标准输出只包含答案，轨迹写入标准错误。

普通推理默认跳过不影响输出的前缀计算。`--trace` 为显示全部路由而完整计算。`--expand` 在加载时把 W4 数值展开为 FP32。`--no-experts` 跳过路由和专家，会改变模型输出。基准模式用 `--csv` 输出每轮数据。

## 动手改一次模型

从仓库根目录运行。建议使用独立 Python 3.12 环境。只做 C++ 推理可以跳过本节。

```sh
python -m pip install -r requirements.txt
python tests/test_lab.py
python tools/trace.py 3702
python tools/compress.py --hidden 8 --value 16 --steps 100 --seeds 11 --save build/my.prc
./build/pocketroute build/my.prc 3702= --trace
```

最后一行在 Windows 多配置构建下改用 `.\build\Release\pocketroute.exe`。保存时使用新文件名。对比 `--value 8` 与 `--value 16`，看看保留更多注意力通道如何改变准确率和文件大小。

- [剪枝、蒸馏与量化](docs/compression.md) · 用相同初始化和训练批次比较两种损失函数。
- [逐专家混合精度](docs/mixed.md) · 只有一个专家能用 4 位时，应该选调用最多的那个吗？此实验在 Python 中运行。
- [权重格式与点积](docs/format.md) · 从字节推算一个权重，再核对 C++ 与 PyTorch。

## 源码导读

先读 [src/main.cpp](src/main.cpp) 的八次循环，再打开 [include/pocketroute.hpp](include/pocketroute.hpp) 的 `Session::step`。

1. **输入**。词表包含十个数字和等号。每步把词向量与当前位置的向量相加。
2. **注意力**。对输入做 RMSNorm，生成 Q、K、V。缓存本次的 K、V，只用当前 Q 和到目前为止的 K、V 计算注意力。每个会话有自己的缓存。
3. **专家**。路由器对四个专家打分，选前两个，重新归一化其权重。只执行这两个专家的两层网络，汇总输出并加上残差。
4. **生成**。输出层给 11 个符号打分，取分数最高者反馈给模型。等号那一步已预测出第一个数字，所以输入五个符号再反馈三个数字就能得到四位答案。

`Model` 持有只读权重，应比引用它的 `Session` 活得更久。下面是最小嵌入示例。

```cpp
#include "pocketroute.hpp"
#include <iostream>
int main() {
    auto weights = pr::Model::load("models/reverse.pr");
    pr::Session s(weights);
    for (int digit : {3, 7, 0, 2}) s.cache_token(digit);
    int id = 10; // '='
    for (int i = 0; i < 4; ++i) {
        id = s.step(id).next();
        std::cout << id;
    }
}
```

## 第一个实验

把输入从 `3702=` 改成 `3709=`。前三步的专家和权重应保持不变，因为后面的数字还没有进入缓存。对比第四步、等号处和三个反馈步骤。然后尝试给 `Projection::operator()` 中的 W4 循环加一条优化，用测试检查结果是否改变。这里的矩阵很小，测速结果不能外推到大模型。

## 训练与验证

单层、单头，D=32，专家 4 选 2，8 个缓存位置。教师使用 PR01，学生与偏移模型使用 PRC1。当前不解析 GGUF，也不能加载 DeepSeek。

仓库已包含权重。压缩脚本默认读取随附教师。本次使用 Python 3.12、PyTorch 2.16.0+cpu、NumPy 2.5.5。为保留现有文件，以下命令把训练结果和配套参考值另存到 build。

```sh
python tools/train.py build/new/reverse.pr
```

- 数字由脚本枚举，固定划分 9,000 组训练和 1,000 组留出测试。所附模型在留出部分的整串准确数为 1,000/1,000。重训可能因软件、硬件差异产生不同权重。
- [tests/check.cpp](tests/check.cpp) 对照每个模型的 PyTorch 八步轨迹，检查每步两个专家编号及所有 logits，绝对误差阈值为 0.0001。同时检查上下文越界、非法输入和重置。
- C++ 遍历 0000 到 9999，每个模型在自己的任务上正确 10,000/10,000。测试还逐步比较优化前后的预测、路由和 logits，并检查关闭专家后的正确数。该检查覆盖训练集，用于回归测试。没有验证任意长度数字的泛化。
- 测试只适用于配套 checkpoint 和参考轨迹。CI 配置包含 Ubuntu 和 Windows 的原生测试，以及独立的 Ubuntu Python 实验测试。

## 下一版想做什么

下一步把独立点积实验里的向量化思路接入实际推理路径，同时保留标量对照。欢迎提交带复现命令和对照结果的改动，见[贡献指南](CONTRIBUTING.md)。

## License

MIT，见 [LICENSE](LICENSE)。

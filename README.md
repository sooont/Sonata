# PocketRoute

A tiny C++17 MoE decoder you can read end to end. CPU only, with a trained checkpoint and a token-by-token trace. No ML runtime is needed for inference.

输入 `3702=`，看一个小模型怎样逐步生成 `2073`。它只学了四位数字倒序这一件事。权重来自本仓库的训练程序，推理没有调用外部模型、倒序函数或答案表。

```text
prompt  in='='  KV=5  experts=0:0.699 3:0.301  out=2
decode  in='2'  KV=6  experts=0:0.958 3:0.042  out=0
decode  in='0'  KV=7  experts=2:0.846 3:0.154  out=7
decode  in='7'  KV=8  experts=2:0.912 0:0.088  out=3
2073
```

## 跑起来

在项目根目录执行。需要 CMake 3.16+ 和 C++17 编译器。全量测试用 Release 构建。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Linux / macOS 单配置构建

```sh
./build/pocketroute models/reverse.pr 3702= --trace
```

Windows PowerShell 使用 Visual Studio 生成器

```powershell
.\build\Release\pocketroute.exe models\reverse.pr 3702= --trace
```

也可以从项目根目录无参数运行可执行文件，再键入四个数字。前导零有意义。命令行参数模式的标准输出只包含答案，轨迹写入标准错误。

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
    for (int digit : {3, 7, 0, 2}) s.step(digit);
    int id = 10; // '='
    for (int i = 0; i < 4; ++i) {
        id = s.step(id).next();
        std::cout << id;
    }
}
```

## 第一个实验

把输入从 `3702=` 改成 `3709=`。前三步的专家和权重应保持不变，因为后面的数字还没有进入缓存。对比第四步、等号处和三个反馈步骤。然后尝试给 `Matrix::operator()` 加一条优化，用测试检查结果是否改变。这里的矩阵很小，测速结果不能外推到大模型。

## 训练与验证

单层、单头，D=32，专家中间维度 48，4 选 2。8 个缓存位置，FP32 权重 17,472 个。PR01 文件由四字节 ASCII 标识加小端行主序浮点数组组成，顺序见 [tools/train.py](tools/train.py) 的 `save` 和 C++ 的 `Model::load`。当前不解析 GGUF，也不能加载 DeepSeek。

仓库已包含权重。只有重训才需要 Python、PyTorch 和 NumPy。本次使用 Python 3.12、PyTorch 2.16.0+cpu、NumPy 2.5.5。为保留现有文件，以下命令把训练结果和配套参考值另存到 build。

```sh
python tools/train.py build/new/reverse.pr
```

- 数字由脚本枚举，固定划分 9,000 组训练和 1,000 组留出测试。所附模型在留出部分的整串准确数为 1,000/1,000。重训可能因软件、硬件差异产生不同权重。
- [tests/check.cpp](tests/check.cpp) 对照 PyTorch 的一条八步轨迹，检查每步两个专家编号及所有 logits，绝对误差阈值为 0.0001。同时检查上下文越界、非法输入和重置。
- C++ 还遍历 0000 到 9999，所附权重输出正确 10,000/10,000。该检查覆盖训练集，用于回归测试。没有验证任意长度数字的泛化。
- 测试只适用于配套 checkpoint 和参考轨迹。CI 在 Ubuntu 与 Windows 上编译原生代码，不依赖 PyTorch。

## 下一版想做什么

先做 `--bench`，把输入处理、单步解码和专家计算分开计时。再加一个 INT8 矩阵乘路径，让同一模型可以比较 FP32 和 INT8 的大小、耗时与误差。后续可以用同一组测试学习专家权重的 CPU/GPU 放置。

## License

MIT，见 [LICENSE](LICENSE)。

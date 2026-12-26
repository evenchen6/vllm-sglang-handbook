# 从 Transformer 到 vLLM / SGLang

面向有深度学习与后台开发基础、刚开始接触 LLM 推理的工程师。学习路径固定在 **vLLM 0.36.0**（GitHub Release 于上海时间 2026-12-25 18:21 发布，UTC 2026-12-25 10:21），对照用 **SGLang 1.0.1**（GitHub Release 于上海时间 2026-12-22 13:08 发布，UTC 2026-12-22 05:08）。0.32.0 仍只作驱动回退（不支持 Qwen4，回退时 H20 用 `PROFILE=27b-fp8`）；从 0.35 换到 0.36 哪些照旧、哪些要改（以及回退到 0.32 要换回哪些数字），见实验指南开头。按手上的机器分两条轨道，均以 Gated DeltaNet（GDN）混合结构为核心：

- **T4 受限轨**：单张 T4（SM75，标称 16 GB，驱动 535.161.07），继续保留 `RedHatAI/Qwen3.5-9B-quantized.w4a16`（FP16 激活、短上下文），看显存与内核的边界。T4 不换 Qwen4：官方目前仅发布 35B-A3B 及其 FP8 版本，没有更小型号也没有官方 4-bit 权重，社区 W4A16 权重也要 39–59 GiB，16 GB T4 放不下。
- **H20 主线轨**：单张 H20（SM90，约 96 GiB），新主线为 `Qwen/Qwen4-35B-A3B-FP8`（3:1 的 GDN 线性注意力与 Qwen 稀疏注意力 + 每层 MoE + n-gram 嵌入表 + MTP；FP8 总权重约 56.0 GiB，其中约 19.1 GiB 的 n-gram 表默认放主机内存，GPU 实际约占 37 GiB），保留 `Qwen/Qwen3.8-27B-FP8`（及 BF16）作为对照组/旧基线（`PROFILE=27b-fp8`），看吞吐、前缀缓存、并发与 KV 容量。

内容：

- [图解手册](https://evenchen6.github.io/vllm-sglang-handbook/)：模型结构、生成时序、KV、分页、调度与选型。
- [T4 / H20 双轨实验指南](docs/t4-qwen35-lab.md)：先选轨道，再做环境检查（含驱动与 CUDA 13.2）、启动、流式体验、并发与前缀缓存对照、SGLang 1.0.1 对照。
- [原理补充](docs/generation-and-cache.md)：张量形状、首 token、控制 token、混合缓存与块大小、调度与性能瓶颈（T4 与 H20 两套屋顶线），并对照 DeepSeek 开源的 DeepInfer / deepseek-recipe 的做法（DeepInfer 只支持 SM100 / 昇腾 950，不在这两张卡上跑）；多卡时前缀命中怎样保持一致，对照 SGLang HiCache 的 LMSYS 文章，作为进阶旁注，单卡不跑。
- [实验记录模板](docs/experiment-template.md)：记录实际环境与结果。

## 开始

需要 Linux、可用的 NVIDIA 驱动、Docker 与 NVIDIA Container Toolkit；在 K8s GPU Pod 里没有 Docker 时见下文。先阅读实验指南第 2 节：vLLM 0.36.0 官方镜像与 PyPI 仍为 CUDA 13.2.1 构建（镜像 `vllm/vllm-openai:v0.36.0`，Python 3.14，`torch 2.14.0+cu132`），原生需要 R595+ 驱动，R580/R590 靠 CUDA 13 小版本兼容；驱动低于 R580 时，数据中心卡（T4、H20）在 R535/R570 上要加 `CUDA_COMPAT=1`（镜像自带 `cuda-compat-13-2`，NVIDIA 兼容矩阵列为支持 535+ / 570+，预期可行、未在真机实测）。0.33.0 起不再发布 CUDA 12 构建，0.36 也没有；兼容模式不行又不能升级驱动时，整体回退到 `VLLM_VERSION=0.32.0`（脚本改用 `v0.32.0-cu129` 镜像，H20 需改用 `PROFILE=27b-fp8`，实验数字也随之变回 0.32 的）。

```bash
git clone https://github.com/evenchen6/vllm-sglang-handbook.git
cd vllm-sglang-handbook

# T4（驱动 R535/R570 时加 CUDA_COMPAT=1）
bash scripts/serve-vllm-t4.sh
# H20（驱动 535.x；默认启动 Qwen4-35B-A3B-FP8，对照组加 PROFILE=27b-fp8）
CUDA_COMPAT=1 bash scripts/serve-vllm-h20.sh
```

已经在 GPU Pod 里、没有 Docker 时，把 Pod 镜像设成 `vllm/vllm-openai:v0.36.0`（镜像里的 `python3` 已装好 vLLM 0.36.0），再用同一组参数启动；el8 系统（glibc 2.28）上直接 pip 安装会卡在 llguidance 的源码编译，见指南第 2 节：

```bash
RUNTIME=native bash scripts/serve-vllm-t4.sh
CUDA_COMPAT=1 RUNTIME=native bash scripts/serve-vllm-h20.sh
```

服务就绪后，在同一机器的另一个终端运行（客户端只用 Python 标准库，Python 3.9 起即可）：

```bash
python3 examples/stream-bench.py --requests 1 --warmup 0 --show-output                               # T4
python3 examples/stream-bench.py --model qwen4-35b-a3b-fp8 --requests 1 --warmup 0 --show-output    # H20 新主线（Qwen4）
# H20 旧基线对照（PROFILE=27b-fp8）：--model qwen3.8-27b-fp8
```

T4 默认 `RedHatAI/Qwen3.5-9B-quantized.w4a16`、FP16 激活、4096 上下文、调度上限 1，首次关闭前缀缓存和 CUDA Graph 以缩小排障范围。H20 默认 `Qwen/Qwen4-35B-A3B-FP8`（需要 0.36.0 原生注册的 `Qwen4MoeForConditionalGeneration`、`--reasoning-parser qwen4`、`--trust-remote-code`），BF16 激活、32768 上下文、调度上限 64，前缀缓存和 CUDA Graph 按 0.36 默认打开，KV 显存交给默认的 extensible KV cache（T4 仍显式设 0.85 留余量）；`PROFILE=27b-fp8` 保留 `Qwen/Qwen3.8-27B-FP8` 作对照。客户端默认关闭思考。脚本固定模型 revision 与引擎版本（Docker 用 `v0.36.0` 镜像，原生方式检查 `vllm==0.36.0`；`VLLM_VERSION=0.32.0` 是唯一允许的回退），并让服务在 usage 里返回每条请求的 `cached_tokens`；`DRY_RUN=1` 先查看完整命令，脚本参数原样追加到引擎参数末尾。旧版手册的 vLLM 0.18.1 只作历史参照。

**验证状态：** 文档对照 vLLM 0.36.0 / SGLang 1.0.1 的源码、Release 说明、官方配方/cookbook、镜像元数据与模型卡整理；网页交互、脚本语法、参数拼装测试与 HTTP/SSE 客户端在本地验证。**本项目维护环境没有 T4 或 H20，vLLM 与 SGLang 官方文档也均未列出 H20，所有 T4 / H20 启动命令与性能表现均未在真机实测（仅按文档与源码判断预期可行）**；不提供虚构的显存峰值或 tok/s。R535 驱动上的前向兼容（vLLM 0.36 用 `CUDA_COMPAT=1` 与内置 `cuda-compat-13-2`，含 extensible KV cache 在 compat 驱动下的表现；SGLang 1.0.1 切到 CUDA 13.4 + PyTorch 2.15，镜像内是否自带 compat 目录尚未确认）同样未在真机实测。

## 仓库内容

| 路径 | 用途 |
| --- | --- |
| `index.html` | 无构建步骤的交互手册 |
| `scripts/serve-vllm-t4.sh` / `scripts/serve-vllm-h20.sh` | 两条轨道的入口，固定 `MACHINE` 后调用 `scripts/serve-vllm.sh` |
| `scripts/serve-vllm.sh` | 共享的启动逻辑：版本、模型 revision、各机器默认值与开关；`RUNTIME=docker`（默认）或 `RUNTIME=native` |
| `examples/stream-bench.py` | 流式问答、客户端延迟、并发闭环实验与每条请求的前缀命中 |
| `examples/trace-generation.py` | 可选：Qwen3.5-4B 的逐次前向、混合缓存与 CPU-GPU 同步观测（transformers ≥ 5.2） |
| `docs/` | 实验步骤、原理说明、结果模板 |

Qwen 的混合结构贯穿主线。先用普通因果注意力解释通用原理，再标出 Gated DeltaNet 的状态差异；不要求先学习旧模型。

## 本地检查

```bash
python3 -m unittest discover -s tests -v
python3 -m py_compile examples/stream-bench.py examples/trace-generation.py
bash -n scripts/serve-vllm.sh scripts/serve-vllm-t4.sh scripts/serve-vllm-h20.sh
shellcheck scripts/*.sh
git diff --check
```

协议测试使用本机模拟 HTTP/SSE 服务；启动脚本测试用假的 `docker` / `python` / `nvidia-smi` 检查两条轨道、两种运行方式拼出的命令；缓存形状测试用替身对象；文档一致性测试检查各处写的镜像版本与脚本默认值一致、没有引用不存在的 0.33+ CUDA 12 构建。都不需要 GPU；通过这些检查不代表 GPU 内核验证通过。

# laoyaoOps 核心设计

> **定位**：`laoyaoInfer` 推理生态的独立算子库，支持单独构建、版本管理与预编译分发（Python wheel），由 `laoyaoInfer` 的 Python GPU Worker（`layers/` 与 `attention/`）在执行进程内直接加载调用。  
> **核心技术栈**：**自研 CuTe DSL（离线 AOT 编译为独立 `.so`） + 部分 Triton**，运行时零编译器依赖、微秒级调用、原生兼容 CUDA Graph。

---

## 一、核心原则

1. **对外接口与内部实现彻底解耦**：
   - `api/` 按**算子语义**暴露统一、硬件无关、模型无关的 Python 接口（如 `laoyao_ops.kda_fused_decode`、`laoyao_ops.attn_residual`），`laoyaoInfer` 绝不感知具体 GPU 架构或后端实现。
   - `kernels/` 为内部实现目录，按 **GPU 架构 / 后端 → 基础 / 模型架构 / 模型专属** 组织，服务于同代卡底层原语复用与跨代卡物理隔离。
2. **离线 AOT 优先，运行期零编译开销**：
   - CuTe DSL 算子在构建期按「模型 × GPU 架构」Profile 离线编译并导出为标准 ELF `.o`，链接为独立共享库 `liblaoyao_ops.so`（TVM-FFI ABI）随 wheel 分发。
   - 推理运行环境只需极轻量的 `tvm_ffi` 运行时即可直接加载 `.so` 并零拷贝接收 PyTorch Tensor，无需安装 `nvidia-cutlass-dsl` 编译器链，消除启动期几十秒的 MLIR/PTX 编译卡顿。
   - **严禁静默回退（Fail-Fast）**：内部绝不提供任何隐式 fallback（既不从 CuTe DSL AOT 静默降级到 Triton/PyTorch，也不因对齐/形状/架构不匹配而偷偷走慢路径）；未命中预编译符号或违反张量契约时直接抛异常暴露问题。
3. **自研双栈清晰分工**：
   - **CuTe DSL（主力，AOT `.so`）**：吃满 Blackwell SM103 的 `tcgen05`（含原生 MXFP4/MXFP8 TensorCore）、TMA、Warp Specialization 与 PDL，负责 MoE Grouped GEMM、KDA 主计算、Sparse MLA / DSA、AttnRes TMA 融合及基础 Norm/激活/量化/采样核（通用 Dense BF16 GEMM 直接交由 cuBLASLt `nvjet_sm103`）。
   - **Triton（轻量 / 访存）**：负责 elementwise、Norm、SiTU、量化/cache 写入 prologue、Router/Sampling 等显式选定由 Triton 承载的算子；热路径固定变体支持通过 `triton.tools.compile` 冻结 AOT，其余源码随包 + 共享持久化缓存。
4. **通用动态 Shape 优先，不限制长度范围与上层白名单**：
   - 算子不得仅对少数写死的静态 shape 或人为长度范围（如 `M <= 64`）启用，避免向上层推理引擎转嫁 shape/长度判断复杂度。
   - 离线 AOT 必须提供基于 `SymInt` 的通用动态核覆盖任意合法维度与任意长度（`T / M / B` 无截断）；面向特定模型热点的静态 shape 特化只能作为内部零分支加速路径，对上层完全透明。
5. **严格遵守 `laoyaoInfer` 运行时契约**：全扁平 1D 变长输入、0 号槽位 padding sink、零 Host-Device 同步与全链路 CUDA Graph 兼容。

---

## 二、总体架构与目录骨架（方案 A）

```text
                       laoyaoInfer (layers/ · attention/)
                                       │
                                       ▼  稳定语义调用（零感知硬件与后端）
┌────────────────────────────────────────────────────────────────────────────┐
│  api/（对外接口与分发层）                                                    │
│  · 统一签名与张量契约校验 · 按 runtime SM 架构 + 静态 key 确定性路由         │
│  · 严禁静默回退：未命中预编译符号或契约不符直接报错（Fail-Fast）              │
└───────────────────┬────────────────────────────────────┬───────────────────┘
                    │ AOT 算子（精确查 manifest）         │ Triton 算子（显式路由）
                    ▼                                    ▼
┌─────────────────────────────────────┐  ┌───────────────────────────────────┐
│  _core/ + _compiled/<arch>/         │  │  kernels/（内部实现，按硬件隔离）   │
│  · liblaoyao_ops.so (TVM-FFI ABI)   │  │  · ref/    纯 PyTorch 数学真值     │
│  · manifest.json (symbol + 指纹)    │  │  · triton/ 跨代通用 Triton 核      │
│  · 零编译器依赖，直接 DLPack 调用    │  │  · sm100/  Blackwell CuTe DSL 源码 │
└─────────────────────────────────────┘  │  · sm90/   [预留] Hopper CuTe DSL  │
                    ▲                    └───────────────────────────────────┘
                    │ 离线构建：python -m laoyao_ops.aot build --profile ...
┌───────────────────┴────────────────────────────────────────────────────────┐
│  aot/（离线 AOT 构建流水线）                                                │
│  · profiles/<model>_<arch>.py（按模型×卡型枚举静态特化变体矩阵）             │
│  · CuTe DSL export_to_c(.o) + 静态链接 libcuda_dialect_runtime_static.a     │
│  · 合并链接 liblaoyao_ops.so 并写入 manifest.json                           │
└────────────────────────────────────────────────────────────────────────────┘
```

### 目录结构

```text
laoyaoOps/
├── coredesign.md                        # 本文档
├── pyproject.toml                       # 独立构建、依赖与 wheel 打包配置
├── docs/design/                         # 各重型算子详细设计文档
├── python/laoyao_ops/
│   ├── __init__.py                      # 顶层统一 API 导出
│   ├── _core/                           # 运行时底座
│   │   ├── arch.py                      # GPU 算力探测（sm_103a / sm_100a / sm_90a）
│   │   ├── dtypes.py                    # KVCacheFormat / ExecPhase 与 AOT dtype key 规范
│   │   ├── loader.py                    # manifest 解析、TVM-FFI .so 加载与符号缓存
│   │   ├── registry.py                  # AOT kernel spec 注册表与 key 规范化
│   │   └── workspace.py                 # 按 (device, stream) 隔离的只增工作区复用
│   ├── _compiled/                       # 离线构建产物（按精确 sm 架构分目录，打入 wheel）
│   │   └── sm103a/
│   │       ├── liblaoyao_ops.so         # 独立合并共享库（无 nvidia-cutlass-dsl 依赖）
│   │       └── manifest.json            # symbol → (op, key, arch, cuda/tvm_ffi 版本指纹)
│   ├── api/                             # 【对外暴露层】硬件无关、模型无关
│   │   ├── norm.py                      # rmsnorm / fused_add_rmsnorm / layernorm_fp32
│   │   ├── activation.py                # silu_and_mul / situ_and_mul / situ_and_mul_mxfp8_quant
│   │   ├── quant.py                     # mxfp8_quant / fp8_quant
│   │   ├── attention.py                 # mla_output_gate / kda_* / dsa_* / sparse_mla_* / full_attn
│   │   ├── moe.py                       # moe_routing / mxfp4_grouped_gemm / latent_moe_*
│   │   ├── residual.py                  # attn_residual
│   │   └── sampling.py                  # fused_sampling
│   ├── kernels/                         # 【内部实现层】先按 GPU 架构/后端，再按模型架构/模型
│   │   ├── ref/                         # 纯 PyTorch 参考真值（专供单测精度基准）
│   │   │   ├── basic.py
│   │   │   ├── kda.py
│   │   │   ├── mla_dsa.py
│   │   │   ├── moe.py
│   │   │   └── kimi_k3.py
│   │   ├── triton/                      # 显式由 Triton 承载的算子实现
│   │   │   ├── basic/                   # rmsnorm / situ_and_mul / quant / sampling
│   │   │   ├── kda/                     # prologue / conv1d
│   │   │   ├── mla_dsa/                 # indexer_prologue / kv_cache_insert
│   │   │   ├── moe/                     # routing
│   │   │   └── kimi_k3/                 # attn_res_triton
│   │   ├── sm100/                       # Blackwell (SM100/SM103) CuTe DSL 实现
│   │   │   ├── _utils/                  # Blackwell 公共原语（tcgen05 / TMA / PDL / swizzle）
│   │   │   ├── basic/                   # norm / activation / quant / sampling / mla_output_gate
│   │   │   ├── kda/                     # 按阶段拆：prefill/{chunk_kkt,chunk_h,chunk_o} · decode/fused_decode
│   │   │   ├── mla_dsa/                 # 按阶段×精度拆：prefill/ & decode/ 下独立实现 bf16 / fp8 / fp8_ds / mxfp4
│   │   │   ├── moe/                     # 按阶段拆：prefill/ & decode/ 下独立实现 grouped_gemm_mxfp4
│   │   │   └── kimi_k3/                 # attn_res_tma / latent_moe_tail
│   │   └── sm90/                        # [预留] Hopper CuTe DSL（wgmma，与 sm100 隔离）
│   └── aot/                             # 【离线 AOT 构建器】
│       ├── __main__.py                  # CLI: python -m laoyao_ops.aot build --profile ...
│       ├── compiler.py                  # CuTe DSL export_to_c(.o) → 合并链接 .so → manifest
│       └── profiles/
│           └── <model>_<arch>.py        # 按「模型 × GPU 架构」声明静态变体矩阵
├── tests/                               # 单元测试（精度 vs ref + CUDA Graph + 槽 0 边界）
└── benchmarks/                          # 单算子与关键 shape 性能基准
```

### 阶段（Prefill / Decode）与精度/格式拆分原则

Attention、Linear Attention 与 MoE 在不同执行阶段与不同量化格式下的算法和微架构路径截然不同，统一遵循以下拆分规则：

1. **Prefill / Decode / Verify 显式分离**：
   - **Attention 与 KDA**：对外 `api/` 直接提供 `*_prefill` 与 `*_decode`（及后续投机解码 `*_verify`）独立入口，内部 `kernels/` 按 `prefill/`、`decode/` 分目录：
     - **KDA**：`prefill/` 走 TensorCore 块级 WY 算法（`chunk_kkt` / `chunk_h` / `chunk_o`），`decode/` 走单步带宽受限三合一融合递推（`fused_decode`），`verify/` 走 `replayssm_verify`；
     - **Sparse-MLA + DSA**：`prefill/` 走 ragged/chunked MHA + 大批量 causal Indexer，`decode/` 走权重吸收 MQA（`W_UK`/`W_UV`）+ split-KV + 小批量 Indexer；
     - **Full Attention**：`prefill/` 走 varlen FlashAttention，`decode/` 走 Paged Split-KV Decode。
   - **MoE 与 GEMM**：按调用方显式 `ExecPhase`（或独立阶段入口）路由到 `prefill/` 与 `decode/`，不以写死的 token 数阈值（如 `M <= 64`）硬切分阶段，确保大 batch Decode 与任意长度请求均可直接命中对应阶段核。
2. **精度与物理格式：按微架构路径是否同构决定拆文件 vs 模板化**：
   - **路径不同构 → 拆独立核文件**（MMA 指令、Tile/Swizzle、TMA/TMEM 流水线或 Scale 处理不同时绝不硬揉在一个文件里用 `if const_expr` 堆分支）：
     - MLA KV 区分 `KVCacheFormat.BF16`、`FP8_E4M3`（576B/tok）、`FP8_DS_MLA`（656B/tok 打包格式），各自独立实现；
     - DSA Indexer KV 区分 `BF16`、`FP8_E4M3`（132B/tok）、`MXFP4`（packed FP4 + UE8M0），各自独立实现；
     - MoE Grouped GEMM 区分 `MXFP4×MXFP8`（`tcgen05` block-scaled）与 `BF16`。
   - **核心计算同构、仅状态读写位宽不同 → 参数模板化 + AOT 展开多 symbol**：
     - 如 KDA 核内递推与门控一律 FP32 计算，仅 `ssm_state` 池支持 `fp32` 与 `bf16` 两种存储精度，由 `ssm_state.dtype` 自动路由到对应 AOT symbol（如 `state=fp32` / `state=bf16`）。

---

## 三、离线 AOT 编译与分发机制

### 1. CuTe DSL AOT → 独立 `.so`（零编译器依赖）
1. **符号化动态维度**：构建期使用 `cute.runtime.make_fake_tensor(..., assumed_align=...)` 将 batch / token 数 / 序列长度设为 `SymInt`，确保一份二进制覆盖任意动态 `T` 与 `B`；静态架构维（如 `hidden_size=7168`、`head_dim=128`、`H_local ∈ {12, 6, 3}`）由 `aot/profiles/` 显式枚举。
2. **自动绑定 PyTorch Stream**：统一传入 `cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)`，运行期自动获取当前线程的 CUDA stream（含 CUDA Graph capture stream），零额外参数、零同步。
3. **导出与独立链接**：
   - `compiled = cute.compile(fn, *fake_args, options=f"--enable-tvm-ffi --gpu-arch {arch}")`
   - `compiled.export_to_c(object_file_path=..., function_name=symbol)` 导出含 `cubin + host stub + __tvm_ffi_<symbol>` 的 ELF `.o`。
   - 将所有 `.o` 与 `libcuda_dialect_runtime_static.a`（~35 KB 静态库）、`libtvm_ffi.so`、CUDA driver/runtime 链接为单一 **`liblaoyao_ops.so`**。
   - **运行期价值**：推理节点调用 `tvm_ffi.load_module("liblaoyao_ops.so")` 直接通过标准 `dlopen` 载入，**完全不需要安装 `nvidia-cutlass-dsl` / MLIR / LLVM**。
4. **ABI 与架构指纹**：`manifest.json` 记录 `arch`（如 `sm_103a`）、`cuda_version`、`tvm_ffi_version`、`cutlass_version` 及每个 `(op_name, static_key) → symbol` 映射；运行期精确匹配 `sm_XXa`（Blackwell `tcgen05` 指令强绑定小版本架构），不匹配或缺失符号时直接报错，绝不静默降级。

### 2. CUDA 工具链兼容规范
- **发布构建基准**：分发预编译 wheel 时，以**目标运行集群的最低 CUDA 工具链版本**编译对应 `sm_XXa` cubin，确保高版本驱动节点天然向下兼容。

---

## 四、与 `laoyaoInfer` 对接的 5 条硬契约

1. **全扁平 1D 变长布局**：所有激活张量为 `[T, ...]`（`input_ids [T]`、`positions int32 [T]`、`cu_seqlens_q int32 [B+1]`、`seq_lens int32 [B]`、`logits_indices int64 [B_s]`），无 2D padded batch 维度。
2. **0 号槽位 / 0 号物理块 Padding Sink**：
   - Paged KV 池（Full / MLA / DSA Indexer）物理块 `0` 永久保留（`laoyaoInfer` 将 C++ `PageId p` 映射为 `p + 1`）；LinearState（KDA）状态槽 `0` 永久保留。
   - 所有 KV/State 读写算子必须安全支持 `slot_mapping == -1`（跳过写入）以及槽 `0` / 块 `0`（用于 `Dummy` 步与 CUDA Graph padding 末尾位，不越界且不污染真实请求）。
3. **CUDA Graph 强兼容**：
   - 热路径算子禁止任何 Host-Device 同步（禁止 `.item()`、禁止按 GPU 张量值做 Python 分支）。
   - 支持调用方传入预分配的固定地址 `out=` 缓冲；所有元数据（`block_table`、`slot_mapping`、`seq_lens`、`state_indices`）均为纯 GPU 张量。
4. **显式 Workspace 复用**：
   - 需要中间大缓冲的算子（如 KDA Chunk Prefill）通过 `_core/workspace.py` 按 `(device, cuda_stream)` 复用只增缓冲，避免每步反复分配冲击 PyTorch 显存分配器与 CUDA Graph 内存池。
5. **数值对齐与测试红线**：
   - 每个算子必须配备 `kernels/ref/` 纯 PyTorch 数学真值实现。
   - 单测必覆盖：**边界奇偶长度 + 槽 0/padding 哨兵 + CUDA Graph capture/replay 数值一致**。


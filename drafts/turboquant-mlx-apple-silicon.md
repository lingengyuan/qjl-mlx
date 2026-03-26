# 把 Google 的 3-bit 量化算法搬到 Mac 上跑，最难的不是算法

> **平台**: WeChat / Blog | **字数**: ~2200字 | **类型**: 洞察型 | **状态**: Draft

---

TurboQuant 论文发布当天，社区就在讨论 MLX 移植。我花了一天把它从 JAX + CUDA 搬到了 Apple Silicon，PyTorch 参考和 MLX 后端的分数差是 0.000000。

但这个零差异反而不是重点。真正花时间的，是搬运过程中发现的几件事。

## 先说清楚这东西是什么

TurboQuant 是 Google Research 2026 年 3 月发的 KV cache 量化算法。它把两个已有的算法组合在一起：PolarQuant 做 2-bit 极坐标量化，QJL 做 1-bit 残差纠错，加起来总共 3 bits/dim。

官方实现是 JAX + CUDA。Mac 上跑不了。

我的项目 [qjl-mlx](https://github.com/lingengyuan/qjl-mlx) 做的事情是：先用 PyTorch 把三个算法（QJL、PolarQuant、TurboQuant）逐个验证正确，再把最终的 TurboQuant 搬到 MLX 上。

## 论文里写的 codebook 不一定是 benchmark 上最好的

PolarQuant 的核心创新是用固定 codebook 量化角度，不需要动态归一化。论文给了一个解析式的角度分布公式——每一层递归的角度密度都有闭合形式，可以直接算出最优分桶边界。

我实现了两种 codebook：论文对齐的 `analytic` 和均匀切分的 `uniform`。

> 2-bit analytic codebook 的重建余弦相似度是 0.889，uniform 只有 0.820。

按重建质量看，analytic 好得多。但跑检索 benchmark 的时候，结果反了：

> analytic Recall@5 = 84%，uniform Recall@5 = 88%

这不是 bug。重建好不等于检索好——检索只关心排序，不关心绝对值。analytic codebook 把角度分布拟合得更准，但 uniform 的等间距切分在排序上反而更稳定。

我在结果文件里把两个都留了下来，没有悄悄选那个数字好看的。后面做 TurboQuant 组合的时候，最强配置确实是 `uniform + rms`（92% Recall@5），不是论文更推荐的 `analytic`。

## 把 PolarQuant 和 QJL 拼起来，第一版没用

TurboQuant 的论文描述很清楚：先做 PolarQuant，算残差，再用 QJL 对残差做 1-bit 纠错。

我第一版就是照着写的：`PolarQuant(2-bit) + 独立的 QJL(residual)`。跑完一看，Recall 跟单独用 2-bit PolarQuant 一样，QJL 纠错项几乎没贡献。

问题出在坐标空间。PolarQuant 是在旋转后的空间里做量化的，残差也应该在同一个旋转空间里计算和纠错。如果把残差拉回原空间再做 QJL，旋转矩阵的正交性保证就断了。

改成在旋转空间里算残差、存 1-bit 符号位加一个 per-vector 的 RMS 缩放因子之后，Recall 从 88% 涨到了 92%，total budget 维持在 3.06 bits/dim。

这种坐标空间的对齐问题，论文里一句话就带过了，但实现的时候不注意就会做出一个"看起来对但没有效果"的组合。

## MLX 缺两个算子，但都能绕过去

MLX 的数学算子覆盖面其实很好：`matmul`、`arctan2`、`cos`、`sin`、`sign`、`where`、`take`、`stack` 都有。但实际移植的时候踩了两个坑。

第一个：`mx.linalg.qr` 在 GPU 上不能用。MLX 当前版本的 QR 分解只支持 CPU。初始化旋转矩阵的时候直接报错：

```
ValueError: [linalg::qr] This op is not yet supported on the GPU.
```

解法是在 QR 那一步临时切到 CPU 设备，算完再切回去：

```python
original_device = mx.default_device()
mx.set_default_device(mx.cpu)
q, _ = mx.linalg.qr(mx.array(sample))
mx.eval(q)
mx.set_default_device(original_device)
```

QR 只在初始化时跑一次，所以 CPU 执行完全不影响推理性能。

第二个：MLX 没有 `searchsorted` / `bucketize`。角度量化需要把连续角度值映射到离散 code，PyTorch 里一个 `torch.bucketize` 就搞定了。

MLX 里的替代方案是广播比较：

```python
comparisons = mx.expand_dims(angles, -1) >= boundaries[1:-1]
codes = mx.sum(comparisons, axis=-1).astype(mx.uint8)
```

把每个角度跟所有边界做大于等于比较，求和就是 bucket index。固定 codebook 只有 2-4 个边界，广播开销可以忽略。

## 零差异对齐不是偶然的

MLX 后端和 PyTorch 参考实现的得分差异：

> max abs diff = 0.000000178（analytic + rms 配置）
> max abs diff = 0.000000149（uniform + rms 配置）

这个精度不是调出来的。保证它的前提是：同一个旋转矩阵、同一套 codebook 边界、同一个量化流程。MLX 后端接受一个可选的 `rotation_matrix` 参数，验证时直接传 PyTorch 参考实现的旋转矩阵进去，确保两边用的是同一组随机数。

默认初始化路径也验证了：MLX 自己生成的旋转矩阵正交误差是 `0.000002`，跟 NumPy QR 精度一致。

## 做完之后想接进自己的 RAG 项目，发现不合适

我有一个叫 DocFlow 的本地 RAG 项目，已经用了 MLX 做 reranking 和 LLM 推理。自然就想把 TurboQuant 接进去做向量压缩。

分析完发现不行：

DocFlow 的向量库是 Qdrant，存的是 float32，当前 2500 个 chunk 总共 10MB——压缩 99% 也就省 10MB。检索延迟瓶颈在 LLM 生成的 TTFT（2-4 秒），不在向量搜索（< 0.1 秒）。

TurboQuant 真正有价值的场景是：超长上下文推理时 KV cache 占满显存，或者百万级向量库需要压缩存储。个人 RAG 的 2500 个文档，还没到需要 3-bit 量化的规模。

## 仓库和数据

项目地址：[github.com/lingengyuan/qjl-mlx](https://github.com/lingengyuan/qjl-mlx)

关键指标汇总：

| 配置 | bits/dim | Recall@5 |
|------|----------|----------|
| QJL 1-bit | 1.0 | 88% |
| PolarQuant 2-bit analytic | 2.03 | 84% |
| PolarQuant 2-bit uniform | 2.03 | 88% |
| TurboQuant (uniform + rms) | 3.06 | 92% |
| TurboQuant (analytic + rms) | 3.06 | 88% |

MLX 后端和 PyTorch 参考实现在所有配置上 Recall 完全一致，得分最大差异在 10⁻⁷ 量级。

跑一遍完整验证：

```bash
pip install -r requirements.txt
python tests/test_qjl.py
python tests/test_polar.py
python tests/test_turbo.py
python tests/test_turbo_mlx.py
```

你打算在 Mac 上跑量化算法的话，MLX 的算子缺口比想象的小，真正的坑在坐标空间对齐这类看不见的地方。

---

## ⚠️ 核查记录
| 内容 | 来源 | 状态 |
|------|------|------|
| TurboQuant = PolarQuant + QJL | arXiv:2504.19874 + project plan v2.md | ✅ |
| QJL 论文编号 2406.03482 | README.md | ✅ |
| PolarQuant 论文编号 2502.02617 | README.md | ✅ |
| TurboQuant 论文编号 2504.19874 | README.md | ✅ |
| 1-bit QJL Recall@5 = 88% | results/phase1_qjl.json | ✅ |
| 2-bit analytic cosine = 0.889 | results/phase2_polar.json | ✅ |
| 2-bit analytic Recall@5 = 84% | results/phase2_polar.json | ✅ |
| 2-bit uniform Recall@5 = 88% | results/phase2_polar.json | ✅ |
| TurboQuant best = 92% (uniform+rms) | results/phase3_turbo.json | ✅ |
| TurboQuant paper-aligned = 88% | results/phase3_turbo.json | ✅ |
| bits/dim = 3.06 | results/phase3_turbo.json (3.060546875) | ✅ |
| MLX max abs diff analytic = 1.79e-7 | results/phase3_turbo_mlx.json | ✅ |
| MLX max abs diff uniform = 1.49e-7 | results/phase3_turbo_mlx.json | ✅ |
| MLX orthogonality error = 1.67e-6 | results/phase3_turbo_mlx.json | ✅ |
| mx.linalg.qr GPU 报错信息 | 实际运行输出 | ✅ |
| DocFlow 向量库 Qdrant, ~2500 chunks | docflow/config.yaml + docflow.db | ✅ |
| GitHub repo URL | README.md | ✅ |
| pip install + 4 个 test 命令 | README.md Quick Start | ✅ |

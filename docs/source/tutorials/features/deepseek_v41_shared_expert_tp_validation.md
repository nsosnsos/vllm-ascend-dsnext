# DeepSeek V4.1 O-A/O-B TP 验证

本测试使用现有 `low_latency_tp` 模式：Q-B 投影和 sparse MLA 保留完整
Q heads，O-A/O-B 投影继续 TP 分片。shared expert 启用复制权重模式，
绕过 SwiGLU 的局部维度对齐限制。其他层仍按各自的并行配置执行。
该模式仅支持 V4.1 及其 DSpark draft，且要求 O groups 能被 TP 整除。

## 启动配置

在原有启动命令中，将并行参数改为：

```bash
--tensor-parallel-size 4 \
--data-parallel-size 1 \
--enable-expert-parallel \
--additional-config '{"low_latency_tp":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true}'
```

若已有 `--additional-config`，将上述字段合并到原 JSON 中，不要重复传参。
保留原来的模型、量化与 PD 参数。关闭 CP、DSA CP、细粒度 O-projection TP
和 O-LoRA TP；首次排查可加 `--enforce-eager`。
`enable_shared_expert_dp` 要求 EP 开启且 TP 大于 1，否则会被配置校验关闭。
这里的 shared expert DP 与全局 `data_parallel_size=1` 不冲突：shared expert
在物理 TP 组内使用完整权重并分摊 token。设置 overlap 可启用拆分执行路径
中的维度日志。

## 验收

发起一次真实推理请求，检查以下运行日志：

```text
Shared expert W4A8MXFP forward: mode=SHARED_EXPERT_DATA_PARALLEL_ONLY, weights_replicated=True, local_gate_up_dim=9216, local_intermediate_dim=4608
```

上述维度针对完整 shared expert 中间维度为 4608 的模型。
日志出现在实际 gate/up projection 后、激活量化前，确认 shared expert
使用完整中间维度；它不代表激活量化或后续推理已经成功。
应继续确认请求成功且输出非空，并检查自己修改的分支被执行。
如果启用了序列并行，mode 可能为 `SEQUENCE_PARALLEL_SEDP`，权重仍然复制。
O-A 使用 column parallel，O-B 使用 row parallel 并归约输出。
Q-B 使用复制权重，attention sink 保留完整 heads。

此配置绕过 `swiglu_group_quant` 对 1152 维的对齐限制，不覆盖该尺寸的修复。
先确认真实请求成功，再与 TP=1 的同模型输出比较；CPU 测试不能代替
量化权重加载、NPU 算子及通信验证。

## 本地检查

```bash
pytest -q tests/ut/attention/test_dsa_v41_o_proj_tp.py
```

该 CPU 测试覆盖 TP=4 时完整 Q heads、完整 attention sink 及分片 O 投影。
完整 NPU 推理和真实权重验证需要在部署环境执行。

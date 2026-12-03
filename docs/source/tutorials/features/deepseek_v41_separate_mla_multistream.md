# DeepSeek V4.1 separate-MLA prolog streams

The local MLA prolog follows the stream policy in
[recipe PR #7](https://gitcode.com/goodmani3/cann-recipes-infer_dsv41/pull/7/diffs)
(revision `bfb1d213611253155c49b4c27d11f51c90c2dcd3`).

Merge these fields into the existing `--additional-config` JSON:

```json
{
  "low_latency_tp": true,
  "separate_mla_config": {"enabled": true},
  "multistream_separate_mla_overlap": true,
  "multistream_separate_mla_prolog_overlap": true,
  "separate_mla_prolog_limit_core": true,
  "ascend_compilation_config": {"enable_npugraph_ex": true}
}
```

`multistream_separate_mla_prolog_overlap` defaults to `true`. It applies to
compressed, KV-reuse and window-only layers on MLA ranks. Window-only layers
on LI ranks retain their existing execution path. This policy does not require
MegaAttention.

The main stream runs WQ_A, QNorm, WQ_B and Q RoPE. A separate local prolog stream
runs WKV, KVNorm and KV RoPE. Main waits for the WKV matmul before WQ_B, then
waits for KV RoPE before writing the SWA cache. The SWA cache epilog stays on
main. On A3, the prolog side stream also waits for WQ_A; on A5, its start fence
only depends on the layer inputs, following the recipe's platform distinction.

Pair communication uses its existing independent stream. Receiving compressed
KV and writing its cache can overlap the local prolog. A quantized KV source
layer still writes both SWA and compressed KV; stream placement does not remove
either cache write.

`multistream_separate_mla_overlap` continues to control pair communication and
the LI compressor stream. Disabling it does not disable the local prolog stream.
The standard `multistream_dsv4_dsa_overlap` policy is still disabled in separate-MLA
mode to avoid stacking two different local prolog policies.

`separate_mla_prolog_limit_core` defaults to `false`. Enable it to also use the
recipe's decode core partition on A3/A5 with npugraph_ex: KVNorm/RoPE uses half
the Cube/Vector core allowance, and the main Q RoPE/SWA store scope uses the
full allowance. Core counts are queried at model construction, outside graph
capture. Prefill and runs without npugraph_ex do not apply core limits.

To compare against the previous single-stream local prolog, set both
`multistream_separate_mla_prolog_overlap` and `separate_mla_prolog_limit_core`
to `false`, and restart the service. Pair/LI stream overlap can remain enabled.

CPU stream/event tests do not establish NPU numerical accuracy or speedup.
Validate output consistency and capture/replay on the deployment hardware,
then compare TPOT and the stream timeline with core partitioning enabled and
disabled using the same workload.

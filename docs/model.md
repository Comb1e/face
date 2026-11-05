Configs of Qwen3-0.6B-derived checkpoints show hidden size 1024, intermediate size 3072, 28 layers, 16 attention heads, 8 KV heads, head dimension 128, tied embeddings, and a vocabulary of 151,936. Verify these against the official config of the checkpoint you download. The parameter counts below are my own arithmetic from those dimensions.

## Split and checkpoint

- **Checkpoint:** use the post-trained `Qwen/Qwen3-0.6B` with its chat template. Turn thinking mode off for self-reports.
- **Default tap depth:** k=6. The shared front is the embeddings plus blocks 1–6 (about 94M non-embedding parameters, ~21% of the stack). The brain is blocks 7–28, the final norm, and the tied LM head.
- **F3 sweep:** k in {0, 3, 6, 10} plus a learned mix over layers 3, 6, and 10. This replaces the earlier {0, 2, 4, 8}, which assumed a shallower model.

## Interface decisions

1. **Tap:** take the residual stream after block 6 (`hidden_states[6]` in Hugging Face). The first token tends to carry huge activations in models like this, so drop it or clip at ±5σ. Then LayerNorm → Linear 1024→512.
2. **Late injection of body tokens:** inject the 8 summary tokens directly into the layer-6 residual stream, not at the input embeddings. Two reasons:
   - The front stays text-only, so its states are cacheable and shared with the trunk.
   - Because of the tied embeddings, adding new vocabulary tokens would alter the LM head.
     The `<body>`, `</body>`, and `<intent>` markers become learned 1024-d vectors at layer 6.
3. **Projector scale:** initialize the projector's output scale to match the per-channel RMS of ordinary text states at layer 6, measured on about 10k tokens. As a fallback, run an ablation with ordinary input-embedding injection.
4. **Brain forward pass:** a custom loop over blocks 7–28 using the model's rotary embeddings and causal mask. LoRA r=16 goes on q, k, v, and o (optionally also gate, up, and down). The intent head reads the final-norm hidden state at the `<intent>` position.
5. **Caching for Stage B:** precompute and store the layer-6 states for the training corpus. At bf16 this is about 2 KB per token, or 2 GB per million tokens.

## Parameter budget

| Module           | Config                                                                | Trainable parameters |
| ---------------- | --------------------------------------------------------------------- | -------------------- |
| State stem       | 204→512→512                                                           | 0.37M                |
| Tap adapter      | LayerNorm + Linear 1024→512                                           | 0.53M                |
| Expression trunk | d=512, 6 layers, 8 heads, FFN 2048, cross-attention in layers 2, 4, 6 | 22.05M               |
| FiLM             | 6 × Linear(96→1024)                                                   | 0.60M                |
| Heads            | expression, state, forecast, next-state                               | 1.05M                |
| Summary readout  | 8 queries, 2 blocks                                                   | 2.1M                 |
| Projector        | 512→1024→1024                                                         | 1.58M                |
| Intent head      | 1024→512→109                                                          | 0.58M                |
| LoRA             | attention-only, r=16, blocks 7–28                                     | 3.6M                 |
| **Total**        |                                                                       | **≈32.5M**           |

Adding LoRA on the MLP matrices brings LoRA to about 7.9M and the total to about 36.8M.

## Compute expectations

These are my estimates and I haven't benchmarked them.

- **Stages A and B:** about 25M trainable parameters with cached text states, and no LLM forward pass at all. A modest GPU should do.
- **Stages C–E:** bf16 weights for the 0.6B model take about 1.2 GB. With LoRA, gradient checkpointing, and 128–256 token contexts, a 12 GB GPU should be enough, and I'd use 4-bit weights if it isn't.
- **Fast-route latency:** six blocks on a cached token is a small amount of compute (roughly 0.2 GFLOPs), so latency should be dominated by kernel launch overhead. Measure it in F2.

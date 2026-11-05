# Implementation references

Only sources used for this implementation are listed. The existing design documents remain authoritative.

- Li et al., *Learning a model of facial shape and expression from 4D scans* (2017), [paper/project](https://flame.is.tue.mpg.de/), [DOI](https://doi.org/10.1145/3130800.3130813). FLAME geometry, fixed-identity expression space and articulated joints.
- [Official FLAME PyTorch implementation](https://github.com/soubhiksanyal/FLAME_PyTorch). Reference for linear blend skinning, pose correctives, landmark barycentrics and joint transforms; this package modernizes the array loading and fixes global/neck pose to zero. Licensed model files are supplied separately.
- [SMIRK author repository, companion assets](https://github.com/georgeretsi/smirk/tree/main/assets). Supplies the public 68-landmark embedding and vertex masks missing from the user's model directory. Used files: `landmark_embedding.npy` (Git blob `40fe5090e02461c86d8c1831466ac22a4cae70c4`) and `FLAME_masks/FLAME_masks.pkl` (Git blob `128bc006d9325d8c61f1af527c22bb6056f7f595`). No SMIRK network or replacement face model is used.
- [Qwen3-0.6B official checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B), revision `c1899de289a04d12100db370d81485cdf75e47ca`. Actual pretrained model, tokenizer, architecture configuration and non-thinking chat template.
- [Transformers Qwen3 implementation](https://github.com/huggingface/transformers/blob/v5.22.1/src/transformers/models/qwen3/modeling_qwen3.py). Split-forward rotary positions, causal masking, residual tap and final normalization. Split and unsplit real-weight forwards and greedy decoding are compared directly.
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021), [paper](https://arxiv.org/abs/2106.09685), [PEFT interface](https://huggingface.co/docs/peft/package_reference/lora). Frozen pretrained weights with rank-16 trainable attention projections in blocks 7–28.

The exact zero-order-hold second-order update is independently checked against a SciPy augmented state-space matrix exponential. The held-out feature diagnostic uses uniform multi-output R², giving each PCA and strain field equal weight; the variance-weighted score is also saved because pooling unnormalized errors across different physical units can be misleading.

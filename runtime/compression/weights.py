"""Write row-selected MLX 8-bit weights from MLX or floating-point shards."""

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from build_dictionary import write_json


ROW_MODULES = ("model.embed_tokens", "lm_head")
GROUP = 128


def quantize(weight):
    # HF BF16/FP16 source only. MLX stores four adjacent uint8 values per uint32.
    rows, width = weight.shape
    packed = torch.empty((rows, width), dtype=torch.uint8)
    scales = torch.empty((rows, width // GROUP), dtype=weight.dtype)
    biases = torch.empty_like(scales)
    for start in range(0, rows, 512):
        batch = slice(start, start + 512)
        groups = weight[batch].float().reshape(-1, width // GROUP, GROUP)
        low, high = torch.aminmax(groups, dim=-1)
        scale = (high - low) / 255
        scale.masked_fill_(scale == 0, 1)
        scales[batch] = scale
        biases[batch] = low
        values = (groups - low.unsqueeze(-1)) / scales[batch].float().unsqueeze(-1)
        packed[batch] = values.round_().clamp_(0, 255).flatten(1)
    return packed.view(torch.uint32), scales, biases


def write_weights(source, stage, indices, rows, packed):
    weight_map = {}
    total = 0
    shards = sorted(source.glob("model*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"重みがありません。 {source}")
    for path in shards:
        print(f"変換中  {path.name}", flush=True)
        output = {}
        with safe_open(path, framework="pt") as shard:
            for key in shard.keys():
                tensor = shard.get_tensor(key)
                module, field = key.rsplit(".", 1)
                if module in ROW_MODULES:
                    width = 4096 if not packed else (1024 if field == "weight" else 4096 // GROUP)
                    if tensor.shape != (rows, width):
                        raise ValueError(f"{key} の形状が不正です。 {tensor.shape}")
                    tensor = tensor.index_select(0, indices)
                if not packed and tensor.ndim == 2:
                    if field != "weight" or not tensor.is_floating_point():
                        raise ValueError(f"非対応の重みです。 {key}")
                    tensor, output[module + ".scales"], output[module + ".biases"] = quantize(tensor)
                output[key] = tensor
            if weight_map.keys() & output.keys():
                raise ValueError("重複する重みが含まれています。")
            save_file(output, stage / path.name, metadata={"format": "mlx"})
            weight_map.update(dict.fromkeys(output, path.name))
            total += sum(t.nbytes for t in output.values())
    modules = set(ROW_MODULES)
    expected = {"model.norm.weight"}
    for i in range(36):
        prefix = f"model.layers.{i}."
        for part in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            expected.add(prefix + part + ".weight")
        for part in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "mlp.up", "mlp.gate", "mlp.down"):
            modules.add(prefix + part + "_proj")
    expected.update(f"{m}.{k}" for m in modules for k in ("weight", "scales", "biases"))
    if set(weight_map) != expected:
        raise ValueError("Qwen3-8Bの重みが不完全、または形式が異なります。")
    write_json(stage / "model.safetensors.index.json", {
        "metadata": {"total_size": total}, "weight_map": weight_map,
    })
    return total

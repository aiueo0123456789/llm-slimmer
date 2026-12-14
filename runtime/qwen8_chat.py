"""Stream replies from a local Qwen3 affine 8-bit folder on MLX or PyTorch."""

import json
from pathlib import Path
import platform

MAX_NEW = 512
MAX_CONTEXT = 4096
THINKING_MAX_NEW = 4096
TEMPERATURE = 0.6
TOP_P = 0.95
TOP_K = 20


def load_packed_torch(folder, config, device):
    """Keep 8-bit matrices resident and decode one projection at a time."""
    import torch
    from safetensors import safe_open
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    dtype = torch.bfloat16 if device.type == "cpu" or torch.cuda.is_bf16_supported() else torch.float16
    group = config["quantization"]["group_size"]

    class PackedLayer(torch.nn.Module):
        def __init__(self, prefix, embedding):
            super().__init__()
            self.embedding = embedding
            values = weights.pop(prefix + ".weight")
            if values.dtype != torch.uint32:
                raise ValueError(f"{prefix} の量子化形式を確認してください。")
            self.register_buffer("codes", values.view(torch.uint8).to(device))
            for field in ("scales", "biases"):
                tensor = weights.pop(prefix + "." + field)
                self.register_buffer(field, tensor.to(device, dtype))

        def forward(self, x):
            codes, scales, biases = self.codes, self.scales, self.biases
            if self.embedding:
                codes, scales, biases = codes[x], scales[x], biases[x]
            groups = codes.unflatten(-1, (-1, group))
            decoded = torch.addcmul(biases.unsqueeze(-1), scales.unsqueeze(-1), groups.to(dtype))
            rows = decoded.flatten(-2)
            if self.embedding:
                return rows
            return torch.nn.functional.linear(x, rows)

    weights = {}
    for path in sorted(folder.glob("model*.safetensors")):
        with safe_open(path, framework="pt") as f:
            for name in f.keys():
                weights[name] = f.get_tensor(name)
    options = {k: v for k, v in config.items() if k not in ("quantization", "quantization_config")}
    cfg = Qwen3Config.from_dict(options, attn_implementation="sdpa")
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    for name, layer in list(model.named_modules()):
        if isinstance(layer, (torch.nn.Linear, torch.nn.Embedding)):
            model.set_submodule(name, PackedLayer(name, isinstance(layer, torch.nn.Embedding)))
    # Only normalization weights and the non-persistent RoPE buffer remain.
    for name, param in model.named_parameters():
        tensor = weights.pop(name)
        if tensor.shape != param.shape:
            raise ValueError(f"{name} の形状が一致しません。")
        owner, field = name.rsplit(".", 1)
        value = torch.nn.Parameter(tensor.to(device, dtype), requires_grad=False)
        setattr(model.get_submodule(owner), field, value)
    if weights:
        raise ValueError("モデルに未対応の重みが含まれています。")
    model.model.rotary_emb = Qwen3RotaryEmbedding(cfg, device=device)
    return model.eval()


def torch_tokens(model, ids, device, *, thinking=False, max_new=MAX_NEW):
    import torch
    with torch.inference_mode():
        inputs = torch.tensor([ids], device=device)
        cache = None
        for _ in range(max_new):
            result = model(inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = result.past_key_values
            logits = result.logits[:, -1]
            if thinking:
                values, indices = logits.float().topk(TOP_K, dim=-1)
                probs = (values / TEMPERATURE).softmax(dim=-1)
                probs.masked_fill_(probs.cumsum(dim=-1) - probs >= TOP_P, 0)
                inputs = indices.gather(-1, torch.multinomial(probs, 1))
            else:
                inputs = logits.argmax(dim=-1, keepdim=True)
            yield inputs.item()


class Chat:
    def __init__(self, folder):
        from transformers import AutoTokenizer

        folder = Path(folder)
        config = json.loads((folder / "config.json").read_bytes())
        quant = config.get("quantization", {})
        if (config.get("model_type") != "qwen3" or quant.get("bits") != 8
                or quant.get("mode", "affine") != "affine" or config.get("tie_word_embeddings")):
            raise ValueError("書き出したQwen3のMLX 8bitモデルフォルダを選択してください。")
        self.tokenizer = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, use_fast=True, fix_mistral_regex=False,
        )
        if len(self.tokenizer) > config["vocab_size"] or self.tokenizer.eos_token_id != config["eos_token_id"]:
            raise ValueError("モデルとTokenizerのIDが一致しません。")
        self.stops = {self.tokenizer.eos_token_id, self.tokenizer.pad_token_id}
        self.context = config["max_position_embeddings"]
        self.limit = min(MAX_CONTEXT, self.context) - MAX_NEW
        self.think_start = self.tokenizer.convert_tokens_to_ids("<think>")
        self.think_end = self.tokenizer.convert_tokens_to_ids("</think>")
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            import mlx.core as mx
            from mlx_lm.generate import generate_step
            from mlx_lm.sample_utils import make_sampler
            from mlx_lm.utils import load_model

            model, _ = load_model(folder)
            self.backend = "MLX"
            sampler = make_sampler(temp=TEMPERATURE, top_p=TOP_P, top_k=TOP_K)
            self.generate = lambda ids, thinking=False, max_new=MAX_NEW: (token for token, _ in generate_step(
                mx.array(ids, dtype=mx.int32), model, max_tokens=max_new, prefill_step_size=256,
                sampler=sampler if thinking else None,
            ))
        else:
            import torch
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = load_packed_torch(folder, config, device)
            self.backend = device.type.upper()
            self.generate = lambda ids, **kwargs: torch_tokens(model, ids, device, **kwargs)

    def reply(self, messages, *, thinking=False):
        if thinking and None in (self.think_start, self.think_end):
            raise ValueError("このモデルには思考モード用のトークンがありません。")
        while messages:
            ids = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, enable_thinking=thinking, tokenize=True,
            )
            if len(ids) <= self.limit:
                break
            messages = messages[2:]
        else:
            raise ValueError("入力が長すぎます。文章を短くして送信してください。")
        answer = []
        shown = ""
        max_new = min(THINKING_MAX_NEW if thinking else MAX_NEW, self.context - len(ids))
        # Qwen3 emits the reasoning block before the answer. Only decode the answer.
        in_thought = thinking
        for token in self.generate(ids, thinking=thinking, max_new=max_new):
            if token in self.stops:
                break
            if token == self.think_start:
                in_thought = True
                continue
            if token == self.think_end:
                in_thought = False
                continue
            if in_thought:
                continue
            answer.append(token)
            text = self.tokenizer.decode(answer, skip_special_tokens=True, clean_up_tokenization_spaces=False).lstrip()
            if not text.endswith("\ufffd") and text != shown:
                yield text[len(shown):]
                shown = text
        if in_thought:
            raise ValueError("回答の前に生成が終了しました。質問を短くするか、思考モードをオフにしてください。")
        if not shown.strip():
            raise ValueError("回答が空でした。文面を変えてもう一度お試しください。")

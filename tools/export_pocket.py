"""把 Pocket TTS 中文版轉成手機可用的 ONNX。以 env-pocket 執行：python export_pocket.py 模型資料夾 輸出資料夾

輸出：
  encoder.onnx  參考聲音 [1,1,N]（24 kHz，N 為 1920 的倍數）→ 語言模型的輸入向量
  main.onnx     語言模型：向量 + 過去的 KV → 隱藏狀態 + 新的 KV（文字、參考聲音、逐格生成共用）
  flow.onnx     隱藏狀態 + 雜訊 → 下一格的潛在向量、下一步的輸入向量、結束分數
  decoder.onnx  潛在向量 + 狀態 → 80 毫秒聲音 + 新狀態
  embedding.f16 文字向量表；bos.f32 第一步的輸入向量；vocab.tsv 斷詞表
"""
import json
import math
import os
import sys
import warnings
from pathlib import Path

import torch
from torch import nn

warnings.filterwarnings("ignore")
CONTEXT = 250   # 聲音解碼器的注意力範圍


class DynamicQuantizedMatMul(torch.autograd.Function):
    """int8 權重的線性層；ONNX Runtime 會合併成一個 int8 運算。"""

    @staticmethod
    def forward(ctx, x, weight, scale):
        return x @ (weight.float() * scale)

    @staticmethod
    def symbolic(g, x, weight, scale):
        quantized, x_scale, x_zero = g.op("DynamicQuantizeLinear", x, outputs=3)
        product = g.op("MatMulInteger", quantized, weight, x_zero)
        product = g.op("Cast", product, to_i=1)
        result = g.op("Mul", product, g.op("Mul", x_scale, scale))
        return result.setType(x.type().with_sizes([1, None, weight.type().sizes()[1]]))


class QuantizedLinear(nn.Module):
    """直接沿用原模型的 int8 權重，不重新量化。"""

    def __init__(self, module):
        super().__init__()
        weight = module.weight()
        assert module.bias() is None and weight.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric)
        assert weight.q_zero_point() == 0
        self.register_buffer("weight", weight.int_repr().t().contiguous())
        self.register_buffer("scale", torch.tensor(weight.q_scale(), dtype=torch.float32))

    def forward(self, x):
        return DynamicQuantizedMatMul.apply(x, self.weight, self.scale)


def rotate(x, positions):
    """旋轉位置編碼，x 為 [1,T,H,D]。"""
    half = x.shape[-1] // 2
    freqs = torch.exp(torch.arange(half, dtype=torch.float32) * (-math.log(10000) * 2 / x.shape[-1]))
    angle = positions.float().view(-1, 1, 1) * freqs
    pairs = x.reshape(1, -1, x.shape[2], half, 2)
    real, imaginary = pairs[..., 0], pairs[..., 1]
    cos, sin = torch.cos(angle), torch.sin(angle)
    return torch.stack([real * cos - imaginary * sin, real * sin + imaginary * cos], -1).flatten(-2)


def attention(module, x, offset, past, context=None):
    """past 為 None 或 [2,H,P,D]，回傳 (輸出, 完整的 KV)。offset 是 x 第一格的絕對位置。"""
    heads, size = module.num_heads, module.dim_per_head
    query, key, value = module.in_proj(x).reshape(1, -1, 3, heads, size).unbind(2)
    steps = torch.arange(x.shape[1])
    query, key = rotate(query, offset + steps), rotate(key, offset + steps)
    kv = torch.cat([key, value]).transpose(1, 2)   # [2,H,T,D]
    if past is not None:
        kv = torch.cat([past, kv], 2)
    total = kv.shape[2]
    distance = (steps + total - x.shape[1])[:, None] - torch.arange(total)[None]
    allowed = distance >= 0
    if context is not None:
        allowed = allowed & (distance < context)
    scores = query.transpose(1, 2) @ kv[:1].transpose(-1, -2) / math.sqrt(size)
    weights = torch.softmax(scores.masked_fill(~allowed, -1e9), -1)
    return module.out_proj((weights @ kv[1:]).transpose(1, 2).reshape(1, -1, heads * size)), kv


def transformer(module, x, offset, past, context=None):
    present = []
    for index, layer in enumerate(module.layers):
        update, kv = attention(layer.self_attn, layer.norm1(x), offset,
                               None if past is None else past[2 * index:2 * index + 2], context)
        x = x + layer.layer_scale_1(update)
        x = x + layer.layer_scale_2(layer.linear2(nn.functional.gelu(layer.linear1(layer.norm2(x)))))
        present.append(kv)
    return x, torch.cat(present)


class Main(nn.Module):
    def __init__(self, flow_lm):
        super().__init__()
        self.transformer, self.norm = flow_lm.transformer, flow_lm.out_norm

    def forward(self, embeddings, past):
        x, present = transformer(self.transformer, embeddings, past.shape[2], past)
        return self.norm(x[:, -1:])[:, 0], present


class Flow(nn.Module):
    def __init__(self, flow_lm):
        super().__init__()
        self.lm = flow_lm

    def forward(self, hidden, noise):
        zero = torch.zeros_like(noise[:, :1])
        latent = noise + self.lm.flow_net(hidden, zero, zero + 1, noise)
        return (latent[:, None] * self.lm.emb_std + self.lm.emb_mean, self.lm.input_linear(latent[:, None]),
                self.lm.out_eos(hidden))


class Convolutions:
    """依序提供卷積的狀態，取代原本就地修改的狀態字典。states 為 None 時從頭開始（編碼器）。"""
    states = None
    updated = []


def conv_forward(self, x, model_state):
    history = self._effective_kernel_size - self._stride
    if not history:
        return self.conv(x)
    if Convolutions.states is not None:
        previous = Convolutions.states.pop(0)
    elif self.pad_mode == "replicate":
        previous = x[..., :1].expand(-1, -1, history)
    else:
        previous = torch.zeros(1, x.shape[1], history)
    x = torch.cat([previous, x], -1)
    Convolutions.updated.append(x[..., -history:])
    return self.conv(x)


def transposed_forward(self, x, model_state):
    overlap = self._kernel_size - self._stride
    y = self.convtr(x)
    if not overlap:
        return y
    head = y[..., :overlap] + Convolutions.states.pop(0)
    y = torch.cat([head, y[..., overlap:]], -1)
    tail = y[..., -overlap:]
    if self.convtr.bias is not None:
        tail = tail - self.convtr.bias[:, None]
    Convolutions.updated.append(tail)
    return y[..., :-overlap]


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.mimi = model.mimi
        self.register_buffer("projection", model.flow_lm.speaker_proj_weight.detach())
        self.register_buffer("bos", model.flow_lm.bos_before_voice.detach())

    def forward(self, audio):
        Convolutions.states = None
        x = self.mimi.encoder(audio, None).transpose(1, 2)
        x, _ = transformer(self.mimi.encoder_transformer.transformer, x, 0, None, CONTEXT)
        latents = self.mimi.downsample(x.transpose(1, 2), None).transpose(1, 2)
        return torch.cat([self.bos, latents @ self.projection.t()], 1)


class Decoder(nn.Module):
    def __init__(self, mimi):
        super().__init__()
        self.mimi = mimi

    def forward(self, latent, offset, past, *states):
        Convolutions.states, Convolutions.updated = list(states), []
        x = self.mimi.upsample(self.mimi.quantizer(latent.transpose(1, 2)), None)
        x, present = transformer(self.mimi.decoder_transformer.transformer, x.transpose(1, 2), offset, past, CONTEXT)
        audio = self.mimi.decoder(x.transpose(1, 2), None)
        return (audio, present[:, :, -(CONTEXT - 1):], *Convolutions.updated)


def initial_states(mimi):
    """解碼器各卷積的起始狀態，順序與執行順序相同。"""
    from pocket_tts.modules.conv import StreamingConv1d, StreamingConvTranspose1d
    shapes = []
    for part in (mimi.upsample, mimi.decoder):
        for module in part.modules():
            if isinstance(module, StreamingConv1d) and module._effective_kernel_size > module._stride:
                shapes.append((1, module.conv.in_channels, module._effective_kernel_size - module._stride))
            elif isinstance(module, StreamingConvTranspose1d) and module._kernel_size > module._stride:
                shapes.append((1, module.convtr.out_channels, module._kernel_size - module._stride))
    return [torch.zeros(shape) for shape in shapes]


def main():
    source, target = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    target.mkdir(parents=True, exist_ok=True)
    original_load = torch.load   # 只讀取權重，不執行模型檔裡的程式碼
    torch.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, "weights_only": True})
    sys.path.insert(0, str(source))
    import demo
    from pocket_tts.modules import conv

    model = demo.load().eval()
    lm, mimi = model.flow_lm, model.mimi
    for layer in lm.transformer.layers:
        attn = layer.self_attn
        attn.in_proj, attn.out_proj = QuantizedLinear(attn.in_proj), QuantizedLinear(attn.out_proj)
        layer.linear1, layer.linear2 = QuantizedLinear(layer.linear1), QuantizedLinear(layer.linear2)
    conv.StreamingConv1d.forward, conv.StreamingConvTranspose1d.forward = conv_forward, transposed_forward

    # 這一步只用來加入 onnxscript 的自訂函式（需要 onnx 套件），這裡沒有使用
    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
    onnx_proto_utils._add_onnxscript_fn = lambda proto, custom_opsets: proto

    def export(module, name, args, inputs, outputs, axes):
        torch.onnx.export(module.eval(), args, str(target / name), input_names=inputs, output_names=outputs,
                          dynamic_axes=axes, opset_version=17, dynamo=False)
        print(name, f"{(target / name).stat().st_size / 1e6:.1f} MB", flush=True)

    heads, size, layers = 16, 64, len(lm.transformer.layers)
    with torch.no_grad():
        export(Main(lm), "main.onnx", (torch.randn(1, 5, 1024), torch.randn(2 * layers, heads, 7, size)),
               ["embeddings", "past"], ["hidden", "present"],
               {"embeddings": {1: "steps"}, "past": {2: "history"}, "present": {2: "total"}})
        export(Flow(lm), "flow.onnx", (torch.randn(1, 1024), torch.randn(1, 32)),
               ["hidden", "noise"], ["latent", "embedding", "eos"], {})
        export(Encoder(model), "encoder.onnx", (torch.randn(1, 1, 1920 * 20),),
               ["audio"], ["embeddings"], {"audio": {2: "samples"}, "embeddings": {1: "frames"}})
        states = initial_states(mimi)
        names = [f"state{index}" for index in range(len(states))]
        attn = mimi.decoder_transformer.transformer.layers[0].self_attn
        depth = len(mimi.decoder_transformer.transformer.layers)
        export(Decoder(mimi), "decoder.onnx",
               (torch.randn(1, 1, 32), torch.tensor(16), torch.randn(2 * depth, attn.num_heads, 16, attn.dim_per_head), *states),
               ["latent", "offset", "past", *names], ["audio", "present", *(f"next_{name}" for name in names)],
               {"past": {2: "history"}, "present": {2: "kept"}})
        lm.conditioner.embed.weight.detach().half().numpy().tofile(target / "embedding.f16")
        lm.input_linear(lm.bos_emb).float().numpy().tofile(target / "bos.f32")
    pieces = lm.conditioner.tokenizer.sp   # 手機版自己斷詞，只需要詞和分數
    (target / "vocab.tsv").write_text("".join(
        f"{pieces.id_to_piece(index)}\t{pieces.get_score(index)}\n" for index in range(pieces.vocab_size())),
        encoding="utf-8", newline="\n")
    (target / "config.json").write_text(json.dumps({
        "sample_rate": 24000, "frame": 1920, "main_past": [2 * layers, heads, 0, size],
        "decoder_past": [2 * depth, attn.num_heads, 0, attn.dim_per_head], "steps_per_frame": 16,
        "states": [list(state.shape) for state in states], "temperature": 0.3}, indent=1))


if __name__ == "__main__":
    main()

"""Parts of a decoder's layers that transformers has in a form torch.export can't trace, for they look at the values they are
given. Those here answer the same: a mixture of experts, LFM2's short convolution,
Qwen 3.5's gated delta net, and Mamba's two kinds of state (Mamba, Falcon H1, Granite 4 H)."""
import torch
from torch import nn


class Experts(nn.Module):
    """[many] feed-forward parts, the [best] of which each token takes, by the share the gate gives them among themselves.
    transformers runs only those a token was sent to. Here every one reads every token, and those not chosen weigh nothing:
    the same answer, for more computing. All read the same, so what each would do first is one matrix of all of theirs, one
    under the other; and the sum of what they say is one matrix too, of theirs side by side. Three matrices a layer and not
    three an expert: ExecuTorch takes about a second for each to lower it, and Granite 3's have 2,304. The gate stays in
    float, for it decides"""

    def __init__(self, width: int, inner: int, many: int, best: int):
        super().__init__()
        self.best, self.many, self.inner = best, many, inner
        self.gate = nn.Parameter(torch.empty(many, width))
        self.gate_proj = nn.Linear(width, many * inner, bias=False)
        self.up_proj = nn.Linear(width, many * inner, bias=False)
        self.down_proj = nn.Linear(many * inner, width, bias=False)

    def forward(self, x):
        given, chosen = torch.topk(nn.functional.linear(x, self.gate), self.best, dim=-1)
        shares = torch.zeros(*x.shape[:-1], self.many, dtype=x.dtype, device=x.device).scatter(-1, chosen, torch.softmax(given, dim=-1))
        each = (nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)).reshape(*x.shape[:-1], self.many, self.inner)
        return self.down_proj((each * shares[..., None]).reshape(*x.shape[:-1], self.many * self.inner))


class ShortConv(nn.Module):
    """LFM2's short convolution: each token with the few before it, by weights of their own a channel. What it keeps of
    those before is a buffer of the program, as the keys and values are, and a text begins without any: at position 0"""

    def __init__(self, own):
        super().__init__()
        self.conv, self.in_proj, self.out_proj, self.before = own.conv, own.in_proj, own.out_proj, own.L_cache - 1
        self.register_buffer("kept", torch.zeros(1, own.in_proj.in_features, self.before), persistent=False)

    def forward(self, hidden_states, past_key_values=None, cache_position=None, attention_mask=None):
        b, c, x = self.in_proj(hidden_states).transpose(-1, -2).chunk(3, dim=-2)
        x = b * x
        if past_key_values is None:
            before = torch.zeros(x.shape[0], x.shape[1], self.before, dtype=x.dtype, device=x.device)
        else:
            before = self.kept * (cache_position[:1] > 0).to(x.dtype)
        x = torch.cat([before, x], dim=-1)
        if past_key_values is not None:
            self.kept.copy_(x[..., -self.before:])
        out = 0
        for i in range(self.before + 1):
            out = out + x[..., i:x.shape[-1] - self.before + i] * self.conv.weight[:, 0, i, None]
        if self.conv.bias is not None:
            out = out + self.conv.bias[:, None]
        return self.out_proj((c * out).transpose(-1, -2))


def _token_by_token(step, state, inputs):
    """[step] over the tokens of [inputs], each time with the state the last one left: a loop of the program's own when it is
    exported (torch.scan), so that a prompt is still read many tokens at once by everything around it"""
    if torch.compiler.is_exporting():
        from torch._higher_order_ops import scan
        return scan(step, state, inputs)
    outs = []
    for i in range(inputs[0].shape[0]):
        state, out = step(state, tuple(x[i] for x in inputs))
        outs.append(out)
    return state, torch.stack(outs)


class _GatedNorm(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(size)), eps

    def forward(self, x, gate):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * nn.functional.silu(gate)


class _Running(nn.Module):
    """What stands where attention would and keeps, in place of the keys and values of all tokens before, a state every token
    changes: with the few tokens its convolution looks back on ([kept]) a buffer of the program, empty again at position 0"""

    def __init__(self, looked_at: int, conv: int, *state: int, bias: bool = False):
        super().__init__()
        self.before = conv - 1
        self.conv = nn.Parameter(torch.empty(looked_at, conv))
        self.conv_bias = nn.Parameter(torch.empty(looked_at)) if bias else None
        self.register_buffer("kept", torch.zeros(1, self.before, looked_at), persistent=False)
        self.register_buffer("state", torch.zeros(*state), persistent=False)

    def _mixed(self, x, kept):
        """[x] with the tokens before it by the convolution's weights, and what the next tokens will look back on"""
        row = torch.cat([kept, x], dim=1)
        out = 0
        for i in range(self.before + 1):
            out = out + row[:, i:row.shape[1] - self.before + i] * self.conv[:, i]
        return nn.functional.silu(out if self.conv_bias is None else out + self.conv_bias)[0], row[:, -self.before:]

    def forward(self, hidden_states, past_key_values=None, cache_position=None, **_):
        if past_key_values is None:
            texts = [self._text(hidden_states[i:i + 1], torch.zeros_like(self.kept), torch.zeros_like(self.state))[0] for i in range(hidden_states.shape[0])]
            return torch.cat(texts), None
        goes_on = (cache_position[:1] > 0).to(hidden_states.dtype)
        out, kept, state = self._text(hidden_states, self.kept * goes_on, self.state * goes_on)
        self.kept.copy_(kept)
        self.state.copy_(state)
        return out, None


class DeltaNet(_Running):
    """Qwen 3.5's gated delta net, which stands where Qwen 3 has attention: a matrix a head that every token changes a little
    and reads. [decay] is -exp(A_log), as a GGUF has it"""

    def __init__(self, width: int, eps: float, conv: int, size: int, key_heads: int, value_heads: int):
        self_parts = [size * key_heads, size * key_heads, size * value_heads]
        super().__init__(sum(self_parts), conv, value_heads, size, size)
        self.size, self.key_heads, self.value_heads, self.parts = size, key_heads, value_heads, self_parts
        self.in_proj_qkv = nn.Linear(width, sum(self.parts), bias=False)
        self.in_proj_z = nn.Linear(width, size * value_heads, bias=False)
        self.in_proj_a = nn.Linear(width, value_heads, bias=False)
        self.in_proj_b = nn.Linear(width, value_heads, bias=False)
        self.out_proj = nn.Linear(size * value_heads, width, bias=False)
        self.decay, self.dt_bias = nn.Parameter(torch.empty(value_heads)), nn.Parameter(torch.empty(value_heads))
        self.norm = _GatedNorm(size, eps)

    @staticmethod
    def _step(state, token):
        query, key, value, decay, beta = token
        state = state * decay
        key = key.unsqueeze(-2)
        change = (value.unsqueeze(-2) - torch.matmul(key, state)) * beta
        state = state + key.transpose(-1, -2) * change
        return state, torch.matmul(query.unsqueeze(-2), state).squeeze(-2)

    def _text(self, x, kept, state):
        length = x.shape[1]
        mixed, kept = self._mixed(self.in_proj_qkv(x), kept)
        query, key, value = mixed.split(self.parts, dim=-1)
        query, key = (self._turned(a.reshape(length, self.key_heads, self.size)) for a in (query, key))
        decay = torch.exp(self.decay * nn.functional.softplus(self.in_proj_a(x)[0] + self.dt_bias))
        beta = torch.sigmoid(self.in_proj_b(x)[0])
        state, out = _token_by_token(self._step, state, (query / self.size ** 0.5, key, value.reshape(length, self.value_heads, self.size),
                                                         decay[..., None, None], beta[..., None, None]))
        out = self.norm(out, self.in_proj_z(x).reshape(length, self.value_heads, self.size))
        return self.out_proj(out.reshape(1, length, -1)), kept, state

    def _turned(self, x):
        """Of length one, and once for every head of the values: a GGUF has those in the order that repeats the keys' whole"""
        x = x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)
        return x if self.key_heads == self.value_heads else x.repeat(1, self.value_heads // self.key_heads, 1)


class Mamba(_Running):
    """Mamba's layer, the first kind: a small state for every channel. [decay] is -exp(A_log), as a GGUF has it"""

    def __init__(self, width: int, conv: int, inner: int, size: int, rank: int):
        super().__init__(inner, conv, inner, size, bias=True)
        self.parts = [rank, size, size]
        self.in_proj = nn.Linear(width, 2 * inner, bias=False)
        self.x_proj = nn.Linear(inner, sum(self.parts), bias=False)
        self.dt_proj = nn.Linear(rank, inner)
        self.out_proj = nn.Linear(inner, width, bias=False)
        self.decay, self.skip = nn.Parameter(torch.empty(inner, size)), nn.Parameter(torch.empty(inner))

    def _step(self, state, token):
        x, time, put, read = token
        state = state * torch.exp(time * self.decay) + time * x * put
        return state, torch.matmul(state, read).squeeze(-1)

    def _text(self, x, kept, state):
        x, gate = self.in_proj(x).chunk(2, dim=-1)
        x, kept = self._mixed(x, kept)
        time, put, read = self.x_proj(x).split(self.parts, dim=-1)
        time = nn.functional.softplus(self.dt_proj(time))
        state, out = _token_by_token(self._step, state, (x[..., None], time[..., None], put[:, None], read[..., None]))
        return self.out_proj((out + x * self.skip)[None] * nn.functional.silu(gate)), kept, state


class Mamba2(_Running):
    """Mamba's layer, the second kind, as Falcon H1 and Granite 4 H have it: a matrix a head, that fades by one number a head"""

    def __init__(self, width: int, conv: int, inner: int, size: int, heads: int, groups: int, eps: float, normed: bool):
        super().__init__(inner + 2 * groups * size, conv, heads, inner // heads, size, bias=True)
        self.inner, self.size, self.heads, self.groups, self.eps = inner, size, heads, groups, eps
        self.in_proj = nn.Linear(width, 2 * inner + 2 * groups * size + heads, bias=False)
        self.out_proj = nn.Linear(inner, width, bias=False)
        self.decay, self.skip, self.dt_bias = (nn.Parameter(torch.empty(heads)) for _ in range(3))
        self.norm = nn.Parameter(torch.empty(inner)) if normed else None

    @staticmethod
    def _step(state, token):
        x, fades, put, read = token
        state = state * fades + x * put
        return state, torch.matmul(state, read).squeeze(-1)

    def _of_heads(self, x):
        return x.reshape(x.shape[0], self.groups, 1, self.size).expand(-1, -1, self.heads // self.groups, -1).reshape(x.shape[0], self.heads, self.size)

    def _text(self, x, kept, state):
        length, many = x.shape[1], self.groups * self.size
        gate, x, time = self.in_proj(x).split([self.inner, self.inner + 2 * many, self.heads], dim=-1)
        x, kept = self._mixed(x, kept)
        x, put, read = x.split([self.inner, many, many], dim=-1)
        x = x.reshape(length, self.heads, -1)
        time = nn.functional.softplus(time[0] + self.dt_bias)
        state, out = _token_by_token(self._step, state, ((x * time[..., None])[..., None], torch.exp(self.decay * time)[..., None, None],
                                                         self._of_heads(put)[:, :, None], self._of_heads(read)[..., None]))
        out = (out + x * self.skip[:, None]).reshape(1, length, self.inner) * nn.functional.silu(gate)
        if self.norm is not None:
            groups = out.reshape(1, length, self.groups, -1)
            out = (groups * torch.rsqrt(groups.pow(2).mean(-1, keepdim=True) + self.eps)).reshape(1, length, self.inner) * self.norm
        return self.out_proj(out), kept, state


def _beside(own, state):
    """The attention [own] with a [state] beside it, both reading the same and their answers added, as in Falcon H1"""
    kind = type(own)

    def forward(self, hidden_states, past_key_values=None, cache_position=None, **more):
        out, weights = kind.forward(self, hidden_states, past_key_values=past_key_values, cache_position=cache_position, **more)
        return out + self.mamba(hidden_states, past_key_values=past_key_values, cache_position=cache_position)[0], weights
    own.mamba = state
    own.__class__ = type("AttentionAndState", (kind,), {"forward": forward})
    return own


def _bloom(own):
    """BLOOM's layers over a cache of a set length. transformers asks how many tokens it holds and measures the distances to
    those, which a program can't: here they are to every place of the cache, and the mask hides the ones not filled"""
    kind = type(own)

    def forward(self, input_ids=None, past_key_values=None, cache_position=None, **more):
        if past_key_values is None:
            return kind.forward(self, input_ids, cache_position=cache_position, **more)
        from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions
        x = self.word_embeddings_layernorm(self.word_embeddings(input_ids))
        places = past_key_values.get_max_cache_shape()
        distances = self.build_alibi_tensor(torch.ones(1, places), self.num_heads, dtype=x.dtype)
        hidden = torch.arange(places)[None] > cache_position[:, None]
        mask = torch.zeros(hidden.shape, dtype=x.dtype).masked_fill(hidden, torch.finfo(x.dtype).min)[None, None]
        for layer in self.h:
            x = layer(x, layer_past=past_key_values, attention_mask=mask, use_cache=True, alibi=distances, cache_position=cache_position)[0]
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=self.ln_f(x), past_key_values=past_key_values)
    own.__class__ = type("BloomOfASetLength", (kind,), {"forward": forward})


class _Nothing(nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


class GatedAttention(nn.Module):
    """Qwen 3.5's attention: Qwen 3's, with a gate on what it says that q_proj gives beside the queries, and of a head only
    the first numbers turned by the position"""

    def __init__(self, own):
        super().__init__()
        for name in ("config", "layer_idx", "head_dim", "num_key_value_groups", "scaling", "attention_dropout", "is_causal", "sliding_window"):
            setattr(self, name, getattr(own, name))
        self.q_proj = nn.Linear(own.q_proj.in_features, 2 * own.q_proj.out_features, bias=False)
        self.k_proj, self.v_proj, self.o_proj, self.q_norm, self.k_norm = own.k_proj, own.v_proj, own.o_proj, own.q_norm, own.k_norm

    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, cache_position=None, **kwargs):
        from transformers.models.phi3.modeling_phi3 import apply_rotary_pos_emb
        from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS, eager_attention_forward
        shape = hidden_states.shape[:-1]
        query, gate = self.q_proj(hidden_states).view(*shape, -1, 2 * self.head_dim).chunk(2, dim=-1)
        query = self.q_norm(query).transpose(1, 2)
        key = self.k_norm(self.k_proj(hidden_states).view(*shape, -1, self.head_dim)).transpose(1, 2)
        value = self.v_proj(hidden_states).view(*shape, -1, self.head_dim).transpose(1, 2)
        cos, sin = position_embeddings
        query, key = apply_rotary_pos_emb(query, key, cos, sin)
        if past_key_values is not None:
            key, value = past_key_values.update(key, value, self.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position})
        attend = eager_attention_forward if self.config._attn_implementation == "eager" else ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        out, weights = attend(self, query, key, value, attention_mask, dropout=0.0, scaling=self.scaling, sliding_window=self.sliding_window, **kwargs)
        return self.o_proj(out.reshape(*shape, -1).contiguous() * torch.sigmoid(gate.reshape(*shape, -1))), weights


def put_in(model):
    """[model] with these parts in the place of transformers' own; experts when its config has some (num_local_experts)"""
    many = getattr(model.config, "num_local_experts", None) or 0
    if many:
        for layer in model.model.layers:
            layer.mlp = Experts(model.config.hidden_size, model.config.intermediate_size, many, model.config.num_experts_per_tok)
    if model.config.model_type == "lfm2":
        for layer in model.model.layers:
            if not layer.is_attention_layer:
                layer.conv = ShortConv(layer.conv)
    if model.config.model_type == "bloom":
        _bloom(model.transformer)
    delta = getattr(model.config, "delta_net", None)
    if delta:
        config, turns = model.config, model.model.rotary_emb
        for i, layer in enumerate(model.model.layers):
            layer.self_attn = GatedAttention(layer.self_attn) if i not in delta["layers"] else DeltaNet(
                config.hidden_size, config.rms_norm_eps, delta["conv"], delta["size"], delta["key_heads"], delta["value_heads"])
        turned = torch.arange(0, delta["turned"], 2, dtype=torch.float32, device="cpu") / delta["turned"]
        turns.register_buffer("inv_freq", 1.0 / config.rope_parameters["rope_theta"] ** turned, persistent=False)
        turns.original_inv_freq = turns.inv_freq
    mamba = getattr(model.config, "mamba", None)
    if mamba:
        config = model.config
        for i, layer in enumerate(model.model.layers):
            if mamba["kind"] == 1:
                # Its layers are this alone
                layer.self_attn = Mamba(config.hidden_size, mamba["conv"], mamba["inner"], mamba["size"], mamba["rank"])
                layer.post_attention_layernorm, layer.mlp = nn.Identity(), _Nothing()
            elif i in mamba["layers"]:
                state = Mamba2(config.hidden_size, mamba["conv"], mamba["inner"], mamba["size"], mamba["rank"], mamba["groups"], config.rms_norm_eps, mamba["normed"])
                layer.self_attn = _beside(layer.self_attn, state) if mamba["beside"] else state
        if mamba["unturned"]:
            # No positions at all: turned by nothing
            turns = model.model.rotary_emb
            turns.register_buffer("inv_freq", torch.zeros(turns.inv_freq.shape, device="cpu"), persistent=False)
            turns.original_inv_freq = turns.inv_freq
    return model


#: A GGUF's names of a layer's experts, each a tensor of all of them
_NAMES = {"ffn_gate_exps": "gate_proj", "ffn_up_exps": "up_proj", "ffn_down_exps": "down_proj"}
#: and of what [DeltaNet] has, and the norm Qwen 3.5 calls otherwise than Qwen 3
_DELTA = {"attn_qkv.weight": "in_proj_qkv.weight", "attn_gate.weight": "in_proj_z.weight", "ssm_alpha.weight": "in_proj_a.weight", "ssm_beta.weight": "in_proj_b.weight",
          "ssm_out.weight": "out_proj.weight", "ssm_conv1d.weight": "conv", "ssm_a": "decay", "ssm_dt.bias": "dt_bias", "ssm_norm.weight": "norm.weight"}

_JOINED = {"attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight"), "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight")}
_MAMBA = {"ssm_in.weight": "in_proj.weight", "ssm_x.weight": "x_proj.weight", "ssm_dt.weight": "dt_proj.weight", "ssm_out.weight": "out_proj.weight", "ssm_conv1d.weight": "conv",
          "ssm_conv1d.bias": "conv_bias", "ssm_a": "decay", "ssm_d": "skip", "ssm_dt.bias": "dt_bias", "ssm_norm.weight": "norm"}


def split(name: str, weights, config) -> dict:
    """The tensor [name] of a GGUF as the weights of these parts, by their names in the model; empty for any other tensor"""
    if not name.startswith("blk."):
        return {}
    _, block, rest = name.split(".", 2)
    at = f"model.layers.{block}"
    if getattr(config, "num_local_experts", None):
        if rest == "ffn_gate_inp.weight":
            return {f"{at}.mlp.gate": weights}
        if (of := _NAMES.get(rest.removesuffix(".weight"))) is not None:
            # The experts' one under the other; of what is added up at the end, side by side
            many, rows, columns = weights.shape
            return {f"{at}.mlp.{of}.weight": weights.swapaxes(0, 1).reshape(rows, many * columns) if of == "down_proj" else weights.reshape(many * rows, columns)}
    if getattr(config, "delta_net", None):
        if rest == "post_attention_norm.weight":
            return {f"{at}.post_attention_layernorm.weight": weights}
        if rest in _JOINED:
            # Two matrices of the same input, one under the other
            above, below = _JOINED[rest]
            delta = config.delta_net
            rows = delta["value_heads"] if rest == "ssm_beta_alpha.weight" else delta["size"] * (2 * delta["key_heads"] + delta["value_heads"])
            return {f"{at}.self_attn.{_DELTA[above]}": weights[:rows], f"{at}.self_attn.{_DELTA[below]}": weights[rows:]}
        if rest in _DELTA:
            return {f"{at}.self_attn.{_DELTA[rest]}": weights}
    if getattr(config, "mamba", None):
        if rest == "ffn_norm":
            return {f"{at}.post_attention_layernorm.weight": weights}
        if rest == "ssm_dt.bias" and config.mamba["kind"] == 1:
            return {f"{at}.self_attn.dt_proj.bias": weights}
        if rest == "ssm_norm.weight" or config.mamba["kind"] == 2 and rest in ("ssm_a", "ssm_d"):
            weights = weights.reshape(-1)  # by groups, and of one column
        if rest in _MAMBA:
            return {f"{at}.self_attn.{'mamba.' if config.mamba['beside'] else ''}{_MAMBA[rest]}": weights}
    return {}

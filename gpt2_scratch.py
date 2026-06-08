import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutput

class GPT2Config:
    def __init__(self, vocab_size=50257, n_positions=1024, n_embd=768, n_layer=12, n_head=12, layer_norm_epsilon=1e-5, **kwargs):
        self.vocab_size = vocab_size
        self.n_positions = n_positions
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.n_head = n_head
        self.layer_norm_epsilon = layer_norm_epsilon
        for k, v in kwargs.items():
            setattr(self, k, v)

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # Combine Q, K, V projections into one linear layer for batch execution
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        
        # Causal mask buffer registered as non-persistent to match PyTorch/HF standard
        self.register_buffer("bias", torch.tril(torch.ones(config.n_positions, config.n_positions))
                                     .view(1, 1, config.n_positions, config.n_positions),
                             persistent=False)

    def forward(self, x):
        B, T, C = x.size() # Batch size, sequence length, embedding dim (n_embd)
        
        # Project and split query, key, value
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=-1)
        
        # Reshape to multi-head: (B, T, nh, hs) -> transpose to (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        
        # Scaled dot-product causal attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        
        # Combine heads
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # Final output projection
        y = self.c_proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        # GPT-2 uses approximate gelu
        self.act = nn.GELU(approximate="tanh")

    def forward(self, x):
        x = self.c_fc(x)
        x = self.act(x)
        x = self.c_proj(x)
        return x

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class GPT2ModelScratch(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.h = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)

    def forward(self, input_ids):
        device = input_ids.device
        b, t = input_ids.size()
        assert t <= self.config.n_positions, f"Cannot forward sequence of length {t}, maximum positions is {self.config.n_positions}"
        
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0)
        
        # Sum token and positional embeddings
        tok_emb = self.wte(input_ids)
        pos_emb = self.wpe(pos)
        x = tok_emb + pos_emb
        
        # Forward through transformer layers
        for block in self.h:
            x = block(x)
            
        x = self.ln_f(x)
        return x

class GPT2LMHeadModelScratch(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = GPT2ModelScratch(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # We initialize lm_head.weight separately to avoid safetensors shared memory error.
        # It is loaded with the pretrained weights during loading.
        pass

    def forward(self, input_ids, labels=None, **kwargs):
        # Forward pass of the transformer base
        x = self.transformer(input_ids)
        logits = self.lm_head(x)
        
        loss = None
        if labels is not None:
            # Shift logits and labels for causal LM loss calculation
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            
        # Return object compatible with Hugging Face Trainer and standard APIs
        return CausalLMOutput(loss=loss, logits=logits)

    @classmethod
    def from_pretrained(cls, model_name_or_path="gpt2"):
        from transformers import AutoConfig, AutoModelForCausalLM
        from safetensors.torch import load_file
        
        print(f"Loading config from pretrained config name or path '{model_name_or_path}'")
        config_hf = AutoConfig.from_pretrained(model_name_or_path)
        
        config = GPT2Config(
            vocab_size=config_hf.vocab_size,
            n_positions=config_hf.n_positions,
            n_embd=config_hf.n_embd,
            n_layer=config_hf.n_layer,
            n_head=config_hf.n_head,
            layer_norm_epsilon=getattr(config_hf, "layer_norm_epsilon", 1e-5),
            bos_token_id=getattr(config_hf, "bos_token_id", 50256),
            eos_token_id=getattr(config_hf, "eos_token_id", 50256),
            pad_token_id=getattr(config_hf, "pad_token_id", None)
        )
        
        model = cls(config)
        
        # Check if local directory containing saved model exists
        if os.path.isdir(model_name_or_path):
            print(f"Loading local weights from folder '{model_name_or_path}'")
            state_dict_path = os.path.join(model_name_or_path, "model.safetensors")
            if os.path.exists(state_dict_path):
                sd = load_file(state_dict_path)
            else:
                state_dict_path = os.path.join(model_name_or_path, "pytorch_model.bin")
                sd = torch.load(state_dict_path, map_location="cpu")
            model.load_state_dict(sd)
        else:
            # Load from Hugging Face hub
            print(f"Loading weights from Hugging Face Hub model '{model_name_or_path}'")
            hf_model = AutoModelForCausalLM.from_pretrained(model_name_or_path)
            hf_sd = hf_model.state_dict()
            
            sd = model.state_dict()
            print("Mapping weights (transposing Conv1D weights to nn.Linear format)")
            for k in sd.keys():
                src_key = k
                if src_key not in hf_sd:
                    if src_key == "lm_head.weight" and "transformer.wte.weight" in hf_sd:
                        with torch.no_grad():
                            sd["lm_head.weight"].copy_(hf_sd["transformer.wte.weight"])
                        continue
                    if "attn.bias" in k or "attn.masked_bias" in k:
                        continue
                    raise ValueError(f"Key {src_key} not found in HF state dict.")
                
                # Transpose weights of Conv1D projections
                if any(suffix in k for suffix in [".c_attn.weight", ".c_proj.weight", ".c_fc.weight"]):
                    with torch.no_grad():
                        sd[k].copy_(hf_sd[src_key].t())
                else:
                    with torch.no_grad():
                        sd[k].copy_(hf_sd[src_key])
                        
        print(f"Model successfully loaded from '{model_name_or_path}'!")
        return model

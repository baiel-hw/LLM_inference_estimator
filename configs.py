from dataclasses import dataclass
from typing import Optional

@dataclass
class HardwareConfig:
    tp_size: int=1
    ep_size: int=1
    single_gpu_flop: float=312e12
    inter_gpu_bandwidth: float=300e9
    all_reduce_lsatency: Optional[float] = None

    def __post_init__(self):
        if self.all_reduce_lsatency is None:
            self.all_reduce_lsatency = 5e-6+(self.tp_size-1)*1e-6



@dataclass
class ModelConfig:
    num_layers: int= 32
    hidden_size: int=1
    ffn_hidden_size: int=1
    num_attention_heads: int = 32
    vocab_size: int= 32000
    num_experts: int = 0
    top_k_experts: int = 2
    use_flash_attention: bool = True
    num_key_value_heads: Optional[int] = None

    def __post_init__(self):
        if self.num_key_value_heads is None:
            self.num_attention_heads = self.num_attention_heads
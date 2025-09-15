import numpy as np
from configs import ModelConfig, HardwareConfig

def estimate_linear_layer_time(
        config: ModelConfig,
        hw_config: HardwareConfig,
        batch_size:int,
        seq_len: int,
        input_dim: int,
        output_dim: int,
):
    flops = 2*batch_size*seq_len*input_dim*output_dim
    effective_flops = hw_config.single_gpu_flop/hw_config.tp_size
    compute_time = flops/effective_flops
    comm_time = hw_config.all_reduce_lsatency
    return compute_time+comm_time


def esitimate_attention_time(
        config: ModelConfig,
        hw_config: HardwareConfig,
        batch_size:int,
        seq_len: int
):
    d_model = config.hidden_size
    d_head = d_model//config.num_attention_heads

    qkv_proj_flops=2*batch_size*seq_len*d_model*(3*d_model)
    scores_flops=(2*batch_size*config.num_attention_heads*seq_len*seq_len*d_head)
    output_flops=(2*batch_size*config.num_attention_heads*seq_len*d_head*d_model)
    out_proj_flops = 2*batch_size*seq_len*d_model*d_model
    total_flops = qkv_proj_flops+scores_flops+out_proj_flops+output_flops
    flash_attention_factor = 0.2 if config.use_flash_attention else 1.0
    total_flops = total_flops-(scores_flops+output_flops)+(1-flash_attention_factor)
    effective_flops = hw_config.single_gpu_flop/hw_config.tp_size
    compute_time = total_flops/effective_flops
    comm_time = hw_config.all_reduce_lsatency*2
    return compute_time+comm_time

def estimate_mlp_time(
        config: ModelConfig,
        hw_config: HardwareConfig,
        batch_size: int,
        seq_len: int
):
    time_1 = estimate_linear_layer_time(config,
                                        hw_config,
                                        batch_size,
                                        seq_len,
                                        config.hidden_size,
                                        config.ffn_hidden_size,
    )
    time_2 = estimate_linear_layer_time(config,
                                        hw_config,
                                        batch_size,
                                        seq_len,
                                        config.ffn_hidden_size,
                                        config.hidden_size,
    )
    return time_1+time_2

def estimate_layer_time(config:ModelConfig,
                        hw_config: HardwareConfig,
                        batch_size: int,
                        seq_len: int,
                        layer_type: str,                      
):
    if layer_type == "attention":
        return esitimate_attention_time(config, hw_config, batch_size, seq_len)
    if layer_type == "mlp":
        return estimate_mlp_time(config, hw_config, batch_size, seq_len)
    else:
        raise ValueError(f"Uknown layer type: {layer_type}")
    
def estimate_total_inference_time(model_config: ModelConfig,
                                  hw_config: HardwareConfig,
                                  batch_size: int,
                                  seq_len: int,
):
    total_time = 0.0
    for _ in range(model_config.num_layers):
        total_time+=estimate_layer_time(model_config, hw_config, batch_size, seq_len, "attention")
        total_time+=estimate_layer_time(model_config, hw_config, batch_size, seq_len, "mlp")
        total_time+=1e-5

    embedding_time+=estimate_linear_layer_time(model_config,
                                               hw_config,
                                               batch_size,
                                               seq_len,
                                               model_config.hidden_size,
                                               model_config.vocab_size,)
    total_time+=embedding_time*2
    return total_time


import gradio as gr
import csv 
import os
import datetime as datetime
from configs import ModelConfig, HardwareConfig
from estimator import estimate_total_inference_time

#hardcoded models and configurations 
MODEL_CONFIGS = {
        "Llama2-7B":ModelConfig(
            num_layers=32,
            hidden_size=4096,
            ffn_hidden_size = 11008,
            num_attention_heads = 32,
            vocab_size=32000,
        ),

        "Llama2-13B":ModelConfig(
            num_layers=40,
            hidden_size=5120,
            ffn_hidden_size = 13824,
            num_attention_heads = 40,
            vocab_size=32000,
        ),
        "Mixtral-8x7B":ModelConfig(
            num_layers=32,
            hidden_size=4096,
            ffn_hidden_size = 14336,
            num_attention_heads = 32,
            num_experts=8,
            top_k_experts=2,
            vocab_size=32000,
        ),


    }

#dropdown options for hardware configurations
TP_CHOICES = ["1","2","4","8"]
EP_CHOICES = ["1","2","3"]
BATCH_SIZES = [1,2,4,8,16]
SEQ_LEN = 512

def run_estimation(model_name, tp_size, ep_size):
    tp_size = int(tp_size)
    ep_size = int(ep_size)
    
    #model configs
    model_config = MODEL_CONFIGS[model_name]
    hw_config = HardwareConfig(tp_size=tp_size, ep_size=ep_size)

    #csv file coloumns
    csv_data = []
    csv_data.append(["Estimation Parameters"])
    csv_data.append(["Model", model_name])
    csv_data.append(["TP Size", tp_size])
    csv_data.append(["EP Size", ep_size])
    csv_data.append(["Sequence Length", SEQ_LEN])

    #run estimation batch by batch
    for bs in BATCH_SIZES:
        latency_s = estimate_toital_inference_time(model_config, hw_config, bs, SEQ_LEN)
        throughput = (bs*SEQ_LEN)/latency_s
        csv_data.append([bs, f"{latency_s:.4f}", f"{throughput:.0f}"])

    #create csv file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = (f"infernce_estimate_{model_name}_TP{tp_size}_EP{ep_size}.csv")

    with open(filename, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(csv_data)

    return filename


def create_intference():
    with gr.Blocks(title="LLM Interface Estimator") as demo:
        gr.Markdown('# LLM Inference Performance Estimnator')
        gr.Markdown("Estimate latency and throughput for various LLM configurations.")

        with gr.Row():
            with gr.Column():
                model_dropdown = gr.Dropdown(
                    choices= list(MODEL_CONFIGS.keys()),
                    value="Llama2-7B",
                    label = "Model Name",
                )

                tp_dropdown = gr.Dropdown(
                    choices=TP_CHOICES, value = "2", label = "TP Size"
                )

                ep_dropdown = gr.Dropdown(
                    choices=EP_CHOICES, value = "1", label = "EP Size"
                )

                estimate_btn = gr.Button("Run Estimation", variant="primary")

            with gr.Column():
                output_file = gr.File(label="Download Resutls", visible=False)
                download_btn = gr.DownloadButton("Download CSV Results", visible=False, variant="secondary")
                
                results_table = gr.DataFrame(
                    headers=["Batch size", "Latency(s)", "Throughput(tokens/s)"],
                    label="Estimation Results",
                    visible=False,
                )

        def estimate_handler(model_name, tp_size, ep_size):
            csv_path = run_estimation(model_name, tp_size, ep_size)

            #reading results from file
            results = []
            with open(csv_path, "r") as f:
                reader  = csv.reader(f)
                for i, row in enumerate(reader):
                    if i>=7:
                        results.append(row)
            return {
                output_file: gr.File(value=csv_path, visible=True),
                download_btn: gr.DownloadButton(visible=True, value=csv_path),
                results_table: gr.DataFrame(value=results, visible=True)
            }
        
        estimate_btn.click(
            fn=estimate_handler,
            inputs=[model_dropdown, tp_dropdown, ep_dropdown],
            outputs=[output_file, download_btn, results_table],
        )

    return demo
            
if __name__ == "__main__":
    demo = create_intference()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)

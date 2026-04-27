import json, os, torch, argparse
from utils import print_gpu_mem, load_model, select_gpu, load_config, merge_configs
from orchestrator import orchestrator
from dataset import PatientDataset
from sparrow import SparrowModel
from benchmark_ml import run_ml_benchmark

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Sparrow Model Runner")

    parser.add_argument("--config", type=str,
                        help="Path to JSON configuration file")
    
    parser.add_argument("--mode", type=str, choices=["inference", "finetune", "rl", "evaluate_inference", "inference_baseline"],
                        metavar="MODE", default=None, help="Mode to run: inference, finetune, rl, evaluate_inference, or inference_baseline")
    
    parser.add_argument("--model_name", type=str, choices=["deepseek-Llama-70B", "Llama-3.2-11B", "Llama-3.3-70B", ],
                        default=None, help="Model name to use")
    
    parser.add_argument("--input_dir", type=str, default=None,
                        help="Directory containing input JSON files")
    
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory to save output files")
    
    parser.add_argument("--single_modality", type=str, choices=["clinical", "imaging", "genomics", "cognitive"], default=None,
                        help="Run single modality experiment using only the specified modality if specified. "
                        "If not specified, all modalities will be used.")
    
    parser.add_argument("--eval", action="store_true", default=None,
                        help="Evaluate the model directly after training")
    
    parser.add_argument("--eval_only", action="store_true", default=None,
                        help="Evaluate the model from pretrained")
    
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Batch size for processing")
    parser.add_argument("--num_gpus_avail", type=int, default=None,
                        help="Number of GPUs requested for processing")
    parser.add_argument("--gpu_nums", type=str, default=None,
                        help="Comma-separated list of GPU card numbers to use (e.g., '0,1,2')")
    
    # Fine-tuning specific arguments
    parser.add_argument("--learning_rate", type=float, default=None,
                        help="Learning rate for fine-tuning")
    
    parser.add_argument("--epochs", type=int, default=None,
                        help="Number of epochs for fine-tuning")
    
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    # Load configuration from file if provided
    config = merge_configs(args)
    
    print('Starting Sparrow')
    print(f'Mode: {config["mode"]}')
    print(f'Input directory: {config["input_dir"]}')
    print(f'Output directory: {config["output_dir"]}')
    print(f'Model name: {config["model_name"]}')
    print(f'Runing evaluation from pretrained: {config["eval_only"]}')
    os.makedirs(config["output_dir"], exist_ok=True)

    # Check GPU memory usage before loading the model - optional
    # print_gpu_mem()

    # Optional: Select n GPUs
    if config["gpu_nums"] is None:
        print('No GPU number given, selecting GPU with least memory usage.')
        config["gpu_nums"] = ','.join(select_gpu(int(config["num_gpus_avail"]), verbose=True))
    os.environ["CUDA_VISIBLE_DEVICES"] = config["gpu_nums"]
    print('Using GPU: ', config["gpu_nums"])
    print('Current working directory: ', os.getcwd())

    # Set device to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize model
    sparrow_model = SparrowModel(config["model_name"], config=config)

    # Create dataset
    dataset = PatientDataset(config["input_dir"])
    print(f'Loaded {len(dataset)} patient records')
    # Create data splits to be used for fine tuning and RL
    dataset.set_data_splits(test_size=config.get("test_size", 0.1), 
                        val_size=config.get("val_size", 0.1), random_state=config.get("random_state", 42))

    # Run in the specified mode
    if config["mode"] == "inference":
        sparrow_model.run_inference_legacy(dataset)
    # Run evaluation on trained model (RL or finetune). New common streamlined evaluation - skip all next steps if eval_only
    elif config["eval_only"]:
        sparrow_model.evaluate_inference(dataset)
    elif config["mode"] == "finetune":
        sparrow_model.fine_tune(dataset)
    elif config["mode"] == "rl":
        sparrow_model.run_rl(dataset)
        if config["eval"]:
            sparrow_model.evaluate_inference(dataset)    
    else:
        raise ValueError(f"Invalid mode: {config['mode']}. Choose 'inference', 'finetune', 'rl', 'evaluate_inference', or 'inference_baseline'.")
        
    print("Sparrow run completed successfully.")
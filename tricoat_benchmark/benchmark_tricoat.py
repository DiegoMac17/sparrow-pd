import os, argparse, json
from copy import deepcopy
from itertools import product
from train_tricoat import train
from test_tricoat import test
from dataset_tricoat import PatientDataset
from torch.utils.data import DataLoader
from utils_tricoat import select_gpu, print_gpu_mem

def run_tricoat_benchmark(config:dict):
    """
    Run the the TriCoat benchmark to compare against Sparrow.
    
    Args:
        config (dict): Configuration dictionary containing parameters for the benchmark.
        Expects config to contain:
        - "input_dir": directory of patient JSON files
        - "output_dir": directory to save results (will be created if needed)
        - "test_size": float (0 < test_size < 1), e.g. 0.2
        - "val_size": float (0 < val_size < 1), e.g. 0.1
        - "random_state": int (default: 42)    
    Returns:
        results_dict_all_splits: Dictionary containing results for each split.
    """
    
    print('Starting TriCoAT Benchmark Run')
    print('----------------------------------')
    print(f'Input directory: {config["input_dir"]}')
    print(f'Output directory: {config["output_dir"]}')

    if config["gpu_nums"] is None:
        print('No GPU number given, selecting GPU with least memory usage.')
        config["gpu_nums"] = ','.join(select_gpu(int(config["num_gpus_avail"]), verbose=True))
    os.environ["CUDA_VISIBLE_DEVICES"] = config["gpu_nums"]
    print('Using GPU: ', config["gpu_nums"])
    print('Current working directory: ', os.getcwd())
    
    # ------------------------------- 
    # 1. Load data and hyperparameters
    # -------------------------------

    input_dir = config["input_dir"]
    output_dir = config["output_dir"]
    test_size = config.get("test_size", 0.2)
    val_size = config.get("val_size", 0.1)
    random_state = config.get("random_state", 42)
    run_config = config.get("run_config", {})

    os.makedirs(output_dir, exist_ok=True)

    train_dataset = PatientDataset(
        json_dir=input_dir,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
        split="train"
    )

    val_dataset = PatientDataset(
        json_dir=input_dir,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
        split="val"
    )

    test_dataset = PatientDataset(
        json_dir=input_dir,
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
        split="test"
    )

    batch_size = config.get("batch_size", 64)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)


    # -------------------------------
    # 2. Train and validate the model
    # -------------------------------

    print('Starting training and validation...')

    grid = config.get("grid")
    selection_metric = config.get("selection_metric", "val_auc")
    maximize_metrics = {"val_auc", "balanced_accuracy", "f1_score", "mean_ppv", "mean_npv"}
    minimize_metrics = {"val_loss"}
    if grid and isinstance(grid, dict) and len(grid) > 0:
        keys = list(grid.keys())
        values_lists = [grid[k] for k in keys]

        trials = []
        best_model = None
        best_config = None
        best_score = None

        for combo in product(*values_lists):
            trial_cfg = deepcopy(run_config)
            for k, v in zip(keys, combo):
                trial_cfg[k] = v

            model_trial = train(
                train_loader=train_loader,
                val_loader=val_loader,
                output_dir=output_dir,
                config=trial_cfg
            )

            val_results = test(
                model=model_trial,
                test_loader=val_loader,
                output_dir=output_dir,
                config=trial_cfg
            )

            score = val_results.get(selection_metric)
            trials.append({
                "params": {k: trial_cfg[k] for k in keys},
                "metrics": val_results
            })

            if score is None:
                continue

            if (selection_metric in maximize_metrics and (best_score is None or score > best_score)) or \
               (selection_metric in minimize_metrics and (best_score is None or score < best_score)):
                best_score = score
                best_model = model_trial
                best_config = deepcopy(trial_cfg)

        # Fallback if nothing improved
        if best_model is None:
            best_model = train(
                train_loader=train_loader,
                val_loader=val_loader,
                output_dir=output_dir,
                config=run_config
            )
            best_config = deepcopy(run_config)

        # Evaluate best on test
        results = test(
            model=best_model,
            test_loader=test_loader,
            output_dir=output_dir,
            config=best_config
        )
        print('Testing completed.')

        # Save grid results
        grid_file = os.path.join(output_dir, "tricoat_grid_results.json")
        with open(grid_file, "w") as gf:
            json.dump({
                "selection_metric": selection_metric,
                "trials": trials,
                "best_score": best_score,
                "best_params": {k: best_config.get(k) for k in keys} if best_config else {}
            }, gf, indent=4)
        print(f"Grid search results saved to {grid_file}")
    else:
        # Single run (no grid)
        model = train(
            train_loader=train_loader,
            val_loader=val_loader,
            output_dir=output_dir,
            config=run_config
        )
        print('Training and validation completed.')
        results = test(
            model=model,
            test_loader=test_loader,
            output_dir=output_dir,
            config=run_config
        )
        print('Testing completed.') 

    # -------------------------------
    # 3. Results and metrics
    # -------------------------------
    # Save results to output directory
    results_file = os.path.join(output_dir, "tricoat_results.json")
    with open(results_file, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to {results_file}")
    print('----------------------------------')
    print('TriCoAT Benchmark Run completed successfully.')


# Run
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run tricoat baselines on patient data")
    parser.add_argument("--config", type=str, default='/path/to/sparrow/configs/benchmarks/tricoat_benchmark_hypertune_config.json', #default="/path/to/sparrow/configs/benchmarks/tricoat_benchmark_config.json",
                        help="Path to JSON config file containing input_dir, output_dir, test_size, val_size, random_state, (optional) tune")
    args = parser.parse_args()

    with open(args.config, "r") as cf:
        cfg = json.load(cf)
    run_tricoat_benchmark(cfg)

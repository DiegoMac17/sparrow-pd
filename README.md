# SPARROW

**Subtyping Parkinson's Disease with Agentic Reasoning and Robust Omics Workflow**

SPARROW is a multimodal framework that integrates genomic, imaging, clinical, and cognitive data for Parkinson's disease severity subtyping. It uses specialist modules for omics and MRI analysis combined with a large language model-based reasoner that produces transparent, chain-of-thought diagnostic classifications.

Applied to the [Parkinson's Progression Markers Initiative (PPMI)](https://www.ppmi-info.org/) dataset, SPARROW classifies patients into four categories: Healthy Control, Slow Progressing, Moderate Progressing, and Fast Progressing Parkinson's disease.

## Architecture

```
Patient JSON files --> PatientDataset (stratified, group-aware splits)
                   --> Orchestrator (prompt building --> LLM inference --> expert tools)
                   --> JSON result files (diagnosis + reasoning trace)
```

### Core Modules

| File | Role |
|------|------|
| `sparrow.py` | Model wrapper for fine-tuning, in-context learning, and RL (GRPO) |
| `orchestrator.py` | Multi-step pipeline: modality-aware prompts, LLM calls, expert aggregation |
| `orchestrator_wrapper.py` | CLI entry point: parses args, merges config, dispatches |
| `dataset.py` | Patient data loading with stratified group-aware train/val/test splitting |
| `results.py` | Parses output JSONs, computes balanced accuracy, macro F1, PPV, NPV |
| `utils.py` | Model loading, GPU selection, metric utilities |
| `experts.py` | Specialist tool wrappers (OntoGPT for genomics, MRI report generator) |
| `benchmark_ml.py` | Classical ML baselines (SVM, Random Forest, XGBoost) |
| `tricoat_benchmark/` | TriCoAT multi-modal attention classifier |

## Installation

```bash
conda env create -f hf-environment.yml
conda activate hf
pip install trl deepspeed  # if not included in the environment file
```

**Requirements:** Python >= 3.11, PyTorch >= 2.6.0 with CUDA, Transformers, TRL, DeepSpeed.

## Usage

### Inference (zero-shot)

```bash
python orchestrator_wrapper.py \
    --config configs/config_base_medgemma4b.json \
    --mode inference \
    --input_dir /path/to/patient/jsons \
    --output_dir /path/to/results
```

### RL Training (GRPO)

```bash
python orchestrator_wrapper.py \
    --config configs/config_rl_qwen33_8b_long_e5_new_prompt.json \
    --mode rl
```

### Evaluate Saved Results

```bash
python orchestrator_wrapper.py \
    --config configs/config_rl_qwen33_8b_long_e5_eval_inference.json \
    --mode evaluate_inference
```

### ML Baselines

```bash
python benchmark_ml.py --input_dir /path/to/data --output_dir /path/to/results
```

### Supported Modes

| Mode | Description |
|------|-------------|
| `inference` | Zero-shot LLM diagnosis |
| `inference_baseline` | Baseline zero-shot (no expert tools) |
| `finetune` | Supervised fine-tuning |
| `rl` | GRPO reinforcement learning |
| `evaluate_inference` | Load saved outputs and compute metrics |

## Data Format

### Input

Each patient is a JSON file named `PATNO_Visit_Dx.json` with modality sections:

```json
{
    "Demographic": {"Age": 65.0, "Gender": 1, "Race": 1.0, ...},
    "Genetics": {"PAT": 0.0, "MAT": 0.0, ...},
    "Clinical": {"Alphasynuclein level": 1850.0, "Amyloid beta level": 700.0, ...},
    "Cognitive": {"upsit": 34.0, "moca": 29.0},
    "Imaging": {"ROI1vol": 1900000.0, "ROI2vol": 3800000.0}
}
```

Where `Dx` encodes: 0 = Healthy Control, 1 = Slow, 2 = Moderate, 3 = Fast Progressing.

### Output

Result files are named `PATNO_Visit_Dx_ModelName.json`:

```json
{
    "analysis": "Chain-of-thought reasoning trace...",
    "diagnosis": "Moderate Progressing Parkinsons",
    "probabilities": {"Healthy Control": 0.05, ...}
}
```

## Configuration

JSON configs in `configs/` control all parameters. CLI arguments override config file values.

Key fields: `mode`, `model_name`, `input_dir`, `output_dir`, `single_modality`, `num_gpus_avail`, `gpu_nums`, `run_config` (lr, epochs, batch_size), `eval_config` (max_new_tokens, temperature).

Use `--single_modality` to run ablation studies with a single data modality (`clinical`, `imaging`, `genomics`, or `cognitive`).

## Supported Models

Qwen 2.5 series (1.5B-32B), Llama 3.2/3.3 (11B-70B), DeepSeek-R1-Distill, MedGemma (4B, 27B), OpenBioLLM, Bamba-9B.

## Citation

If you use SPARROW in your research, please cite:

```bibtex
@article{machado2025sparrow,
    title={SPARROW: Subtyping Parkinson's Disease with Agentic Reasoning and Robust Omics Workflow},
    author={Machado Reyes, Diego and Yan, Pingkun},
    year={2025}
}
```

## License

This project is for research purposes. Please see the repository license for details.

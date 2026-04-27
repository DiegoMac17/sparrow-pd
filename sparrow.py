import json, os, random
import torch
from tqdm import tqdm
from typing import Dict, List, Any, Optional
from torch.utils.data import Dataset, DataLoader, Subset
from utils import accuracy_reward_func, format_reward_func, print_gpu_mem, load_model, json_collate_fn, extract_new_context, json_collate_fn_inference, get_default_config
from orchestrator import orchestrator
from dataset import PatientDataset
from functools import partial, update_wrapper 
from trl import GRPOConfig, GRPOTrainer   
from datasets import Dataset as HFDataset

class SparrowModel:
    """Model class that handles both inference and fine-tuning."""
    
    def __init__(self, model_name: str, config: Optional[Dict[str, Any]] = None, device: Optional[torch.device] = None):
        """Initialize the model.
        
        Args:
            model_name: Name of the model to load
            config: Optional configuration dictionary
            device: Device to use for computation
        """

        # Initialize configuration
        self.config = config or get_default_config()
        self.config["model_name"] = model_name  # Ensure model_name is set

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        print(f"Using device: {self.device}")
        print_gpu_mem()
        
        # Load model and tokenizer
        self.model_name = model_name
        self.tokenizer, self.model = load_model(model_name)

    def get_config_value(self, key: str, default: Any = None) -> Any:
        """Get a value from config with a default fallback."""
        return self.config.get(key, default)
    
    def run_inference_legacy(self, dataset: PatientDataset, output_dir: Optional[str] = None, batch_size: Optional[int] = None):
        """Run inference on the dataset.
        
        Args:
            dataset: Dataset containing patient data
            output_dir: Directory to save results
            batch_size: Batch size for processing
        """
        # Use config values with overrides
        run_config = self.get_config_value("run_config", {})
        output_dir = output_dir or self.get_config_value("output_dir")
        batch_size = batch_size or run_config.get("batch_size", 1)
        single_modality = self.get_config_value("single_modality", None)

        os.makedirs(output_dir, exist_ok=True)
        dataloader = DataLoader(dataset, batch_size=batch_size, collate_fn=json_collate_fn)
        
        for batch in dataloader:
            for i, (patient_data, patient_info) in enumerate(zip(batch["patient_data"], batch["patient_info"])):
                # Run the orchestrator for the current patient data
                final_result = orchestrator(patient_data, self.tokenizer, self.model, self.device, single_modality=single_modality)
                
                # Extract patient information
                filename = patient_info["filename"]
                parts = patient_info["parts"]
                
                if len(parts) >= 3:
                    patno, event_id, diagnosis_val = parts[0], parts[1], parts[2]
                else:
                    patno, event_id, diagnosis_val = "unknown", "unknown", "unknown"
                
                # Build the output filename
                try:
                    diag_numeric = int(float(diagnosis_val))
                except Exception:
                    diag_numeric = "unknown"
                
                short_model_name = self.model_name.split('/')[-1]
                output_filename = f"{patno}_{event_id}_{diag_numeric}_{short_model_name}.json"
                output_filepath = os.path.join(output_dir, output_filename)
                
                with open(output_filepath, "w") as out_f:
                    json.dump(final_result, out_f, indent=4)
                
                print(f"Processed {filename} -> Saved diagnosis result to {output_filepath}")
    
    def fine_tune(self, dataset: PatientDataset, output_dir: Optional[str] = None, 
                 learning_rate: Optional[float] = None, epochs: Optional[int] = None, 
                 batch_size: Optional[int] = None):
        """Fine-tune the model on the dataset.
        
        Args:
            dataset: Dataset containing patient data
            output_dir: Directory to save the fine-tuned model
            learning_rate: Learning rate for optimization
            epochs: Number of training epochs
            batch_size: Batch size for training
        """
        # Use config values with overrides
        run_config = self.get_config_value("run_config", {})
        output_dir = output_dir or self.get_config_value("output_dir")
        learning_rate = learning_rate or run_config.get_config_value("learning_rate", 5e-5)
        epochs = epochs or run_config.get_config_value("epochs", 3)
        batch_size = batch_size or run_config.get_config_value("batch_size", 1)

        print(f"Starting fine-tuning with {len(dataset)} patients, LR={learning_rate}, epochs={epochs}")
        os.makedirs(output_dir, exist_ok=True)
        
        # Configure optimization
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
        # Randomly select 100 cases (or less if dataset is smaller)
        sample_size = min(100, len(dataset))
        indices = random.sample(range(len(dataset)), sample_size)
        subset_dataset = Subset(dataset, indices)
        dataloader = DataLoader(subset_dataset, batch_size=batch_size, collate_fn=json_collate_fn, shuffle=True)
        
        # Set model to training mode
        self.model.train()
        
        # Track training metrics
        best_loss = float('inf')
        
        for epoch in range(epochs):
            print(f"Epoch {epoch+1}/{epochs}")
            epoch_loss = 0.0
            batch_count = 0
            
            for batch in dataloader:
                optimizer.zero_grad()
                
                # Process batch data
                batch_loss = 0
                for i, (patient_data, patient_info) in enumerate(zip(batch["patient_data"], batch["patient_info"])):
                    # Generate prompts and expected outputs from patient data
                    prompt, expected_output = self._prepare_training_example(patient_data)
                    
                    # Tokenize inputs
                    encoding = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                    
                    # Get expected output IDs
                    # target_encoding = self.tokenizer(expected_output, return_tensors="pt").to(self.device)
                    input_ids = encoding.input_ids
                    target_encoding = self.tokenizer(expected_output, return_tensors="pt", 
                                padding="max_length", 
                                max_length=input_ids.shape[1]).to(self.device)
                    target_ids = target_encoding.input_ids
                    
                    # Forward pass
                    outputs = self.model(**encoding, labels=target_ids)
                    loss = outputs.loss
                    
                    # Accumulate batch loss
                    batch_loss += loss.item()
                    
                    # Backward pass for this example
                    loss.backward()
                
                # Average loss across examples in the batch
                batch_loss /= batch_size
                epoch_loss += batch_loss
                batch_count += 1
                
                # Update model parameters
                optimizer.step()
                
                if batch_count % 5 == 0:
                    print(f"  Batch {batch_count}, Loss: {batch_loss:.4f}")
                
                # Clear CUDA cache to avoid OOM
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            # Calculate average loss for the epoch
            avg_epoch_loss = epoch_loss / batch_count
            print(f"Epoch {epoch+1} completed. Average Loss: {avg_epoch_loss:.4f}")
            
            # Save checkpoint if it's the best model so far
            if avg_epoch_loss < best_loss:
                best_loss = avg_epoch_loss
                checkpoint_path = os.path.join(output_dir, f"model_epoch_{epoch+1}")
                self.model.save_pretrained(checkpoint_path)
                self.tokenizer.save_pretrained(checkpoint_path)
                print(f"Saved best model checkpoint to {checkpoint_path}")
        
        # Save final model
        final_model_path = os.path.join(output_dir, "final_model")
        self.model.save_pretrained(final_model_path)
        self.tokenizer.save_pretrained(final_model_path)
        
        # Save training info
        model_info = {
            "base_model": self.model_name,
            "fine_tuning_params": {
                "learning_rate": learning_rate,
                "epochs": epochs,
                "dataset_size": len(dataset),
                "best_loss": best_loss
            }
        }
        
        with open(os.path.join(output_dir, "model_info.json"), "w") as f:
            json.dump(model_info, f, indent=4)
        
        print(f"Fine-tuning completed. Final model saved to {final_model_path}")
        
        # Set model back to evaluation mode
        self.model.eval()


    def _prepare_training_example(self, patient_data):
        """
        Convert patient data into training examples with prompts and expected outputs.
        This method needs to be customized based on your specific data format and training goals.
        
        Args:
            patient_data: Patient data dictionary
            
        Returns:
            tuple: (prompt, expected_output) for training
        """
        # This is placeholder implementation - you need to customize based on your data structure
        
        # Extract relevant information from patient data
        demographics = patient_data.get("Demographic", {})
        genetics     = patient_data.get("Genetics", {})
        imaging      = patient_data.get("Imaging", {})
        clinical     = patient_data.get("Clinical", {})
        cognitive    = patient_data.get("Cognitive", {})
        diagnosis = patient_data.get("Diagnosis", "Unknown diagnosis").get("string", "Unknown")
        
        # Create prompt in the format your model expects
        example = (
            "Example Reasoning:\n"
            "The patient has a low UPSIT score (indicating hyposmia), a MoCA score of 22 (suggesting mild cognitive impairment), and imaging findings that support neurodegeneration. "
            "Although some protective factors are present, the overall findings point towards a Moderate Progressing Parkinsons subtype. "
            "The two most likely diagnoses are Moderate Progressing Parkinsons (with a higher probability) and Slow Progressing Parkinsons. "
            "\n\n"
            "Example Output:\n"
            '{\n'
            '  "explanation": "The patient exhibits hyposmia, mild cognitive impairment, and imaging evidence of neurodegeneration. These findings are most consistent with moderate progression of Parkinson\'s disease.",\n'
            '  "diagnosis": "Moderate Progressing Parkinsons",\n'
            '}\n\n'
        )
        prompt = f"""Patient Demographics:
            {demographics}
            Patient genetics:
            {genetics}
            Patient imaging:
            {imaging}
            Patient clinical data:
            {clinical}
            Patient cognitive data:
            {cognitive}
            Carefully anaylyse the patient's data and based on this information, provide a diagnosis and explanation.
            Ensure your final response is strictly valid JSON format.
            See the example below for the expected analysis and output format.
            {example}            
            """
                
        # Expected output would typically be the diagnosis and explanation
        # expected_output = f"""Diagnosis: {diagnosis}
        # Explanation: This patient's symptoms and history indicate {diagnosis} because..."""
        expected_output = f"""{{"explanation": This patient\'s symptoms and history indicate {diagnosis} because...
                                "diagnosis": "{diagnosis}",\n'
                                }}
            """

        return prompt, expected_output

    def evaluate_inference(self, dataset: PatientDataset, output_dir: Optional[str] = None):
        """Evaluate the in-context learning model on the dataset.
        
        Args:
            dataset: Dataset containing patient data
            output_dir: Directory to save results
            batch_size: Batch size for processing
        """
        # Use config values with overrides
        run_config = self.get_config_value("eval_config", {})
        output_dir = output_dir or self.get_config_value("output_dir")
        batch_size = run_config.get("batch_size", 1)
        training_mode = self.get_config_value("mode", {})
        single_modality = self.get_config_value("single_modality", None)
        template_name = self.get_config_value("prompt_template_name", "all_modalities_standard.txt")
        checkpoint_path = self.get_config_value("checkpoint_path", output_dir)
        context = None
        os.makedirs(output_dir, exist_ok=True)


        _, _, test_indices = dataset.get_data_splits()
        dataset.set_inference_mode(True)
        test_dataset = Subset(dataset, test_indices)
        print(f"Evaluating on {len(test_dataset)} patients")
        dataloader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=json_collate_fn_inference)

        if training_mode == "rl":
            print(f"Starting evaluation of Reinforcement Learning")
            # Load pretrained weights
            # checkpoint_path = os.path.join(output_dir, "final_model")
            # checkpoint_path = output_dir
            if os.path.exists(checkpoint_path):
                # Maybe not computationally efficient, double GPU peak when loading? It runs though
                self.tokenizer = self.tokenizer.from_pretrained(checkpoint_path)
                self.model = self.model.from_pretrained(checkpoint_path, device_map="auto")
                print(f"Loaded model from checkpoint: {checkpoint_path}")
            else:
                raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        else:
            print("No context or checkpoint file found. Base model (NOT Finetuned) will be used for inference.")
        
        for batch in dataloader:
            for i, (patient_data, patient_info) in enumerate(zip(batch["patient_data"], batch["patient_info"])):
                # If RAG flag is set, retrieve top cases for RAG for the current patient
                self.rag_flag = True # Debugging flag to indicate RAG mode TODO: remove this for final version
                if self.rag_flag:
                    fns, idxs = dataset.get_topk_similar(fname=patient_info['filename'], k=5)
                    idx_list = idxs.flatten().tolist()
                    top_cases_rag = dataset[idx_list]

                # Run the orchestrator for the current patient data
                final_result = orchestrator(patient_data, self.tokenizer, self.model, self.device, context, single_modality=single_modality, template_name=template_name, top_cases_rag=top_cases_rag)
                
                # Extract patient information
                filename = patient_info["filename"]
                parts = patient_info["parts"]
                
                if len(parts) >= 3:
                    patno, event_id, diagnosis_val = parts[0], parts[1], parts[2]
                else:
                    patno, event_id, diagnosis_val = "unknown", "unknown", "unknown"
                
                # Build the output filename
                try:
                    diag_numeric = int(float(diagnosis_val))
                except Exception:
                    diag_numeric = "unknown"
                
                short_model_name = self.model_name.split('/')[-1]
                output_filename = f"{patno}_{event_id}_{diag_numeric}_{short_model_name}.json"
                output_filepath = os.path.join(output_dir, output_filename)
                
                with open(output_filepath, "w") as out_f:
                    json.dump(final_result, out_f, indent=4)
                
                print(f"Processed {filename} -> Saved diagnosis result to {output_filepath}")
        print(f"Evaluation completed. Results saved to {output_dir}")


    def run_rl(self, dataset: PatientDataset, output_dir: Optional[str] = None, config: Optional[Dict[str, Any]] = None) -> None:
        """
        Fine-tune the current LLM with GRPO (DeepSeek-R1-Zero style RL).

        Parameters
        ----------
        dataset : PatientDataset
            Must yield dicts with `"prompt"` and `"ground_truth"` keys OR contain
            enough info so a prompt can be built (see `_build_hf_dataset`).
        output_dir : str
            Where to write checkpoints and the final model.
        config : Dict[str,Any]
            User-tunable hyper-parameters.  Supported keys (all optional):

            batch_size          (int)   per-GPU batch size          - default 4
            learning_rate       (float) AdamW LR                    – default 1e-6
            num_epochs          (int)   training epochs             – default 3
            logging_steps       (int)   how often to log            – default 10
            max_prompt_length   (int)   truncate/pad prompt tokens  – default 512
            max_completion_len  (int)   max tokens the model may generate
            num_generations     (int)   completions per prompt (G)  – default 8
            reward_weights      (list)  e.g. [0.8,0.2] → acc & format
            prompt_template     (str)   f-string if you need to build prompts
            label_key           (str)   where the ground-truth lives in each
                                        PatientDataset item.
        """
        print_gpu_mem()
        # Merge configs with priority: method param > class config > default values
        rl_config = config or {}
        output_dir = output_dir or self.get_config_value("output_dir")
        
        # Get RL-specific config
        rl_config = self.get_config_value("run_config", {})
        
        os.makedirs(output_dir, exist_ok=True)

        # 1) ── Wrap your PatientDataset into a lightweight 🤗 Dataset ─────────
        hf_ds = self._build_hf_dataset(dataset, rl_config)

        # 2) ── Compose the reward function list in DeepSeek-style order ──────
        reward_funcs = [
            #  accuracy first …
            partial(accuracy_reward_func, ground_truth=hf_ds["ground_truth"]),
            #  … then format reward
            format_reward_func,
        ]

        # 3) ── GRPO hyper-parameters (can all be tweaked via *config*) ───────
        grpo_args = GRPOConfig(
            output_dir             = output_dir,
            per_device_train_batch_size = rl_config.get("batch_size", 4),
            learning_rate          = rl_config.get("learning_rate", 1e-6),
            num_train_epochs       = rl_config.get("epochs", 3),
            logging_steps          = rl_config.get("logging_steps", 10),
            max_prompt_length      = rl_config.get("max_prompt_length", 512),
            max_completion_length  = rl_config.get("max_completion_len", 128),
            num_generations        = rl_config.get("num_generations", 4),
            reward_weights         = rl_config.get("reward_weights", [0.8, 0.2]),
            # You can expose any other GRPOConfig field the same way
        )

        acc_reward = partial(
            accuracy_reward_func,
            ground_truth=hf_ds["ground_truth"]          # whatever object you pass here
        )
        update_wrapper(acc_reward, accuracy_reward_func)

        reward_funcs = [
            acc_reward,            # accuracy first
            format_reward_func,    # format second
        ]

        # 4) ── Initialise & run the trainer ----------------------------------
        trainer = GRPOTrainer(
            model         = self.model,          # uses the policy you already loaded
            processing_class = self.tokenizer,
            args          = grpo_args,
            train_dataset = hf_ds,
            reward_funcs  = reward_funcs,
        )

        trainer.train()
        trainer.save_model(output_dir)            # final checkpoint
        self.tokenizer.save_pretrained(output_dir)
        print(f"GRPO fine-tuning complete – model saved to {output_dir}")

    def _build_hf_dataset(self, patient_ds: "PatientDataset", cfg: Dict[str, Any]) -> HFDataset:
        """
        Convert PatientDataset → 🤗 Dataset with the two mandatory columns
        expected by GRPOTrainer:  `prompt`  and  `ground_truth`.

        Parameters
        ----------
        patient_ds : PatientDataset
            The dataset you created from the JSON files.
        cfg : Dict[str,Any]
            Optional knobs (all have sensible defaults):
            ───────────────────────────────────────────────────────────────
            prompt_template               f-string used to build the prompt.
                                        Must contain "{record}" placeholder.
            label_type                    "numeric" | "string"
                                        → 0/1/2/3   or "Healthy Control", …
            include_diagnosis_in_prompt   bool – keep diagnosis field inside
                                        the record text (default: False).
            inference_key                 key name used when `inference_mode`
                                        wraps records (default: "patient_data").
        """
        # ---------- config ----------------------------------------------- #
        tmpl      = cfg.get(
            "prompt_template",
            "You are a medical expert specializing in Parkinson's disease diagnosis. Analyze the following patient data from multiple modalities and provide a comprehensive diagnosis.\n**Patient Data:**\n{record}\n### Diagnosis based on the analysis must be chosen from on these options [Healthy control, Slow Progressing Parkinsons, Moderate Progressing Parkinsons, Fast Progressing Parkinsons]. Make sure to write the diagnosis, and only the diagnosis in between the tags <answer>...<answer>"
        )
        label_ty  = cfg.get("label_type", "string")  # or "string"
        keep_diag = cfg.get("include_diagnosis_in_prompt", False)
        inf_key   = cfg.get("inference_key", "patient_data")

        # ---------- build lists ------------------------------------------ #
        prompts, ground_truth = [], []

        for item in patient_ds:                           # respects dataset’s __getitem__
            # In inference_mode we get {"patient_data": …, "patient_info": …}
            data = item[inf_key] if (inf_key in item) else item

            # ── 1. choose label ----------------------------------------- #
            diag = data["Diagnosis"]
            if label_ty == "string":
                ground_truth.append(diag["string"])
            else:                   # default: numeric, still cast to str for tokenizer
                ground_truth.append(str(diag["numeric"]))

            # ── 2. build record text ------------------------------------ #
            if not keep_diag:                       # drop diagnosis to avoid leakage
                data_to_encode = {k: v for k, v in data.items() if k != "Diagnosis"}
            else:
                data_to_encode = data

            record_text = json.dumps(
                data_to_encode,
                ensure_ascii=False,
                sort_keys=True,   # keeps the JSON deterministic
                indent=None
            )
            prompts.append(tmpl.format(record=record_text))

        # ---------- return HF dataset ------------------------------------ #
        return HFDataset.from_dict(
            {
                "prompt": prompts,
                "ground_truth": ground_truth,
            }
        )
    

from experts import call_ontogpt, call_mri_report_gen
import json
import torch
from pathlib import Path
import re
from typing import Dict, Any, Optional, Tuple

class PromptManager:
    """Manages prompt templates and builds prompts based on conditions."""
    
    def __init__(self, prompt_templates_dir: str = "data/prompts"):
        self.templates_dir = Path(prompt_templates_dir)
        self.templates_cache = {}
    
    def get_template_name(self, single_modality: Optional[str] = None, 
                         prompt_version: str = "standard", 
                         has_previous_context: bool = False) -> str:
        """Generate template filename based on conditions."""
        parts = []
        
        if single_modality:
            parts.append(f"{single_modality}_only")
        else:
            parts.append("all_modalities")
        
        parts.append(prompt_version)
        
        if has_previous_context:
            parts.append("with_context")
        
        return "_".join(parts) + ".txt"
    
    def load_template(self, template_name: str) -> str:
        """Load prompt template from file with caching."""
        if template_name not in self.templates_cache:
            template_path = self.templates_dir / template_name
            try:
                with open(template_path, 'r') as f:
                    self.templates_cache[template_name] = f.read()
            except FileNotFoundError:
                # Fallback to default template
                default_path = self.templates_dir / "all_modalities_standard.txt"
                with open(default_path, 'r') as f:
                    self.templates_cache[template_name] = f.read()
        
        return self.templates_cache[template_name]
    
    def build_prompt(self, patient_data: Dict[str, Any], 
                    template_name: Optional[str] = None,
                    single_modality: Optional[str] = None,
                    prompt_version: str = "standard",
                    previous_context: Optional[str] = None,
                    top_cases_rag: Optional[str] = None) -> str:
        """Build complete prompt from template and patient data."""
        
        # If template_name is not provided, determine it based on conditions
        if template_name is None:
            template_name = self.get_template_name(
                single_modality=single_modality,
                prompt_version=prompt_version,
                has_previous_context=bool(previous_context)
            )
        
        template = self.load_template(template_name)
        
        # Prepare template variables
        variables = {
            "patient_data": json.dumps(patient_data, indent=2),
            "previous_context": previous_context or "",
            "top_cases_rag": top_cases_rag or "",
        }
        
        # Fill template (simple string replacement for now)
        prompt = template
        for key, value in variables.items():
            prompt = prompt.replace(f"{{{key}}}", str(value))
        
        return prompt

class LLMRunner:
    """Handles LLM inference and response generation."""
    
    def __init__(self, tokenizer, model, device: str = "cuda:0"):
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
    
    def generate_response(self, prompt: str, max_new_tokens: int = 12288, 
                         temperature: float = 0.1, max_retries: int = 3) -> Tuple[str, bool]:
        """Generate response from LLM with retry logic."""
        
        # Build conversation using the chat template (required for Qwen3 in transformers 5.x).
        # enable_thinking=False skips the <think> chain-of-thought prefix so the
        # model goes straight to the answer in non-thinking mode.
        messages = [{"role": "user", "content": prompt}]
        try:
            conversation_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            # Older tokenizers don't support enable_thinking; fall back gracefully.
            conversation_prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        input_ids = self.tokenizer.encode(conversation_prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        
        for attempt in range(1, max_retries + 1):
            try:
                with torch.no_grad():
                    outputs = self.model.generate(
                        input_ids,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                
                # Decode only the newly generated tokens (not the prompt),
                # keeping special tokens so <think>/<answer> tags are preserved.
                new_tokens = outputs[0][input_ids.shape[1]:]
                generated_text = self.tokenizer.decode(new_tokens, skip_special_tokens=False)
                print(f"DEBUG raw completion (first 300 chars): {repr(generated_text[:300])}")

                # Extract assistant response
                assistant_response = self.extract_reasoning_and_answer(generated_text)
                
                print(f"Attempt {attempt}: Generated response successfully.")
                return assistant_response, True
                
            except Exception as e:
                print(f"Attempt {attempt}: Error generating response: {e}")
                if attempt == max_retries:
                    return "", False
        
        return "", False
    
    def extract_reasoning_and_answer(self, text: str) -> Dict[str, Optional[str]]:
        """
        Extracts the assistant's reasoning (everything after "\nAssistant:" up to "</think>")
        and the final diagnosis (inside <answer>...</answer>).

        Returns a dict:
        {
            "analysis": <reasoning or None>,
            "diagnosis": <answer or None>
        }
        """
        # Try the primary format: <think>...</think>...<answer>...</answer>
        pattern = re.compile(
            r'<think>\s*(?P<reasoning>.*?)\s*</think>.*?'
            r'<answer>\s*(?P<answer>.*?)\s*</answer>',
            re.DOTALL
        )
        m = pattern.search(text)
        if not m:
            # Fallback: model outputs <answer>diag</answer> then reasoning text
            m2 = re.search(r'<answer>\s*(?P<answer>.*?)\s*</answer>\s*(?P<reasoning>.*)', text, re.DOTALL)
            if m2:
                return json.dumps({
                    "analysis": m2.group('reasoning').strip(),
                    "diagnosis": m2.group('answer').strip()
                }, ensure_ascii=False)
            print(f"DEBUG: regex did not match. Full text: {repr(text[:500])}")
            return json.dumps({"analysis": None, "diagnosis": None})

        reasoning = m.group('reasoning').strip()
        answer = m.group('answer').strip()

        answer_json = json.dumps({
            "analysis": reasoning,
            "diagnosis": answer
        }, ensure_ascii=False)

        return answer_json

    def extract_json_from_response(self, text: str) -> Dict[str, Any]:
        """
        Extract the first valid JSON object found between ```json ... ``` fences.
        - Scans for every ```json marker
        - For each, finds the matching {…} block by brace counting
        - Attempts json.loads; returns the first that succeeds
        Raises ValueError if no valid JSON is found.
        """
        marker = r'```json\n'
        matches = [m.start() for m in re.finditer(marker, text)]
        if not matches:
            raise ValueError("No ```json``` markers found in response.")

        for start_marker_idx in matches:
            # find the first '{' after this marker
            brace_start = text.find('{', start_marker_idx)
            if brace_start == -1:
                continue

            # walk forward to find the matching closing brace
            brace_count = 0
            for idx in range(brace_start, len(text)):
                if text[idx] == '{':
                    brace_count += 1
                elif text[idx] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        brace_end = idx + 1
                        break
            else:
                # no matching closing brace for this marker
                continue

            candidate = text[brace_start:brace_end]
            try:
                # return json.loads(candidate)
                if json.loads(candidate):
                    return candidate
            except json.JSONDecodeError:
                # skip invalid JSON (e.g. schema placeholders like 0.X)
                continue

        raise ValueError("No valid JSON block could be parsed from any ```json``` fence.")


    def _extract_assistant_response(self, generated_text: str) -> str:
        """Extract the assistant's response from generated text."""
        # Find the last JSON-like structure
        last_brace_start = generated_text.rfind("{", 0, generated_text.rfind("{"))
        if last_brace_start == -1:
            return generated_text.split("Assistant:")[-1].strip()
        
        assistant_response = generated_text[last_brace_start:].strip()
        
        # Try to find the end of JSON
        brace_end = assistant_response.rfind("\n}") + 2
        if brace_end > 1:
            assistant_response = assistant_response[:brace_end]
        
        return assistant_response

class ResponseExtractor:
    """Extracts and validates diagnosis information from LLM responses."""
    
    @staticmethod
    def extract_diagnosis(raw_response: str) -> Dict[str, Any]:
        """Extract and validate diagnosis from raw LLM response."""
        
        # Try to parse as JSON first
        try:
            diagnosis_result = json.loads(raw_response)
            
            # Validate required fields
            if ResponseExtractor._validate_diagnosis_format(diagnosis_result):
                return diagnosis_result
            else:
                return ResponseExtractor._create_error_response(
                    "Invalid diagnosis format in JSON response"
                )
                
        except json.JSONDecodeError as e:
            print(f"JSON decode error: {e}")
            print(f"Raw response: {raw_response}")
            
            # Try alternative extraction methods
            extracted = ResponseExtractor._extract_with_regex(raw_response)
            if extracted:
                return extracted
            
            return ResponseExtractor._create_error_response(
                f"Failed to parse JSON: {e}"
            )
    
    @staticmethod
    def _validate_diagnosis_format(diagnosis: Dict[str, Any]) -> bool:
        """Validate that diagnosis has required fields."""
        required_fields = ["analysis", "diagnosis"]
        return all(field in diagnosis for field in required_fields)
    
    @staticmethod
    def _extract_with_regex(text: str) -> Optional[Dict[str, Any]]:
        """Try to extract diagnosis using regex patterns."""
        # Implementation for backup extraction methods
        # This could include pattern matching for specific formats
        return None
    
    @staticmethod
    def _create_error_response(error_message: str) -> Dict[str, Any]:
        """Create standardized error response."""
        return {
            "analysis": f"Error: {error_message}",
            "diagnosis": {"Parkinsons": None, "Healthy control": None}
        }

# Refactored integrate_results function
def integrate_results(demographics, cognitive, omics_response, imaging_response, 
                     tokenizer, model, device="cuda:0", max_retries=3, 
                     previous_context=None, single_modality=None, 
                     prompt_version="standard", template_name=None,
                     top_cases_rag=None):
    """
    Refactored integration function using modular components.
    """
    
    # Initialize components
    prompt_manager = PromptManager()
    llm_runner = LLMRunner(tokenizer, model, device)
    response_extractor = ResponseExtractor()
    
    # Prepare patient data
    patient_data = {
        "Demographics": demographics,
        "Cognitive": cognitive,
        "Omics Analysis": omics_response,
        "Imaging Analysis": imaging_response
    }
    
    # Build prompt
    prompt = prompt_manager.build_prompt(
        patient_data=patient_data,
        template_name=template_name,
        single_modality=single_modality,
        prompt_version=prompt_version,
        previous_context=previous_context,
        top_cases_rag=top_cases_rag,
    )
    
    # Generate response
    raw_response, success = llm_runner.generate_response(
        prompt=prompt,
        max_retries=max_retries
    )
    
    if not success:
        return response_extractor._create_error_response(
            "Failed to generate response after multiple attempts"
        )
    
    # Extract and validate diagnosis
    return response_extractor.extract_diagnosis(raw_response)

def orchestrator(patient_json, tokenizer, model, device="cuda:0", previous_context=None, single_modality=None, template_name=None, top_cases_rag=None):
    """
    Main orchestrator function:
      1. Extracts relevant data subsets.
      2. Calls specialized tools (OntoGPT and MRIReportGen).
      3. Integrates the outputs via an LLM to provide the final diagnosis.
    
    Returns the final diagnosis and reasoning strictly in JSON format.
    """
    # Extract patient data segments
    demographics = patient_json.get("Demographic", {})
    genetics     = patient_json.get("Genetics", {})
    imaging      = patient_json.get("Imaging", {})
    clinical     = patient_json.get("Clinical", {})
    cognitive    = patient_json.get("Cognitive", {})

    # If single modality is specified, filter out other modalities
    if single_modality:
        if single_modality == "clinical":
            genetics = {}
            imaging = {}
            cognitive = {}
        elif single_modality == "imaging":
            demographics = {}
            genetics = {}
            clinical = {}
            cognitive = {}
        elif single_modality == "genomics":
            demographics = {}
            imaging = {}
            # clinical = {}
            cognitive = {}
        elif single_modality == "cognitive":
            demographics = {}
            genetics = {}
            imaging = {}
            clinical = {}

    omics_response, imaging_response = {}, {}

    # Step 3: Call OntoGPT for omics analysis using Genetics and Clinical data - when doing all modalities or genomics only
    if single_modality is None or single_modality == "genomics" or single_modality == "clinical":
        # omics_response = call_ontogpt(genetics, clinical)
        omics_response = clinical
    
    # Step 4: Call MRIReportGen for imaging analysis
    if single_modality is None or single_modality == "imaging":
        imaging_response = call_mri_report_gen(imaging)
        imaging_response = imaging # Dummy response for simulation TODO: Replace with MRIReportGen call
    
    # Step 5: Integrate results from omics, imaging, demographics, and cognitive data
    integrated_output = integrate_results(demographics, cognitive, omics_response, imaging_response, tokenizer, model, device, max_retries=3, previous_context=previous_context, template_name=template_name, top_cases_rag=top_cases_rag, single_modality=single_modality)
    
    # Step 6: Return the final integrated output (diagnosis and reasoning) in JSON
    return integrated_output

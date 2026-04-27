import json, subprocess, tempfile, os
def call_ontogpt(genetics_data, clinical_data, max_retries=3):
    """
    Sends Genetics and Clinical data to the specialized Omics tool (OntoGPT)
    for detailed interpretation.
    """
    
    # Construct the prompt for OntoGPT
    prompt = (
        "You are OntoGPT, an expert in omics and clinical data interpretation."
        "Please analyze the following data and provide your analysis strictly in JSON format:\n"
        f"Genetics: {json.dumps(genetics_data)}\nClinical: {json.dumps(clinical_data)}"
    )
    
    # Create a temporary file to hold the prompt.
    tmp_filename = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".txt") as tmp_file:
            tmp_file.write(prompt)
            tmp_filename = tmp_file.name

        # Prepare the command string with the temporary file.
        # Using 'conda run' to ensure the command runs in the 'ontogpt' environment.
        cmd_template = "conda run -n ontogpt ontogpt complete -i {} --model ollama/deepseek-r1"

        for attempt in range(1, max_retries + 1):
            cmd = cmd_template.format(tmp_filename)
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    shell=True,
                    check=True
                )
                response_text = result.stdout.strip()
            except subprocess.CalledProcessError as e:
                print(f"Attempt {attempt}: Error calling OntoGPT: {e}")
                response_text = None

            if response_text:
                try:
                    parsed_response = json.loads(response_text)
                    return parsed_response
                except json.JSONDecodeError:
                    print(f"Attempt {attempt}: Received response is not valid JSON:\n{response_text}")
                    if attempt == max_retries:
                        print(f"Reached maximum attempts. Returning the raw response.")
                        return response_text
            else:
                print(f"Attempt {attempt}: No response received from OntoGPT.")
        return {"error": f"Failed to get valid JSON response from OntoGPT after {max_retries} attempts"}
    finally:
        # Ensure that the temporary file is removed.
        if tmp_filename and os.path.exists(tmp_filename):
            os.remove(tmp_filename)

def call_mri_report_gen(imaging_data):
    """
    Sends Imaging data (e.g., an MRI file path or pre-processed features) to the 
    specialized imaging tool (MRIReportGen) for analysis.
    """
    # Construct the prompt for MRIReportGen
    # prompt = (
    #     "You are MRIReportGen, a tool specialized in MRI imaging analysis. "
    #     "Please analyze the following imaging data and provide your analysis strictly in JSON format:\n"
    #     f"{json.dumps(imaging_data)}"
    # )
    
    # In a real implementation, you might call the API here:
    # response = openai.ChatCompletion.create(
    #     model="gpt-4-imaging",
    #     messages=[{"role": "user", "content": prompt}],
    #     temperature=0.2,
    # )
    # response_text = response['choices'][0]['message']['content']
    
    # For simulation, we return a dummy response:
    # response_text = '{"imaging_analysis": "MRI shows mild atrophy with no acute lesions."}'
    # return json.loads(response_text)
    return imaging_data
import ollama

# This example demonstrates running an AI model locally using Ollama.
# It assumes Ollama is installed and running on your system.
# You might need to install the 'ollama' Python library: pip install ollama

def run_local_ollama_model():
    # Define the model to use. 'llama2' is a common choice.
    # You can change this to any model you've pulled or want to pull, e.g., "mistral", "phi3".
    model_name = "llama2"

    print(f"Attempting to use local Ollama model: {model_name}")

    try:
        # Check if the model exists locally. If not, pull it.
        # This step directly addresses the article's theme of local model management and reducing API dependency.
        print(f"Checking if model '{model_name}' is available locally...")
        models = ollama.list()['models']
        model_found = any(m['name'].startswith(model_name) for m in models)

        if not model_found:
            print(f"Model '{model_name}' not found locally. Pulling it now...")
            # The `ollama.pull` function streams the download progress.
            # For a simple example, we'll just call it and assume it completes.
            # In a real application, you might want to show detailed progress.
            for chunk in ollama.pull(model_name, stream=True):
                if 'status' in chunk:
                    print(f"  Status: {chunk['status']}", end='\r')
            print(f"\nModel '{model_name}' pulled successfully.")
        else:
            print(f"Model '{model_name}' is already available locally.")

        # Define a simple prompt to send to the AI model
        prompt = "Why is the sky blue? Answer in one short sentence."

        print(f"\nSending prompt to {model_name}: '{prompt}'")

        # Send the prompt to the local Ollama model and get a response.
        # This is the core demonstration of running an AI model locally without external APIs.
        response = ollama.generate(model=model_name, prompt=prompt)

        # Print the model's response
        print("\n--- Model Response ---")
        print(response['response'].strip())
        print("----------------------")

    except ollama.ResponseError as e:
        print(f"Error communicating with Ollama: {e}")
        print("Please ensure the Ollama server is running. You can usually start it by running 'ollama serve' in your terminal.")
        print(f"Also ensure model '{model_name}' is available or can be pulled.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        print("Make sure you have installed the 'ollama' Python library: pip install ollama")

if __name__ == "__main__":
    run_local_ollama_model()

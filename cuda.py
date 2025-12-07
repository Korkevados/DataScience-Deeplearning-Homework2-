import torch

def check_gpu_detection():
    """
    Checks if PyTorch is detecting a CUDA-enabled GPU and prints device details.
    """
    
    # 1. Check if PyTorch was installed with CUDA support and if a GPU is available
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available (GPU detected): {cuda_available}")

    if cuda_available:
        try:
            # 2. Check how many GPU devices PyTorch sees
            device_count = torch.cuda.device_count()
            print(f"Number of available GPU devices: {device_count}")
            
            # 3. Print the name of the primary GPU (index 0)
            current_device = torch.cuda.get_device_name(0)
            print(f"GPU Name: {current_device}")
            
            # 4. Confirm the current device where operations will run
            print(f"Current device set to: {torch.device('cuda:0')}")

        except RuntimeError as e:
            # Catch errors that might occur even if is_available() is True, 
            # but there's an initialization issue (less common)
            print(f"Runtime Error during device retrieval: {e}")
            print("The GPU might be detected, but PyTorch cannot initialize it properly.")
    else:
        print("PyTorch does NOT detect a GPU. Please verify your CUDA toolkit and PyTorch installation.")

if __name__ == "__main__":
    check_gpu_detection()
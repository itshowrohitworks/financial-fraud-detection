# Check PyTorch installation and GPU availability:

import torch


def main():
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA version used by PyTorch:", torch.version.cuda)
        print("GPU count:", torch.cuda.device_count())

        x = torch.randn(1000, 1000, device="cuda")
        y = torch.randn(1000, 1000, device="cuda")
        z = x @ y

        print("GPU matrix multiplication successful:", z.shape)
    else:
        print("Running on CPU.")
        print("We can still train our small neural network on CPU.")


if __name__ == "__main__":
    main()
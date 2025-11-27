import sys
import torch
import transformers
import datasets

print("✅ Python version:", sys.version)
print("✅ PyTorch version:", torch.__version__)
print("✅ Transformers version:", transformers.__version__)
print("✅ Datasets version:", datasets.__version__)
print("✅ CUDA available:", torch.cuda.is_available())
print("✅ Device:", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
print("✅ MPS (Apple Silicon) available:", hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())

if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print("✅ Using Apple Silicon GPU (MPS)")
else:
    print("ℹ️ Using CPU")

# Test basic tensor operations
x = torch.tensor([1, 2, 3])
print("✅ Basic tensor operations work:", x * 2)
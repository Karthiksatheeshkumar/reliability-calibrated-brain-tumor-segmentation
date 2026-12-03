
import torch
import torch.nn as nn

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

device = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(device))
print(
    "Total GPU memory:",
    round(
        torch.cuda.get_device_properties(device).total_memory
        / (1024 ** 3), 2
    ),
    "GB"
)

# Create a small 3D MRI-like input tensor
# Format: batch, channels, depth, height, width
x = torch.randn(1, 4, 32, 32, 32, device=device)

# Test a 3D convolution
conv = nn.Conv3d(
    in_channels=4,
    out_channels=16,
    kernel_size=3,
    padding=1
).to(device)

output = conv(x)

print("\nGPU computation test:")
print("Input shape:", tuple(x.shape))
print("Output shape:", tuple(output.shape))
print("Output device:", output.device)

# Test backward propagation
loss = output.mean()
loss.backward()

print("Backward propagation: successful")

torch.cuda.synchronize()
print("\nRTX 3090 GPU test PASSED!")

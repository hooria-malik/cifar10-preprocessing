import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from torchvision.transforms import functional as F
import torch.nn.functional as nnf
from matplotlib.backends.backend_pdf import PdfPages

# Load CIFAR-10 Dataset
dataset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True
)

# Selecting 2 images
img1, _ = dataset[0]
img2, _ = dataset[1]
images = [img1, img2]


# Define Transformations
resize = transforms.Resize((64, 64))
grayscale = transforms.Grayscale(num_output_channels=1)
rotate = transforms.RandomRotation(30)
flip = transforms.RandomHorizontalFlip(p=1.0)
to_tensor = transforms.ToTensor()
normalize = transforms.Normalize(mean=[0.5], std=[0.5])

# Custom Sharpen Filter
sharpen_kernel = torch.tensor(
    [[0, -1, 0],
     [-1, 5, -1],
     [0, -1, 0]],
    dtype=torch.float32
).unsqueeze(0).unsqueeze(0)

def sharpen(img):
    # img shape: [3, H, W]
    channels = []
    for c in range(img.shape[0]):
        single_channel = img[c].unsqueeze(0).unsqueeze(0)
        filtered = nnf.conv2d(single_channel, sharpen_kernel, padding=1)
        channels.append(filtered.squeeze(0))
    return torch.cat(channels, dim=0)

# Preprocessing Steps
steps = [
    ("Original", lambda x: x),
    ("Resized", resize),
    ("Grayscale", grayscale),
    ("Rotated", rotate),
    ("Flipped", flip),
    ("Tensor + Normalized", lambda x: normalize(to_tensor(x))),
    ("Sharpened (Bonus)", sharpen)
]

fig, axes = plt.subplots(len(steps), 2, figsize=(6, 18))
final_images = []

for i, (name, transform) in enumerate(steps):
    outputs = []
    for j, img in enumerate(images):

        if name == "Original":
            out = img
        elif name == "Sharpened (Bonus)":
            out = transform(final_images[j])
        else:
            out = transform(img)

        if isinstance(out, torch.Tensor):
            display_img = out.permute(1, 2, 0).numpy()
            print(f"{name} Image {j+1} | Shape: {out.shape} | Range: ({out.min():.2f}, {out.max():.2f})")
        else:
            display_img = np.array(out)
            print(f"{name} Image {j+1} | Shape: {display_img.shape} | Range: ({display_img.min()}, {display_img.max()})")

        axes[i, j].imshow(display_img, cmap='gray')
        axes[i, j].set_title(f"{name} - Image {j+1}")
        axes[i, j].axis('off')

        if name == "Tensor + Normalized":
            outputs.append(out)

    if name == "Tensor + Normalized":
        final_images = outputs

# saving to PDF
pdf_name = "image_preprocessing_pipeline.pdf"
with PdfPages(pdf_name) as pdf:
    pdf.savefig(fig)

plt.close()
print("\n✅ PDF generated successfully:", pdf_name)

# Final Tensor Output
final_tensor = torch.stack(final_images)
print("\nFinal Tensor Shape:", final_tensor.shape)

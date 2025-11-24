import numpy as np
import torch
from pytorch_fid.fid_score import calculate_fid_given_paths
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision.models import inception_v3, Inception_V3_Weights
import argparse
from tqdm import tqdm
import os
from PIL import Image

# =============================================================================
# [PERBAIKAN] Pindahkan class ImagePathDataset ke level atas (global)
# agar bisa di-"pickle" oleh multiprocessing di Windows.
# =============================================================================
class ImagePathDataset(torch.utils.data.Dataset):
    def __init__(self, files, transform=None):
        self.files = files
        self.transform = transform
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, i):
        path = self.files[i]
        try:
            img = Image.open(path).convert('RGB')
            if self.transform is not None:
                img = self.transform(img)
            return img
        except Exception as e:
            print(f"Error loading image {path}: {e}")
            # Return a dummy tensor of the correct size if an image fails to load
            return torch.zeros((3, 299, 299))


def calculate_inception_score(image_paths, cuda=True, batch_size=32, resize=True, splits=10):
    """Menghitung Inception Score dari gambar yang dihasilkan."""
    N = len(image_paths)
    device = torch.device("cuda" if cuda and torch.cuda.is_available() else "cpu")

    inception_model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False).to(device)
    inception_model.eval()

    transform_list = [transforms.ToTensor()]
    if resize:
        transform_list.insert(0, transforms.Resize((299, 299)))
    transform_list.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    transform = transforms.Compose(transform_list)

    # Gunakan class yang sudah didefinisikan di atas
    dataset = ImagePathDataset(image_paths, transform=transform)
    # Set num_workers ke 0 untuk Windows jika masih bermasalah, tapi seharusnya sudah teratasi
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=4, pin_memory=True)

    preds = []
    for batch in tqdm(dataloader, desc="Calculating Inception Score"):
        batch = batch.to(device)
        with torch.no_grad():
            logits = inception_model(batch)
            if isinstance(logits, tuple):
                logits = logits[0]
            preds.append(torch.nn.functional.softmax(logits, dim=1).cpu().numpy())

    preds = np.concatenate(preds, 0)
    
    scores = []
    for i in range(splits):
        part = preds[(i * N // splits):((i + 1) * N // splits), :]
        kl = part * (np.log(part) - np.log(np.expand_dims(np.mean(part, 0), 0)))
        kl = np.mean(np.sum(kl, 1))
        scores.append(np.exp(kl))

    return np.mean(scores), np.std(scores)


def main(real_path, fake_path, batch_size):
    """Fungsi utama untuk menghitung FID dan IS."""
    if not torch.cuda.is_available():
        return "CUDA not available. Cannot calculate FID/IS."
    
    device = torch.device("cuda")

    fake_files = [os.path.join(fake_path, f) for f in os.listdir(fake_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not fake_files:
        raise ValueError(f"No fake images found in {fake_path}")

    # --- HITUNG FID ---
    try:
        fid_value = calculate_fid_given_paths(
            [real_path, fake_path],
            batch_size,
            device,
            dims=2048,
            num_workers=4
        )
    except Exception as e:
        print(f"Error calculating FID: {e}")
        fid_value = float('nan')

    # --- HITUNG INCEPTION SCORE ---
    try:
        is_mean, is_std = calculate_inception_score(fake_files, cuda=True, batch_size=batch_size)
    except Exception as e:
        print(f"Error calculating Inception Score: {e}")
        is_mean, is_std = float('nan'), float('nan')

    # Mengembalikan string hasil, bahkan jika salah satu gagal
    return f"FID: {fid_value:.2f}, IS: {is_mean:.2f} +/- {is_std:.2f}"


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Calculate FID and Inception Score.')
    parser.add_argument('--real', type=str, required=True, help='Path to real images directory.')
    parser.add_argument('--fake', type=str, required=True, help='Path to fake images directory.')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for calculation.')
    
    args = parser.parse_args()
    
    try:
        result = main(args.real, args.fake, args.batch_size)
        print(result)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
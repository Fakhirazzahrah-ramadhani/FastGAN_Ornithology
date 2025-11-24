# train_final.py (Versi Fokus Training dengan CSV Logging)

import os
import sys
import argparse
import random
import time
from datetime import datetime
import warnings
import csv

import torch
from torch import nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision import utils as vutils
from tqdm import tqdm
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

# --- Import dari subfolder FastGAN ---
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    fastgan_dir = os.path.join(script_dir, 'FastGAN')
    if fastgan_dir not in sys.path:
        sys.path.append(fastgan_dir)
    from models import weights_init, Discriminator, Generator
    from operation import copy_G_params, load_params, InfiniteSamplerWrapper
    from diffaug import DiffAugment
    import lpips
    print("✓ Berhasil mengimpor semua modul FastGAN.")
except ImportError as e:
    print(f"❌ Gagal mengimpor modul dari folder FastGAN: {e}")
    sys.exit(1)

warnings.filterwarnings('ignore')

# --- Kelas Dataset Kustom ---
class CUBDataset(Dataset):
    # (Isi kelas CUBDataset tetap sama seperti sebelumnya)
    def __init__(self, root_dir, transform=None):
        self.root_dir, self.transform, self.image_paths = root_dir, transform, []
        self._load_image_paths()
        if not self.image_paths: raise FileNotFoundError(f"Tidak ada gambar ditemukan di: {root_dir}")
    def _load_image_paths(self):
        valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        if not os.path.isdir(self.root_dir): return
        self.image_paths = [os.path.join(self.root_dir, f) for f in os.listdir(self.root_dir) if f.lower().endswith(valid_extensions)]
    def __len__(self): return len(self.image_paths)
    def __getitem__(self, idx):
        try:
            image = Image.open(self.image_paths[idx]).convert('RGB')
            if self.transform: image = self.transform(image)
            return image
        except Exception: return self.__getitem__((idx + 1) % len(self))

# --- Fungsi Helper train_d ---
def train_d(net, data, label, percept, policy):
    # (Isi fungsi train_d tetap sama)
    data_aug = DiffAugment(data, policy=policy)
    if label == "real":
        part = random.randint(0, 3)
        pred, rec_feats = net(data_aug, label, part=part)
        err = F.relu(torch.rand_like(pred) * 0.2 + 0.8 - pred).mean()
        if percept is not None and rec_feats is not None:
            err += percept(rec_feats[0], F.interpolate(data, rec_feats[0].shape[2])).mean()
        err.backward()
        return pred.mean().item(), err.item()
    else:
        pred = net(data_aug, label)
        err = F.relu(torch.rand_like(pred) * 0.2 + 0.8 + pred).mean()
        err.backward()
        return pred.mean().item(), err.item()

# --- Fungsi Utama Training (Dimodifikasi) ---
def train(args):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_name = f"{timestamp}_{args.exp_name}"
    final_output_path = os.path.join(args.output_path, run_name)
    saved_model_folder = os.path.join(final_output_path, 'models')
    saved_image_folder = os.path.join(final_output_path, 'images')
    os.makedirs(saved_model_folder, exist_ok=True)
    os.makedirs(saved_image_folder, exist_ok=True)
    print(f"✅ Hasil training akan disimpan di: {final_output_path}")

    # [MODIFIKASI] Siapkan file CSV untuk logging loss
    log_file_path = os.path.join(final_output_path, 'training_log.csv')
    with open(log_file_path, 'w', newline='') as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(['Iteration', 'Loss_D_Real', 'Loss_D_Fake', 'Loss_G'])

    writer = SummaryWriter(log_dir=final_output_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Menggunakan device: {device}")

    trans = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomHorizontalFlip(), transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    train_dataset = CUBDataset(root_dir=args.data_path, transform=trans)
    if args.subset_size > 0 and args.subset_size < len(train_dataset):
        print(f"INFO: Menggunakan subset acak dari dataset training: {args.subset_size} gambar.")
        indices = torch.randperm(len(train_dataset))[:args.subset_size]
        train_dataset = torch.utils.data.Subset(train_dataset, indices)
    
    train_dataloader = iter(DataLoader(train_dataset, batch_size=args.batch_size,
                                     sampler=InfiniteSamplerWrapper(train_dataset), num_workers=args.num_workers, pin_memory=True))
    
    print(f"✓ Ditemukan {len(train_dataset)} gambar untuk training.")

    netG = Generator(ngf=args.ngf, nz=args.nz, im_size=args.image_size).to(device)
    netG.apply(weights_init)
    netD = Discriminator(ndf=args.ndf, im_size=args.image_size).to(device)
    netD.apply(weights_init)
    
    avg_param_G = copy_G_params(netG)
    percept = lpips.LPIPS(net='vgg').to(device)
    optimizerG = optim.Adam(netG.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    optimizerD = optim.Adam(netD.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    print("✓ Model, Loss, dan Optimizer berhasil diinisialisasi.")

    fixed_noise = torch.FloatTensor(8, args.nz).normal_(0, 1).to(device)
    start_time = time.time()
    
    print("🔥 Memulai Training Loop...")
    pbar = tqdm(range(1, args.iterations + 1), desc="Training FastGAN")
    for iteration in pbar:
        real_image = next(train_dataloader).to(device)
        b_size = real_image.size(0)
        noise = torch.Tensor(b_size, args.nz).normal_(0, 1).to(device)

        netD.zero_grad()
        fake_images, _ = netG(noise)
        _, err_dr_val = train_d(netD, real_image, "real", percept, policy=args.diffaugment)
        _, err_df_val = train_d(netD, fake_images.detach(), "fake", percept, policy=args.diffaugment)
        optimizerD.step()
        
        netG.zero_grad()
        fake_images_for_g, _ = netG(noise)
        fake_images_aug = DiffAugment(fake_images_for_g, policy=args.diffaugment)
        pred_g = netD(fake_images_aug, "fake")
        err_g = -pred_g.mean()
        err_g.backward()
        optimizerG.step()
        
        if args.use_ema:
            for p, avg_p in zip(netG.parameters(), avg_param_G):
                avg_p.mul_(0.999).add_(0.001 * p.data)

        if iteration % args.log_interval == 0:
            loss_d_total = err_dr_val + err_df_val
            pbar.set_description(f"Iter: {iteration}/{args.iterations} | Loss_D: {loss_d_total:.4f} | Loss_G: {err_g.item():.4f}")
            writer.add_scalar('Loss/Discriminator_Total', loss_d_total, iteration)
            writer.add_scalar('Loss/Generator', err_g.item(), iteration)

        # [MODIFIKASI] Blok ini sekarang hanya untuk menyimpan dan logging loss ke CSV
        if iteration % args.save_interval == 0 or iteration == args.iterations:
            # Logging loss ke file CSV
            with open(log_file_path, 'a', newline='') as f:
                csv_writer = csv.writer(f)
                csv_writer.writerow([iteration, f"{err_dr_val:.4f}", f"{err_df_val:.4f}", f"{err_g.item():.4f}"])

            if args.use_ema:
                backup_para = copy_G_params(netG)
                load_params(netG, avg_param_G)
            
            with torch.no_grad():
                fake_samples_ema, _ = netG(fixed_noise)
                vutils.save_image(fake_samples_ema, os.path.join(saved_image_folder, f'sample_{iteration:06d}.jpg'), nrow=4, normalize=True, value_range=(-1,1))
                img_grid = vutils.make_grid(fake_samples_ema, normalize=True, value_range=(-1, 1))
                writer.add_image('Generated_Samples_EMA', img_grid, iteration)
            
            save_dict = {'g_ema': avg_param_G, 'd': netD.state_dict()} if args.use_ema else {'g': netG.state_dict(), 'd': netD.state_dict()}
            torch.save(save_dict, os.path.join(saved_model_folder, f'checkpoint_{iteration:06d}.pth'))
            
            if args.use_ema:
                load_params(netG, backup_para)

   # [MODIFIKASI BARU] Hitung total waktu training
    end_time = time.time()
    total_seconds = end_time - start_time
    # Format menjadi Jam:Menit:Detik
    formatted_time = time.strftime("%H jam, %M menit, %S detik", time.gmtime(total_seconds))
    
    writer.close()
    print(f"\n✅ Training selesai!")
    print(f"Total Waktu Training: {formatted_time}") # <-- Tampilkan hasilnya

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Implementasi Final dari FastGAN Asli")
    
    # [MODIFIKASI] Hapus argumen yang berhubungan dengan evaluasi
    parser.add_argument('--data_path', type=str, required=True, help='Path ke folder data training')
    parser.add_argument('--output_path', type=str, default='/code/AppOutput', help='Path folder output')
    parser.add_argument('--exp_name', type=str, default='gan_run', help='Nama spesifik untuk folder hasil eksperimen')
    parser.add_argument('--iterations', type=int, default=100000, help='Jumlah iterasi training')
    parser.add_argument('--batch_size', type=int, default=8, help='Ukuran batch')
    parser.add_argument('--lr', type=float, default=0.0002, help='Learning rate')
    parser.add_argument('--subset_size', type=int, default=-1, help='Gunakan subset data. -1 untuk semua.')
    parser.add_argument('--diffaugment', type=str, default='color,translation', help='Tipe DiffAugment')
    parser.add_argument('--image_size', type=int, default=256, help='Ukuran gambar')
    parser.add_argument('--nz', type=int, default=256, help='Ukuran vektor laten z')
    parser.add_argument('--ngf', type=int, default=64, help='Ukuran fitur Generator')
    parser.add_argument('--ndf', type=int, default=64, help='Ukuran fitur Discriminator')
    parser.add_argument('--use_ema', action='store_true', help='Gunakan EMA untuk Generator')
    parser.add_argument('--log_interval', type=int, default=100, help='Interval log ke console/tensorboard')
    parser.add_argument('--save_interval', type=int, default=10000, help='Interval simpan checkpoint/sampel dan log CSV')
    parser.add_argument('--beta1', type=float, default=0.0, help='Parameter beta1 Adam')
    parser.add_argument('--num_workers', type=int, default=4, help='Jumlah worker (set 0 jika ada masalah)')
    
    args = parser.parse_args()
    train(args)
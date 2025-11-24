import os
import sys
import argparse
import torch
import lpips
from torchvision import transforms, utils as vutils
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import numpy as np

# --- Import dari subfolder FastGAN ---
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    fastgan_dir = os.path.join(script_dir, 'FastGAN')
    if fastgan_dir not in sys.path:
        sys.path.append(fastgan_dir)
    from models import Generator
    from operation import load_params
    print("✓ Berhasil mengimpor modul Generator dari FastGAN.")
except ImportError as e:
    print(f"❌ Gagal mengimpor modul dari folder FastGAN: {e}")
    print("  Pastikan folder 'FastGAN' (berisi models.py) berada di direktori yang sama dengan skrip ini.")
    sys.exit(1)


def generate_grid(args):
    """
    Menghasilkan N pasangan gambar sintesis/asli terdekat dan 
    menyimpannya sebagai satu file grid perbandingan.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Menggunakan device: {device}")

    loss_fn_alex = lpips.LPIPS(net='alex').to(device)
    print("✓ Model LPIPS berhasil dimuat.")

    # Transformasi untuk perbandingan LPIPS (tetap 256x256)
    lpips_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Transformasi untuk membuat grid (ukuran bisa disesuaikan)
    grid_image_size = (args.image_size, args.image_size)
    grid_transform = transforms.Compose([
        transforms.Resize(grid_image_size),
        transforms.ToTensor()
    ])

    netG = Generator(ngf=64, nz=256, im_size=1024).to(device)
    try:
        checkpoint = torch.load(args.checkpoint_path, map_location=device)
        if 'g_ema' in checkpoint:
            load_params(netG, checkpoint['g_ema'])
            print("✓ Bobot model (g_ema) berhasil dimuat.")
        else:
            netG.load_state_dict(checkpoint.get('g', checkpoint))
            print("✓ Bobot model (g atau langsung) berhasil dimuat.")
    except Exception as e:
        print(f"❌ Error saat memuat checkpoint: {e}")
        return
    netG.eval()

    real_images = []
    for root, _, files in os.walk(args.real_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                real_images.append(os.path.join(root, file))
    
    if not real_images:
        print(f"❌ Tidak ada gambar asli ditemukan di: {args.real_dir}")
        return
    print(f"Ditemukan {len(real_images)} gambar asli untuk perbandingan.")

    real_pil_list = []
    synth_pil_list = []

    print(f"Akan membuat {args.num_pairs} pasangan gambar untuk grid...")
    for _ in tqdm(range(args.num_pairs), desc="Membuat pasangan gambar"):
        try:
            # 1. Hasilkan Gambar Sintesis
            with torch.no_grad():
                noise = torch.randn(1, 256, device=device)
                synth_tensor_1024, _ = netG(noise)
            
            synth_pil_1024 = transforms.ToPILImage()(vutils.make_grid(synth_tensor_1024.cpu().add(1).mul(0.5)))
            synth_tensor_256 = lpips_transform(synth_pil_1024).unsqueeze(0).to(device)
            
            # 2. Cari Gambar Asli Terdekat
            min_dist = float('inf')
            best_match_path = None
            
            search_subset = np.random.choice(real_images, size=min(len(real_images), 1000), replace=False)
            for real_path in search_subset:
                real_pil_search = Image.open(real_path).convert("RGB")
                real_tensor_256 = lpips_transform(real_pil_search).unsqueeze(0).to(device)

                with torch.no_grad():
                    dist = loss_fn_alex.forward(synth_tensor_256, real_tensor_256).item()

                if dist < min_dist:
                    min_dist = dist
                    best_match_path = real_path

            if best_match_path:
                best_match_pil = Image.open(best_match_path).convert("RGB")
                
                # 3. Kumpulkan gambar (sebagai PIL) untuk grid final
                real_pil_list.append(best_match_pil)
                synth_pil_list.append(synth_pil_1024)

        except Exception as e:
            print(f"\nGagal pada satu iterasi: {e}")

    if not real_pil_list:
        print("❌ Tidak ada gambar yang berhasil dibuat. Berhenti.")
        return

    print("✓ Selesai membuat pasangan. Mulai menyusun grid...")

    # 4. Ubah daftar PIL menjadi daftar Tensor dengan ukuran yang seragam
    real_tensors = [grid_transform(img) for img in real_pil_list]
    synth_tensors = [grid_transform(img) for img in synth_pil_list]

    # 5. Buat grid terpisah untuk Asli dan Buatan
    real_grid_tensor = vutils.make_grid(real_tensors, nrow=args.grid_columns, padding=5, normalize=False)
    synth_grid_tensor = vutils.make_grid(synth_tensors, nrow=args.grid_columns, padding=5, normalize=False)

    real_grid_pil = transforms.ToPILImage()(real_grid_tensor)
    synth_grid_pil = transforms.ToPILImage()(synth_grid_tensor)

    # 6. Buat gambar final dan gabungkan
    try:
        font = ImageFont.truetype("arial.ttf", 40)
    except IOError:
        print("Font Arial tidak ditemukan, menggunakan font default.")
        font = ImageFont.load_default()

    text_height = 60
    padding = 10
    gap = 20 # Jarak antara dua grid

    total_width = real_grid_pil.width + synth_grid_pil.width + gap
    total_height = real_grid_pil.height + text_height + padding
    
    final_image = Image.new('RGB', (total_width, total_height), 'white')
    
    # Tempel grid Asli (Kiri)
    final_image.paste(real_grid_pil, (0, 0))
    # Tempel grid Buatan (Kanan)
    final_image.paste(synth_grid_pil, (real_grid_pil.width + gap, 0))
    
    # Tambahkan Teks
    draw = ImageDraw.Draw(final_image)
    
    # Teks "gambar asli" (rata tengah di bawah grid kiri)
    text_asli = "gambar asli"
    # [PERBAIKAN] Menggunakan draw.textlength() untuk versi Pillow yang lebih baru
    text_asli_width = draw.textlength(text_asli, font=font)
    text_asli_x = (real_grid_pil.width - text_asli_width) / 2
    text_y = real_grid_pil.height + padding
    draw.text((text_asli_x, text_y), text_asli, fill="black", font=font)

    # Teks "gambar buatan" (rata tengah di bawah grid kanan)
    text_buatan = "gambar buatan"
    # [PERBAIKAN] Menggunakan draw.textlength() untuk versi Pillow yang lebih baru
    text_buatan_width = draw.textlength(text_buatan, font=font)
    text_buatan_x = (real_grid_pil.width + gap) + (synth_grid_pil.width - text_buatan_width) / 2
    draw.text((text_buatan_x, text_y), text_buatan, fill="black", font=font)

    # 7. Simpan gambar final
    final_image.save(args.output_file)
    print(f"\n✅ Grid perbandingan berhasil disimpan di: {args.output_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Buat grid perbandingan gambar Asli vs. Sintesis.")
    parser.add_argument('--checkpoint_path', type=str, required=True, help='Path lengkap ke file checkpoint model (.pth) terbaik Anda.')
    parser.add_argument('--real_dir', type=str, required=True, help='Folder yang berisi gambar-gambar asli.')
    parser.add_argument('--output_file', type=str, default='grid_perbandingan.jpg', help='Nama file output tunggal untuk grid.')
    parser.add_argument('--num_pairs', type=int, default=30, help='Jumlah pasangan gambar yang ingin dibuat (total gambar = num_pairs * 2).')
    parser.add_argument('--grid_columns', type=int, default=5, help='Jumlah kolom untuk setiap grid (seperti contoh Anda).')
    parser.add_argument('--image_size', type=int, default=256, help='Ukuran setiap gambar di dalam grid (misal: 256 untuk 256x256).')
    
    args = parser.parse_args()
    generate_grid(args)
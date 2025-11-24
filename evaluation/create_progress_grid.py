import os
import argparse
from PIL import Image, ImageDraw, ImageFont
import math

def create_progress_grid(args):
    """
    Mengambil gambar-gambar sampel dari folder training
    dan menggabungkannya ke dalam satu grid berlabel.
    """
    
    # 1. Temukan dan urutkan file gambar
    try:
        all_files = os.listdir(args.input_dir)
    except FileNotFoundError:
        print(f"❌ Error: Folder tidak ditemukan di: {args.input_dir}")
        print("  Pastikan path Anda sudah benar.")
        return

    sample_files = [f for f in all_files if f.startswith('sample_') and f.endswith('.jpg')]
    
    if not sample_files:
        print(f"❌ Tidak ada file 'sample_...jpg' ditemukan di {args.input_dir}")
        return

    try:
        sample_files.sort(key=lambda f: int(f.replace('sample_', '').replace('.jpg', '')))
        print(f"✓ Ditemukan {len(sample_files)} file sampel dan berhasil diurutkan.")
    except ValueError as e:
        print(f"❌ Error saat mengurutkan file: {e}. Pastikan format nama file benar.")
        return

    # 2. Buka gambar pertama untuk mendapatkan ukuran
    try:
        first_img = Image.open(os.path.join(args.input_dir, sample_files[0]))
        img_width, img_height = first_img.size
    except Exception as e:
        print(f"❌ Gagal membuka gambar pertama ({sample_files[0]}): {e}")
        return

    # 3. Siapkan layout grid
    num_images = len(sample_files)
    num_cols = args.columns
    num_rows = math.ceil(num_images / num_cols)
    
    try:
        font = ImageFont.truetype("arial.ttf", 30)
    except IOError:
        print("Font Arial tidak ditemukan, pakai font default.")
        font = ImageFont.load_default()

    text_height = 40
    padding = 15
    
    cell_width = img_width
    cell_height = img_height + text_height

    total_width = (cell_width * num_cols) + (padding * (num_cols + 1))
    total_height = (cell_height * num_rows) + (padding * (num_rows + 1))
    
    grid_image = Image.new('RGB', (total_width, total_height), 'white')
    draw = ImageDraw.Draw(grid_image)
    
    print(f"Membuat grid {num_rows}x{num_cols}...")

    # 4. Loop dan tempel setiap gambar ke grid
    for i, file_name in enumerate(sample_files):
        row = i // num_cols
        col = i % num_cols
        
        x_pos = padding + (col * (cell_width + padding))
        y_pos = padding + (row * (cell_height + padding))
        
        img = Image.open(os.path.join(args.input_dir, file_name))
        grid_image.paste(img, (x_pos, y_pos))
        
        # === [INI PERUBAHANNYA] ===
        # Ambil angka iterasi (misal: 10000)
        iter_num_str = file_name.replace('sample_', '').replace('.jpg', '')
        iter_num = int(iter_num_str)
        
        # Ubah jadi "k" (misal: 10000 -> 10)
        k_num = iter_num // 1000 
        
        # Buat labelnya (misal: "10k")
        label = f"{k_num}k"
        # === [AKHIR PERUBAHAN] ===
        
        # Hitung posisi teks agar di tengah
        text_width = draw.textlength(label, font=font)
        text_x = x_pos + (img_width - text_width) / 2
        text_y = y_pos + img_height + (padding / 2)
        
        # Gambar teks di kanvas
        draw.text((text_x, text_y), label, fill="black", font=font)

    # 5. Simpan gambar grid final
    grid_image.save(args.output_file)
    print(f"\n✅ Grid progres berhasil disimpan di: {args.output_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Buat grid progres dari sampel training FastGAN.")
    parser.add_argument('--input_dir', type=str, required=True, help='Path ke folder "images" yang berisi sample_...jpg.')
    parser.add_argument('--output_file', type=str, default='grid_progres_latihan_k.jpg', help='Nama file output untuk grid.')
    parser.add_argument('--columns', type=int, default=5, help='Jumlah kolom untuk grid final (misal: 5).')
    
    args = parser.parse_args()
    create_progress_grid(args)
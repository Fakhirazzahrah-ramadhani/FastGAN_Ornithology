# =============================================================
#  SKRIP UNTUK EVALUASI FID & IS LOKAL SECARA OTOMATIS (VERSI FINAL)
# =============================================================

# --- KONFIGURASI (UBAH SESUAI KEBUTUHAN ANDA) ---
$ExperimentOutputPath = "D:\fastgan\fastgan_cub\AppOutput\20251105_061250_CUB_1024_10.000" #<-- PASTIKAN PATH INI BENAR
$RealDataPath = "D:\fastgan\fastgan_cub\Data\1024\test"
$NumSamples = 5000
$ImageSizeForEval = 1024
$BatchSizeForEval = 16
$VenvPythonPath = "D:\fastgan\fastgan_cub\fastgan\Scripts\python.exe"

# =============================================================
# --- SCRIPT EKSEKUSI (JANGAN DIUBAH) ---
# =============================================================

if (-not (Test-Path $VenvPythonPath)) {
    Write-Host "❌ Python executable tidak ditemukan di path: $VenvPythonPath" -ForegroundColor Red
    exit
}
Write-Host "✅ Memastikan Python dari environment VENV ($VenvPythonPath) akan digunakan."
Write-Host "--------------------------------------------------------"

$CheckpointPath = Join-Path -Path $ExperimentOutputPath -ChildPath "models"
if (-not (Test-Path $CheckpointPath)) {
    Write-Host "❌ Folder checkpoint tidak ditemukan di: $CheckpointPath" -ForegroundColor Red
    Write-Host "   Pastikan nilai variabel 'ExperimentOutputPath' di skrip sudah benar." -ForegroundColor Yellow
    exit
}

# =================================================================================
# [PERBAIKAN] Mengurutkan checkpoint berdasarkan angka, bukan teks.
# =================================================================================
$Checkpoints = Get-ChildItem -Path $CheckpointPath -Filter "*.pth" | Sort-Object {[int]($_.BaseName -replace '\D')}

if ($Checkpoints.Count -eq 0) {
    Write-Host "❌ Tidak ada file checkpoint (.pth) yang ditemukan di $CheckpointPath" -ForegroundColor Red
    exit
}
Write-Host "Ditemukan $($Checkpoints.Count) checkpoint untuk dievaluasi (sudah diurutkan dengan benar)."
Write-Host "--------------------------------------------------------"

foreach ($checkpoint in $Checkpoints) {
    
    $iteration = if ($checkpoint.BaseName -match '(\d+)') { [int]$matches[1] } else { 0 }
    if ($iteration -eq 0) {
        Write-Host "⚠️ Tidak bisa mendapatkan nomor iterasi dari $($checkpoint.Name). Melewati..." -ForegroundColor Yellow
        continue
    }

    $StagingFolderName = "staging_eval_$($iteration)"
    $StagingFullPath_Host = Join-Path -Path $ExperimentOutputPath -ChildPath $StagingFolderName
    $StagingModelsPath_Host = Join-Path -Path $StagingFullPath_Host -ChildPath "models"
    New-Item -ItemType Directory -Path $StagingModelsPath_Host -Force | Out-Null
    $NewCheckpointName = "$($iteration).pth"
    Copy-Item -Path $checkpoint.FullName -Destination (Join-Path -Path $StagingModelsPath_Host -ChildPath $NewCheckpointName)

    Write-Host "🔄 Memproses Checkpoint: $($checkpoint.Name)..." -ForegroundColor Yellow
    Write-Host "   - Menyiapkan lingkungan sementara di $StagingFolderName"
    Write-Host "   - Menghasilkan $NumSamples gambar..."
    
    Push-Location -Path $StagingFullPath_Host
    & $VenvPythonPath "..\..\..\FastGAN\eval.py" --artifacts . --start_iter ($iteration / 10000) --end_iter ($iteration / 10000) --multiplier 10000 --n_sample $NumSamples --im_size $ImageSizeForEval --batch $BatchSizeForEval
    Pop-Location
    
    if (-not $?) {
        Write-Host "❌ Gagal menghasilkan gambar. Melanjutkan ke checkpoint berikutnya..." -ForegroundColor Red
        Remove-Item -Recurse -Force -Path $StagingFullPath_Host
        continue
    }

    $GeneratedImagesFolderName = "eval_$($iteration)\img"
    $GeneratedImagesFullPath_Host = Join-Path -Path $StagingFullPath_Host -ChildPath $GeneratedImagesFolderName

    Write-Host "   - Menghitung skor FID & IS..."
    
    $fidOutput = & $VenvPythonPath ".\fid_eval.py" --real $RealDataPath --fake $GeneratedImagesFullPath_Host --batch_size $BatchSizeForEval
    
    Write-Host "   ✅ HASIL Iterasi $iteration -> $fidOutput" -ForegroundColor Green
    
    Write-Host "   - Membersihkan file sementara..."
    Remove-Item -Recurse -Force -Path $StagingFullPath_Host
    
    Write-Host "--------------------------------------------------------"
}

Write-Host "🏁 Semua checkpoint telah dievaluasi." -ForegroundColor Green
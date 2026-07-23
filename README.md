# FastGAN for Bird Image Synthesis

Implementation of FastGAN for generating synthetic bird images in the ornithology domain using the CUB-200-2011 dataset. This project evaluates the effectiveness of FastGAN on limited-data image generation and analyzes the impact of dataset size on image quality.

## Dataset

* **CUB-200-2011 (Caltech-UCSD Birds-200-2011)**
* 11,788 bird images
* 200 bird species
* Used subsets: 1,000, 2,000, 5,000, and 10,000 images

## Model

* FastGAN
* Skip-Layer Excitation (SLE)
* Self-Supervised Discriminator
* DiffAugment
* Output resolution: 1024×1024 pixels

## Evaluation Metrics

* Fréchet Inception Distance (FID)
* Inception Score (IS)

## Results
Overview Best FID
------------------
<img width="1186" height="499" alt="perbandingan terbaik fid" src="https://github.com/user-attachments/assets/9cfb3b6c-9cc3-4c97-b2e6-f2cb902dfcf6" />

Overview Best IS
------------------
<img width="1186" height="499" alt="perbandingan-terbaik" src="https://github.com/user-attachments/assets/27c4d18b-67d4-42ef-ac1a-a6d7ba980368" />


| Dataset Size | Best FID | Best IS     |
| ------------ | -------- | ----------- |
| 2,000 Images | 49.56    | -           |
| 5,000 Images | -        | 6.14 ± 0.18 |

The results show that FastGAN can generate realistic and diverse bird images, even with limited training data.

## Tech Stack

* Python
* PyTorch
* FastGAN
* OpenCV
* NumPy
* Matplotlib

## Reference

Liu et al. (2021) - FastGAN: High-Fidelity Generation with Limited Data.

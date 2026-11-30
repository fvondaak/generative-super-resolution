# Image Super Resolution

Image super-resolution is an inverse problem in which high-resolution images are reconstructed from low-resolution observations. Due to the loss of spatial information during downsampling, multiple high-resolution images may correspond to the same low-resolution input. This project investigates and compares deterministic and generative approaches to solving this problem, using image super-resolution as a common experimental setting.

## Motivation

The objective of this project is to develop a deeper theoretical and practical understanding of contemporary generative modeling approaches and their application to inverse problems.

The investigation focuses on differences in training methodologies, representational capacity, reconstruction quality and computational complexity. Through comparative experiments, the project aims to identify the advantages, limitations and trade-offs associated with different reconstruction approaches and gain insight into the underlying mechanisms responsible for differences in model behavior.

## Plan

### 1. Dataset and Experimental Setup

- Use ImageNet-100 with an initial dataset of 80,000 samples, balanced across 100 classes.
- Preprocess images to a target resolution of 128×128 pixels.
- Generate corresponding low-resolution observations of 32×32 pixels, resulting in a 4× spatial upscaling task.
- Establish consistent training, validation and test splits across all models.
- Develop a common training and evaluation framework in PyTorch.

### 2. Model Implementation and Training

Implement and train four different approaches to image reconstruction:

- **Deterministic U-Net:** Direct reconstruction of high-resolution images using a pixel-level reconstruction loss.
- **Conditional GAN:** Image reconstruction through adversarial training of a generator and discriminator conditioned on low-resolution observations.
- **Conditional Pixel-Space Diffusion:** Implementation of a conditional DDPM operating directly in pixel space, using a time-conditioned U-Net for noise prediction.
- **Conditional Latent-Space Diffusion:** Implementation of a conditional diffusion model operating in a compressed latent representation obtained through an autoencoder.

### 3. Evaluation and Comparative Analysis

- Evaluate reconstruction fidelity using PSNR and SSIM.
- Evaluate perceptual quality using LPIPS and FID.
- Investigate sample diversity and consistency with low-resolution observations.
- Compare computational requirements, including training time, inference latency, parameter count and GPU memory consumption.
- Perform qualitative analysis of reconstructed images to identify characteristic differences and failure modes across architectures.
- Investigate diffusion sampling strategies and the trade-off between inference speed and reconstruction quality.

### 4. Hypothesis Development and Controlled Experiments

- Formulate hypotheses explaining observed differences in reconstruction quality and model behavior.
- Design controlled experiments and ablation studies to isolate contributing factors and test these hypotheses.
- Investigate the influence of latent-space compression on reconstruction quality and computational efficiency.
- Explore how increasing information loss in low-resolution observations affects the relative performance of deterministic and generative approaches.

### 5. Potential Extensions

- Evaluate model performance across different upscaling factors.
- Investigate alternative conditioning mechanisms for diffusion models.
- Explore pretrained autoencoders and their influence on latent diffusion performance.
- Investigate alternative reconstruction objectives and accelerated diffusion sampling methods.

---

The scope remains intentionally exploratory, allowing research questions, experimental methodologies and potential extensions to evolve based on empirical findings. The emphasis is on reproducible experimentation, rigorous evaluation and hypothesis-driven analysis rather than achieving state-of-the-art super-resolution performance.
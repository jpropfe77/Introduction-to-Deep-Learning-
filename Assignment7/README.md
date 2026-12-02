# Assignment 7: A Simple Diffusion Model That Generates Handwritten Digits

> **GenAI acknowledgment:** I used Claude Opus 5.5 (Anthropic, claude.ai) to help write the code in `models/cnn.py`, `1_train_simple_diffusion.py`, and `2_inference_simple_diffusion.py`, to help fix setup problems on Windows, and to draft this README. I ran all the code and checked all the results myself.

---

## How to Install and Run

### 1. Install the packages

```bash
conda create -n env_csci4425 python=3.12.2
conda activate env_csci4425
conda install numpy=2.4.1
conda install matplotlib=3.10.8
conda install pandas=2.3.3
conda install scikit-learn=1.8.0
conda install -c conda-forge scikit-datasets=0.2.5
conda install pytorch=2.5.1 torchvision=0.20.1 torchaudio=2.5.1
```

### 2. Run the three scripts in order (from inside the `assignment7` folder)

```bash
python 0_download_mnist.py              # downloads the MNIST digit images into data/
python 1_train_simple_diffusion.py      # explores the data, shows noise being added, trains the model
python 2_inference_simple_diffusion.py  # uses the trained model to make new images
```

To also save the training printout to a log file:

```bash
# Linux / macOS
python 1_train_simple_diffusion.py | tee out/training_log.txt
# Windows PowerShell
python 1_train_simple_diffusion.py | Tee-Object -FilePath out\training_log.txt
```

All pictures and results are saved in the `out/` folder. The trained model is saved as `data/simple_cnn_diffusion.pth`.

**Windows tip:** If you get an error starting with `OMP: Error #15`, run `$env:KMP_DUPLICATE_LIB_OK="TRUE"` in the terminal first, then run the scripts again.

---

## What a Diffusion Model Does (in short)

A diffusion model learns to make new images in two stages:

1. **Adding noise (training):** Take a real image and cover it with random static, a little at a time, until nothing is left but static. The model practices guessing what static was added.
2. **Removing noise (generating):** Start from pure static and use the model to remove a little static at a time. If the model has learned well, a new image appears.

---

## Part 1: Loading and Looking at the Data

I loaded the MNIST training set, which contains pictures of handwritten digits 0–9. Each picture's pixel values are rescaled from 0 to 1 into −1 to 1, which works better with the noise.

| What I checked | Result |
|---|---|
| Number of training images | 60,000 |
| Size of each image | 1 color channel × 28 × 28 pixels (grayscale) |
| Digits in the first 3 images | 5, 0, 4 |

**The first 3 training images:**

![First 3 MNIST training images](out/first_3_images.png)

Each one is a white handwritten digit on a black background.

---

## Part 2: Adding Noise to Images

The noise scheduler controls how much noise is added at each step. I set it to 1,000 steps. The amount of noise added per step starts very small (0.0001) and grows steadily to 0.02 by the last step. The scheduler can jump straight to any step, so I could see what an image looks like at step 10, 100, 500, and so on.

**The instructions' example (top row: clean images; bottom row: steps 10, 50, and 100):**

![Clean vs noisy at steps 10, 50, 100](out/clean_vs_noisy_t10_50_100.png)

**Each digit across the whole process (left to right: clean, step 10, 50, 100, 500, 999):**

![Noise added at increasing steps](out/noisy_images.png)

| Step | How much of the original image is left | What it looks like |
|---|---|---|
| 10 | ~100% | Looks the same as the clean image |
| 50 | ~99% | Almost clean |
| 100 | ~95% | Slightly grainy |
| 500 | ~28% | Digit barely visible through heavy static |
| 999 | ~1% | Pure static; the digit is gone |

**What this shows:** Noise builds up slowly at first and quickly later. At step 100 the digit is still almost perfect. Most of the damage happens in the second half of the 1,000 steps.

---

## Part 3: The Model and How It Was Trained

### The model

The model is a small **convolutional neural network (CNN)**. It looks at a noisy image and tries to guess the noise that was added. It has three layers:

1. A layer that scans the image with small 3 × 3 filters and produces 32 feature maps, followed by ReLU
2. A second layer of the same kind (32 maps in, 32 maps out), followed by ReLU
3. A final layer that combines the 32 maps back into one 28 × 28 image: the predicted noise

- The output is the same size as the input image.
- The model has **9,857** adjustable values (parameters). That's very small for an image model.
- The model is **not told which step** (how much noise) it is looking at. It has to guess from the image alone.

### Training

| Setting | Value |
|---|---|
| Training rounds (epochs) | 100 (each round goes through all 60,000 images) |
| Images per batch | 128 |
| Error measure (loss) | Mean squared error between the guessed noise and the real noise |
| Optimizer | Adam, learning rate 0.001 |
| Noise steps | 1,000 |
| Hardware | CPU <!-- EDIT: add training time if you know it --> |

**For every batch of images, the training loop:**
1. Makes random noise
2. Picks a random step (0–999) for each image
3. Adds that much noise to each image
4. Asks the model to guess the noise
5. Measures how wrong the guess was
6. Adjusts the model slightly to do better next time

The average error for each round is saved in `out/loss_history.csv`, and the full printout is in `out/training_log.txt`.

The saved model file (`data/simple_cnn_diffusion.pth`) contains:
- the learned weights
- the model size (32 channels)
- the noise settings (1,000 steps, start 0.0001, end 0.02)

The generation script needs all of these to rebuild the model and scheduler exactly as they were in training.

---

## Part 4: Generating New Images

### How generation works

The generation script:
1. Loads the saved model file
2. Rebuilds the model and the noise scheduler with the saved settings
3. Starts from **pure random static**
4. Goes backward from step 999 to step 0. At each step:
   - the model guesses the noise in the current image
   - the scheduler removes some of that guessed noise
   - a tiny bit of fresh randomness is added back, except at the very last step, so results don't all come out the same

After all 1,000 steps, whatever is left is the generated image.

### Starting static (3 images)

![Starting noise](out/starting_noise_3.png)

### Images generated from that static

![Generated from 3 noise images](out/generated_from_3_noise.png)

### 9 more generated images

![Generated 3x3 grid](out/generated_grid_3x3.png)

The results have black backgrounds with scattered white specks and short stroke-like pieces. **None of them looks like a real digit.**

---

## Part 5: Analysis

### 5.1 Did the model learn to remove noise?

**Partly.** It learned something, but not enough to draw digits.

**What went right:**
- The error dropped from 0.152 to 0.054. For comparison, a model that just guessed "no noise" every time would score about 1.0.
- The generated images do look somewhat like MNIST in general (dark background, bright white marks). The starting static looked nothing like that.

**What went wrong:**
- None of the 12 generated images is a recognizable digit.
- The results are disconnected pieces, not complete shapes.

**Why the error looks better than the results:**
- In about half of the training steps the image is almost pure static. Guessing the noise is easy there, because the noise is basically the whole image.
- Those easy cases pull the average error down. They hide how poorly the model does on the harder steps where the digit's shape gets formed.

**Two likely reasons it couldn't draw digits:**
1. **It doesn't know the step.** It isn't told how noisy the image is, so it can't tell "almost clean" from "mostly static." Generation needs to remove the right amount of noise at each step, and the model has to guess that amount.
2. **It only sees small patches.** With three small 3 × 3 filters, each output pixel is based on just a 7 × 7 patch of the 28 × 28 image. The model can learn local details like "bright pixels tend to be next to bright pixels," but it can never see a whole digit. That matches the scattered, piece-by-piece results.

### 5.2 How the training error changed

![Training loss curve](out/loss_curve.png)

| Epoch | Error (loss) |
|---|---|
| 1 | 0.152 |
| 2 | 0.091 |
| 10 | 0.063 |
| 20 | 0.058 |
| 50 | 0.055 |
| 100 | 0.054 (lowest: 0.0533 at epoch 99) |

- **Fast at first:**
  - The error dropped about 40% from epoch 1 to epoch 2.
  - It dropped about 60% over the first 10 epochs.
- **Then very slow:**
  - Epochs 10–100 improved the error by only about 15% more.
  - Epochs 50–100 improved it by only about 3%.
  - After roughly epoch 60 the line is basically flat.
- **Stable:**
  - Training was stable, with no sudden jumps or blow-ups.
  - The error wiggles slightly from epoch to epoch. That's normal, because each batch uses random steps and random noise.
- **What the flat line means:**
  - The model has learned about as much as it can with its simple design.
  - Training longer probably wouldn't help much. A better model would.

### 5.3 Comparing clean, noisy, and generated images

- **Clean → noisy:**
  - Adding noise works as expected. The digits are clear at steps 10–100, faint at step 500, and gone at step 999.
  - Every image ends up as the same kind of pure static, which is why generation can start from random static.
- **Static → generated:**
  - Removing noise moved the random static toward the general look of the training images: dark background, a few bright marks. This shows the core idea of diffusion working.
  - But the model only learned small, local patterns, not the overall shape of a digit. So the results look like scattered pieces instead of numbers.
- **Takeaway:**
  - The diffusion process itself (adding noise, training, removing noise step by step) worked correctly.
  - What held the results back is the small model.
- **To get real digits, two changes would help most:**
  - Tell the model which step it is on.
  - Use a bigger network that can see the whole image at once, such as a U-Net. The reference code ([LambdaLabsML/diffusion-from-scratch](https://github.com/LambdaLabsML/diffusion-from-scratch)) and the original diffusion paper both do this.

---

## References

- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. https://arxiv.org/abs/2006.11239
- LambdaLabsML, *diffusion-from-scratch*. https://github.com/LambdaLabsML/diffusion-from-scratch
- PyTorch documentation for `torchvision.datasets.MNIST`. https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html

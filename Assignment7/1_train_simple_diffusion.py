# **GenAI acknowledgment:** I used Claude (Claude Opus 5.5, Anthropic) to help write 
# the code for this assignment. I reviewed and tested all of the code myself.

from pathlib import Path

import torch  # import torch before matplotlib/numpy (avoids a Windows OpenMP DLL conflict)
import torchvision
import matplotlib

matplotlib.use("Agg")  # save figures without needing a display (e.g. on a GPU server)
import matplotlib.pyplot as plt
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image

from models.cnn import SimpleCNN
from schedulers.simple_noise_scheduler import SimpleNoiseScheduler


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "out"
CHECKPOINT_PATH = DATA_DIR / "simple_cnn_diffusion.pth"

# This script assumes MNIST has already been downloaded by 0_download_mnist.py.
# NUM_STEPS: total number of diffusion steps in the scheduler.
# BETA_START and BETA_END: the scheduler linearly increases the noise level
# from BETA_START to BETA_END across NUM_STEPS steps.
BATCH_SIZE = 128
EPOCHS = 100
LEARNING_RATE = 1e-3
NUM_STEPS = 1000
BETA_START = 1e-4
BETA_END = 0.02
HIDDEN_CHANNELS = 32
SEED = 42

# Timesteps used for the Part 2 noise demonstration (each image is shown at all of them).
DEMO_TIMESTEPS = [t for t in (10, 50, 100, 500) if t < NUM_STEPS] + [NUM_STEPS - 1]


def denormalize(images: torch.Tensor) -> torch.Tensor:
    """Map images from the training range [-1, 1] back to [0, 1] for saving."""
    return ((images.cpu() + 1.0) / 2.0).clamp(0.0, 1.0)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    # ==================== Part 1: Data Loading and Exploration ====================
    dataset = torchvision.datasets.MNIST(
        root=DATA_DIR,
        train=True,
        download=False,
        transform=transform,
    )
    print(f"Number of training samples: {len(dataset)}")
    print(f"Shape of one image: {tuple(dataset[0][0].shape)}")
    print(f"Pixel range after normalization: [{dataset[0][0].min():.1f}, {dataset[0][0].max():.1f}]")

    first_three_images = torch.stack([dataset[i][0] for i in range(3)])  # (3, 1, 28, 28)
    first_three_labels = [dataset[i][1] for i in range(3)]
    print(f"Labels of the first 3 images: {first_three_labels}")
    save_image(denormalize(first_three_images), OUT_DIR / "first_3_images.png", nrow=3)
    print(f"Saved first 3 images to: {OUT_DIR / 'first_3_images.png'}")
    # ==============================================================================

    data_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    # ==================== Part 2: Demonstrate Noise Adding ====================
    scheduler = SimpleNoiseScheduler(
        num_steps=NUM_STEPS,
        beta_start=BETA_START,
        beta_end=BETA_END,
        device=device,
    )

    clean = first_three_images.to(device)
    noisy_columns = [clean]  # first column: the clean images
    for t in DEMO_TIMESTEPS:
        timesteps = torch.full((clean.size(0),), t, device=device, dtype=torch.long)
        noise = torch.randn_like(clean)
        noisy_columns.append(scheduler.add_noise(clean, timesteps, noise))

    # Arrange as a grid: one row per image, columns = [clean, t1, t2, ...]
    num_cols = len(noisy_columns)
    demo_grid = torch.stack(noisy_columns, dim=1).reshape(-1, 1, 28, 28)
    save_image(denormalize(demo_grid), OUT_DIR / "noisy_images.png", nrow=num_cols)

    # The instructions' example: image i gets timestep [10, 50, 100][i]
    example_timesteps = torch.tensor([10, 50, 100], device=device).clamp(max=NUM_STEPS - 1)
    example_noisy = scheduler.add_noise(clean, example_timesteps, torch.randn_like(clean))
    save_image(
        denormalize(torch.cat([clean, example_noisy])),
        OUT_DIR / "clean_vs_noisy_t10_50_100.png",
        nrow=3,
    )
    for t in DEMO_TIMESTEPS:
        print(f"t={t:4d}: alpha_bar={scheduler.alpha_bars[t].item():.4f} "
              f"(signal weight {scheduler.alpha_bars[t].sqrt().item():.3f})")
    print(f"Saved noise demo grid (columns: clean, t={DEMO_TIMESTEPS}) to: {OUT_DIR / 'noisy_images.png'}")
    # ==========================================================================

    # ==================== Part 3: Instantiate Model, Loss, Optimizer ====================
    model = SimpleCNN(hidden_channels=HIDDEN_CHANNELS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    loss_history: list[float] = []
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ==================== Part 3: Training Loop ====================
    model.train()
    for epoch in range(1, EPOCHS + 1):
        running_loss = 0.0
        num_samples = 0
        for clean_images, _ in data_loader:
            clean_images = clean_images.to(device, non_blocking=True)

            # 1. sample noise
            noise = torch.randn_like(clean_images)
            # 2. sample a random timestep for every image in the batch
            timesteps = torch.randint(0, NUM_STEPS, (clean_images.size(0),), device=device)
            # 3. add noise to clean images (forward diffusion)
            noisy_images = scheduler.add_noise(clean_images, timesteps, noise)
            # 4. predict the noise with the CNN
            predicted_noise = model(noisy_images)
            # 5. compute MSE loss between predicted and true noise
            loss = loss_fn(predicted_noise, noise)
            # 6. backpropagate and update the model
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * clean_images.size(0)
            num_samples += clean_images.size(0)

        epoch_loss = running_loss / num_samples
        loss_history.append(epoch_loss)
        print(f"Epoch {epoch:3d}/{EPOCHS} | loss: {epoch_loss:.6f}", flush=True)
    # ===============================================================

    # ==================== Part 3: Save the Model Checkpoint ====================
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_steps": NUM_STEPS,
            "hidden_channels": HIDDEN_CHANNELS,
            "beta_start": BETA_START,
            "beta_end": BETA_END,
            "uses_timestep_conditioning": False,
        },
        CHECKPOINT_PATH,
    )

    with open(OUT_DIR / "loss_history.csv", "w", encoding="utf-8") as file_obj:
        file_obj.write("epoch,loss\n")
        for epoch, loss_value in enumerate(loss_history, start=1):
            file_obj.write(f"{epoch},{loss_value:.8f}\n")

    # ==================== Part 5: Plot Training Loss ====================
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(loss_history) + 1), loss_history, marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean MSE loss (predicted vs. true noise)")
    ax.set_title("Training loss")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "loss_curve.png", dpi=150)
    plt.close(fig)

    print(f"Saved checkpoint to: {CHECKPOINT_PATH}")
    print(f"Saved loss history to: {OUT_DIR / 'loss_history.csv'}")
    print(f"Saved loss curve to: {OUT_DIR / 'loss_curve.png'}")


if __name__ == "__main__":
    main()

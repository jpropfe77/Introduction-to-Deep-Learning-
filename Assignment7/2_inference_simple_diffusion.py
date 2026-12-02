# **GenAI acknowledgment:** I used Claude (Claude Opus 5.5, Anthropic) to help write 
# the code for this assignment. I reviewed and tested all of the code myself.

from pathlib import Path

import torch
from torchvision.utils import save_image

from models.cnn import SimpleCNN
from schedulers.simple_noise_scheduler import SimpleNoiseScheduler


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "out"
CHECKPOINT_PATH = DATA_DIR / "simple_cnn_diffusion.pth"

# Edit these values if you want different outputs.
NUM_START_NOISES = 3
GRID_SIZE = 3
SEED = 0


def denormalize(images: torch.Tensor) -> torch.Tensor:
    return ((images.cpu() + 1.0) / 2.0).clamp(0.0, 1.0)


def run_reverse_diffusion(
    model: SimpleCNN,
    scheduler: SimpleNoiseScheduler,
    images: torch.Tensor,
) -> torch.Tensor:
    with torch.no_grad():
        for step in range(scheduler.num_steps - 1, -1, -1):
            timestep = torch.full((images.size(0),), step, device=images.device, dtype=torch.long)
            predicted_noise = model(images)
            images = scheduler.sample_prev_step(images, timestep, predicted_noise)
    return images


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ==================== Part 4: Load the Trained Model and Scheduler ====================
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {CHECKPOINT_PATH}. Run 1_train_simple_diffusion.py first."
        )
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)

    # TODO 1: load the saved model
    model = SimpleCNN(hidden_channels=checkpoint["hidden_channels"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # TODO 2: Initialize the scheduler using the parameters in the saved model
    scheduler = SimpleNoiseScheduler(
        num_steps=checkpoint["num_steps"],
        beta_start=checkpoint["beta_start"],
        beta_end=checkpoint["beta_end"],
        device=device,
    )
    print(
        f"Loaded model (hidden_channels={checkpoint['hidden_channels']}) and scheduler "
        f"(num_steps={checkpoint['num_steps']}, beta_start={checkpoint['beta_start']}, "
        f"beta_end={checkpoint['beta_end']})"
    )
    # ======================================================================================

    # ==================== Part 4: Generate 3 Starting Noise Images ====================
    start_noise = torch.randn(NUM_START_NOISES, 1, 28, 28, device=device)
    save_image(denormalize(start_noise), OUT_DIR / "starting_noise_3.png", nrow=3)

    # ==================== Part 4: Run Reverse Diffusion from 3 Start Points ====================
    generated_from_three = run_reverse_diffusion(model, scheduler, start_noise)
    save_image(denormalize(generated_from_three), OUT_DIR / "generated_from_3_noise.png", nrow=3)

    # ==================== Part 4: Generate a 3x3 Grid of Samples ====================
    grid_noise = torch.randn(GRID_SIZE * GRID_SIZE, 1, 28, 28, device=device)
    generated_grid = run_reverse_diffusion(model, scheduler, grid_noise)
    save_image(denormalize(generated_grid), OUT_DIR / "generated_grid_3x3.png", nrow=GRID_SIZE)

    print(f"Saved starting noise images to: {OUT_DIR / 'starting_noise_3.png'}")
    print(f"Saved generated images from 3 start points to: {OUT_DIR / 'generated_from_3_noise.png'}")
    print(f"Saved 3x3 generated grid to: {OUT_DIR / 'generated_grid_3x3.png'}")


if __name__ == "__main__":
    main()

# --------------------------------
# Made entirely by Github Copilot
# --------------------------------

import argparse
import random
from pathlib import Path

import torch
import torchaudio

from utils.audio_restoration.denoising_utils import (
    add_noise_with_gain,
    get_noise_gain_for_snr,
)


INPUT_AUDIO = "/home/leonardo.barreto/Documents/pesquisa/mestrado/audiodiff-restoration-project/audio-examples/unconditional_4.wav"
OUTPUT_AUDIO = "/home/leonardo.barreto/Documents/pesquisa/mestrado/audiodiff-restoration-project/audio-examples/panel-1/noisy/unconditional_4.wav"
GRAMOPHONE_NOISE_DATASET = (
    "/home/leonardo.barreto/Documents/pesquisa/mestrado/audiodiff-restoration-project/"
    "datasets/noise-dataset/gramophone/test/no-fade"
)
NOISE_ADDING_MODE = "snr" #snr or gain
SNR_DB = 30.0 #only for snr mode
NOISE_GAIN = 1.0 #only for gain mode

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}


def load_mono_audio(path: Path) -> tuple[torch.Tensor, int]:
    audio, sample_rate = torchaudio.load(str(path))
    audio = torch.mean(audio, dim=0)
    return audio, sample_rate


def random_noise_section(
    noise_dataset: Path,
    input_length: int,
    input_sample_rate: int,
    seed: int | None,
) -> tuple[torch.Tensor, Path, int]:
    if seed is not None:
        random.seed(seed)

    noise_files = [
        path
        for path in noise_dataset.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    ]
    if not noise_files:
        raise FileNotFoundError(
            f"No supported audio files found in noise dataset: {noise_dataset}"
        )

    random.shuffle(noise_files)
    for noise_path in noise_files:
        noise, noise_sample_rate = load_mono_audio(noise_path)
        if noise_sample_rate != input_sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=noise_sample_rate,
                new_freq=input_sample_rate,
            )
            noise = resampler(noise)

        if noise.shape[-1] >= input_length:
            start = random.randint(0, noise.shape[-1] - input_length)
            return noise[start : start + input_length], noise_path, start

    raise RuntimeError(
        f"No noise file in {noise_dataset} is long enough for "
        f"{input_length} samples at {input_sample_rate} Hz"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inject a random 78rpm gramophone noise section into an audio file."
    )
    parser.add_argument("input_audio", nargs="?", default=INPUT_AUDIO)
    parser.add_argument("output_audio", nargs="?", default=OUTPUT_AUDIO)
    parser.add_argument(
        "--noise-dataset",
        default=GRAMOPHONE_NOISE_DATASET,
        help="Directory containing gramophone noise samples.",
    )
    parser.add_argument(
        "--mode",
        choices=("snr", "gain"),
        default=NOISE_ADDING_MODE,
        help="Noise specification mode.",
    )
    parser.add_argument(
        "--snr",
        type=float,
        default=SNR_DB,
        help="Desired SNR in dB, used in SNR mode.",
    )
    parser.add_argument(
        "--gain",
        type=float,
        default=NOISE_GAIN,
        help="Noise gain G, used in gain mode.",
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_audio:
        raise ValueError("Set INPUT_AUDIO or provide an input audio path.")
    if not args.output_audio:
        raise ValueError("Set OUTPUT_AUDIO or provide an output audio path.")

    input_path = Path(args.input_audio).expanduser()
    output_path = Path(args.output_audio).expanduser()
    noise_dataset = Path(args.noise_dataset).expanduser()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input audio file not found: {input_path}")
    if not noise_dataset.is_dir():
        raise FileNotFoundError(f"Noise dataset directory not found: {noise_dataset}")

    audio, sample_rate = load_mono_audio(input_path)
    noise, noise_path, noise_start = random_noise_section(
        noise_dataset,
        audio.shape[-1],
        sample_rate,
        args.seed,
    )

    if args.mode == "snr":
        noise_energy = torch.sum(torch.pow(noise, 2))
        if noise_energy > 0:
            gain = float(
                get_noise_gain_for_snr(audio, noise, args.snr).detach().cpu()
            )
        else:
            gain = 0.0
    else:
        gain = args.gain

    noisy_audio = add_noise_with_gain(audio, noise, gain)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(output_path), noisy_audio.unsqueeze(0), sample_rate)

    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Noise sample: {noise_path}")
    print(f"Noise section start: {noise_start} samples")
    print(f"Noise mode: {args.mode}")
    print(f"Noise gain: {gain}")
    if args.mode == "snr":
        print(f"Requested SNR: {args.snr} dB")


if __name__ == "__main__":
    main()

"""Schritt 2: Gesang und Instrumental mit Demucs trennen.

Gerechnet wird auf einer NVIDIA-Grafikkarte (CUDA), wenn die passende PyTorch-Fassung
installiert ist, sonst auf der CPU. Schlaegt die Grafikkarte fehl, etwa weil der
Grafikspeicher nicht reicht, wird auf der CPU neu gerechnet.

htdemucs_ft ist ein Verbund aus vier Modellen, von denen laut Gewichtsmatrix
genau eines den Gesang liefert. Fuer Karaoke reicht dieses eine Modell:

    Gesang       = Ausgabe des Gesangs-Modells
    Instrumental = Original minus Gesang

Das spart drei von vier Durchlaeufen, und Gesang + Instrumental ergeben
zusammen wieder exakt das Original (wichtig fuer den Regler "Gesang dazumischen").
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path

from .ffmpeg import read_wav, write_wav
from .interfaces import Progress, SeparationInfo

log = logging.getLogger(__name__)


def pick_device(preference: str = "auto") -> str:
    import torch

    if preference != "auto":
        return preference
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def free_torch_memory() -> None:
    """Gibt den von torch belegten GPU-Speicher wieder frei."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def vocal_models(bag) -> list[tuple[object, float]]:
    """Waehlt aus einem Modell-Verbund die Modelle, die zum Gesang beitragen.

    Rueckgabe: Liste aus (Modell, Gewicht fuer die Quelle "vocals").
    """
    from demucs.apply import BagOfModels

    if not isinstance(bag, BagOfModels):
        return [(bag, 1.0)]
    index = bag.sources.index("vocals")
    selected = [
        (model, float(weights[index]))
        for model, weights in zip(bag.models, bag.weights)
        if float(weights[index]) > 0
    ]
    if not selected:
        raise RuntimeError("Das Demucs-Modell enthält keine Gesangs-Quelle.")
    return selected


class DemucsSeparator:
    def __init__(self, model_name: str = "htdemucs_ft", device: str = "auto"):
        self.model_name = model_name
        self.device_preference = device

    def separate(
        self, wav_path: Path, vocals_out: Path, instrumental_out: Path, progress: Progress
    ) -> SeparationInfo:
        import torch
        from demucs.pretrained import get_model

        audio, rate = read_wav(wav_path)
        mix = torch.from_numpy(audio)
        device = pick_device(self.device_preference)
        note = ""
        bag = get_model(self.model_name)
        try:
            models = vocal_models(bag)
            if rate != models[0][0].samplerate or mix.shape[0] != models[0][0].audio_channels:
                raise RuntimeError(
                    f"Demucs erwartet {models[0][0].samplerate} Hz mit "
                    f"{models[0][0].audio_channels} Kanälen, die Datei hat {rate} Hz "
                    f"mit {mix.shape[0]} Kanälen."
                )
            try:
                vocals = self._run(models, mix, device, progress)
            except (RuntimeError, NotImplementedError) as exc:
                if device == "cpu":
                    raise
                # Ausweichloesung: z. B. wenn der Grafikspeicher nicht reicht
                log.warning("Demucs auf %s fehlgeschlagen (%s), weiche auf die CPU aus.", device, exc)
                note = f"{device} fehlgeschlagen, auf CPU gerechnet: {str(exc)[:200]}"
                free_torch_memory()
                device = "cpu"
                vocals = self._run(models, mix, device, progress)
            instrumental = mix - vocals
            write_wav(vocals_out, vocals.numpy(), rate)
            write_wav(instrumental_out, instrumental.numpy(), rate)
        finally:
            # Modell entladen, bevor der naechste Schritt sein Modell laedt
            models = None
            del bag
            free_torch_memory()
        return SeparationInfo(device=device, note=note)

    @staticmethod
    def _run(models, mix, device: str, progress: Progress):
        """Rechnet die Gesangsspur. `mix` hat die Form (Kanaele, Samples)."""
        import torch
        from demucs.apply import apply_model

        # Normalisierung wie im Demucs-Kommandozeilenprogramm
        ref = mix.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        normalized = (mix - mean) / std

        total_weight = sum(weight for _, weight in models)
        vocals = torch.zeros_like(mix)
        for number, (model, weight) in enumerate(models):
            segment_samples = int(model.samplerate * float(model.segment))
            stride = int(0.75 * segment_samples)  # overlap = 0.25
            shifted_length = mix.shape[-1] + int(0.5 * model.samplerate)  # shifts = 1
            total_segments = max(1, len(range(0, shifted_length, stride)))
            done = 0

            def on_segment(info: dict, number=number, total_segments=total_segments) -> None:
                nonlocal done
                if info.get("state") == "end":
                    done += 1
                    fraction = (number + min(done / total_segments, 1.0)) / len(models)
                    progress(min(fraction, 1.0))

            with torch.no_grad():
                out = apply_model(
                    model, normalized[None], shifts=1, split=True, overlap=0.25,
                    progress=False, device=device, callback=on_segment,
                )
            index = model.sources.index("vocals")
            vocals += out[0, index].to("cpu") * (weight / total_weight)
            del out
            model.to("cpu")
        return vocals * std + mean

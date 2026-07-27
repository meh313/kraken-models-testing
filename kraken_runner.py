"""Run Kraken ATR workflows via the CLI."""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

KRAKEN_BIN = os.environ.get("KRAKEN_BIN", shutil.which("kraken") or "kraken")
HTRMOPO_DIR = Path.home() / ".local" / "share" / "htrmopo"
DOI_RE = re.compile(r"^10\.\d{4,9}/zenodo\.\d+$")

RTL_TEXT_DIRECTIONS = frozenset({"horizontal-rl", "vertical-rl"})

# Keep each Kraken subprocess single-threaded on CPU-only hosts.
CPU_SUBPROCESS_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
KRAKEN_DEVICE_FLAGS = ["-d", "cpu"]
OCR_CPU_FLAGS = ["--num-line-workers", "0", "-B", "1"]


def _kraken_cmd(*parts: str) -> list[str]:
    return [KRAKEN_BIN, *KRAKEN_DEVICE_FLAGS, *parts]


def ocr_bidi_flags(text_direction: str) -> list[str]:
    """Kraken OCR emits visual order by default; RTL needs explicit BiDi reorder."""
    if text_direction in RTL_TEXT_DIRECTIONS:
        return ["--reorder", "--base-dir", "R"]
    if text_direction in {"horizontal-lr", "vertical-lr"}:
        return ["--reorder", "--base-dir", "L"]
    return ["--reorder"]


class WorkflowResult(NamedTuple):
    log: str
    seg_json: str
    transcription: str
    overlay_path: str | None
    seg_path: str | None
    text_path: str | None


class ModelOcrResult(NamedTuple):
    label: str
    model_ref: str
    transcription: str
    log: str


class WorkbenchResult(NamedTuple):
    log: str
    overlay_path: str | None
    seg_path: str | None
    results: list[ModelOcrResult]


def terminal_log(message: str) -> None:
    """Mirror workflow logs to the server terminal."""
    text = message.rstrip()
    if text:
        print(text, flush=True)


def _record_log(logs: list[str], message: str) -> None:
    logs.append(message)
    terminal_log(message)


def _run(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    env = os.environ.copy()
    env.update(CPU_SUBPROCESS_ENV)
    terminal_log(f"$ {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    chunks = []
    if proc.stdout.strip():
        chunks.append(proc.stdout.strip())
    if proc.stderr.strip():
        chunks.append(proc.stderr.strip())
    output = "\n".join(chunks)
    if output:
        terminal_log(output)
    if proc.returncode != 0:
        terminal_log(f"[kraken exit {proc.returncode}]")
    return proc.returncode, output


MODEL_GLOBS = ("*.mlmodel", "*.safetensors")


def _first_model_in_dir(model_dir: Path) -> str | None:
    for pattern in MODEL_GLOBS:
        models = sorted(model_dir.glob(pattern))
        if models:
            return str(models[0])
    return None


def _model_from_kraken_output(output: str) -> str | None:
    for line in output.splitlines():
        if "Model dir:" not in line:
            continue
        tail = line.split("Model dir:", 1)[1].strip()
        model_dir = Path(tail.split(" ", 1)[0])
        match = re.search(r"\(model files:\s*([^)]+)\)", line)
        if match:
            for name in (part.strip() for part in match.group(1).split(",")):
                candidate = model_dir / name
                if candidate.is_file():
                    return str(candidate)
        return _first_model_in_dir(model_dir)
    return None


def _find_cached_model(name: str) -> str | None:
    if not HTRMOPO_DIR.exists():
        return None
    for model_dir in HTRMOPO_DIR.iterdir():
        if not model_dir.is_dir():
            continue
        for pattern in MODEL_GLOBS:
            for candidate in model_dir.glob(pattern):
                if candidate.name == name or candidate.stem == name:
                    return str(candidate)
    return None


def _find_cached_model_by_doi(doi: str) -> str | None:
    if not HTRMOPO_DIR.exists():
        return None
    for model_dir in HTRMOPO_DIR.iterdir():
        if not model_dir.is_dir():
            continue
        readme = model_dir / "README.md"
        if readme.is_file() and f"id: {doi}" in readme.read_text(encoding="utf-8"):
            resolved = _first_model_in_dir(model_dir)
            if resolved:
                return resolved
    return None


def resolve_model(model_ref: str, download: bool = True) -> tuple[str | None, str]:
    """Resolve a model DOI, path, or filename to a usable Kraken model reference."""
    ref = (model_ref or "").strip()
    if not ref:
        return None, "No model specified."

    path = Path(ref).expanduser()
    if path.is_file():
        return str(path), f"Using model file: {path}"

    if path.is_dir():
        candidates = []
        for pattern in MODEL_GLOBS:
            candidates.extend(sorted(path.glob(pattern)))
        if len(candidates) == 1:
            return str(candidates[0]), f"Using model file: {candidates[0]}"
        if candidates:
            names = ", ".join(p.name for p in candidates[:5])
            return None, f"Directory contains multiple models: {names}"

    if DOI_RE.match(ref):
        if download:
            code, output = _run([KRAKEN_BIN, "get", ref])
            if code != 0:
                return None, f"Failed to download model {ref}:\n{output}"
            resolved = _model_from_kraken_output(output)
            if resolved:
                return resolved, f"Resolved DOI {ref} -> {resolved}"
        cached = _find_cached_model_by_doi(ref) or _find_cached_model(ref)
        if cached:
            return cached, f"Using cached model for {ref}: {cached}"
        return None, f"Model {ref} is not cached. Run `kraken get {ref}` first."

    cached = _find_cached_model(ref)
    if cached:
        return cached, f"Found cached model: {cached}"

    return ref, f"Using model reference: {ref}"


def download_model(model_ref: str) -> str:
    ref = (model_ref or "").strip()
    if not ref:
        return "Enter a model DOI or path to download."
    if not DOI_RE.match(ref):
        return "Download expects a Zenodo DOI (e.g. 10.5281/zenodo.10592716)."
    code, output = _run([KRAKEN_BIN, "get", ref])
    if code != 0:
        return f"Download failed:\n{output}"
    resolved, note = resolve_model(ref, download=False)
    return f"{output}\n{note}" + (f"\nPath: {resolved}" if resolved else "")


def run_segmentation(
    image_path: str,
    *,
    use_baseline: bool,
    text_direction: str,
    segment_model: str,
    work_dir: Path,
) -> tuple[Path, list[str]]:
    """Segment a page image; returns path to segmentation JSON and log lines."""
    image = Path(image_path)
    if not image.is_file():
        raise FileNotFoundError(f"Image not found: {image}")

    work_dir.mkdir(parents=True, exist_ok=True)
    logs: list[str] = []
    seg_path = work_dir / f"{image.stem}_seg.json"

    segment_cmd = _kraken_cmd("-i", str(image), str(seg_path))
    _append_segment_step(
        segment_cmd,
        use_baseline=use_baseline,
        text_direction=text_direction,
        segment_model=segment_model,
        logs=logs,
    )

    code, output = _run(segment_cmd)
    logs.append(f"$ {' '.join(segment_cmd)}\n{output}")
    if code != 0 or not seg_path.is_file():
        raise RuntimeError("\n\n".join(logs))
    return seg_path, logs


def _append_segment_step(
    cmd: list[str],
    *,
    use_baseline: bool,
    text_direction: str,
    segment_model: str,
    logs: list[str],
) -> None:
    cmd.append("segment")
    if use_baseline:
        cmd.append("-bl")
    else:
        cmd.append("-x")
    if text_direction:
        cmd.extend(["-d", text_direction])

    seg_model_ref = (segment_model or "").strip()
    if seg_model_ref:
        resolved_seg, note = resolve_model(seg_model_ref, download=DOI_RE.match(seg_model_ref) is not None)
        _record_log(logs, note)
        if not resolved_seg:
            raise RuntimeError("\n\n".join(logs))
        cmd.extend(["-i", resolved_seg])


def run_ocr_recognition(
    image_path: str,
    *,
    ocr_model: str,
    use_baseline: bool,
    text_direction: str,
    segment_model: str,
    work_dir: Path,
    output_stem: str | None = None,
) -> tuple[str, list[str]]:
    """Run segmentation + OCR in one Kraken chain; returns transcription and log lines."""
    image = Path(image_path)
    stem = output_stem or image.stem
    text_path = work_dir / f"{stem}.txt"
    logs: list[str] = []

    ocr_model_ref, note = resolve_model(ocr_model, download=True)
    _record_log(logs, note)
    if not ocr_model_ref:
        raise RuntimeError("\n\n".join(logs + ["OCR model is required for recognition."]))

    ocr_cmd = _kraken_cmd("-i", str(image), str(text_path))
    _append_segment_step(
        ocr_cmd,
        use_baseline=use_baseline,
        text_direction=text_direction,
        segment_model=segment_model,
        logs=logs,
    )
    ocr_cmd.extend(["ocr", "-m", ocr_model_ref, *OCR_CPU_FLAGS])
    ocr_cmd.extend(ocr_bidi_flags(text_direction))

    code, output = _run(ocr_cmd)
    logs.append(f"$ {' '.join(ocr_cmd)}\n{output}")
    if code != 0:
        raise RuntimeError("\n\n".join(logs))
    transcription = text_path.read_text(encoding="utf-8") if text_path.is_file() else ""
    return transcription, logs


def _render_overlay(image: Path, seg_path: Path, overlay_path: Path, logs: list[str]) -> str | None:
    try:
        from visualize import visualize_segmentation

        visualize_segmentation(image, seg_path, overlay_path)
        return str(overlay_path)
    except Exception as exc:
        logs.append(f"Overlay rendering failed: {exc}")
        terminal_log(f"Overlay rendering failed: {exc}")
        return None


def run_workbench(
    image_path: str,
    ocr_models: list[tuple[str, str]],
    *,
    use_baseline: bool,
    text_direction: str,
    segment_model: str,
    work_dir: Path | None = None,
    progress=None,
) -> WorkbenchResult:
    """Segment once, then run OCR with each selected model for side-by-side comparison."""
    image = Path(image_path)
    if not image.is_file():
        raise FileNotFoundError(f"Image not found: {image}")
    if not ocr_models:
        raise ValueError("Select at least one recognition model.")

    work_dir = work_dir or Path(tempfile.mkdtemp(prefix="kraken_workbench_"))
    work_dir.mkdir(parents=True, exist_ok=True)

    logs: list[str] = []
    seg_path, seg_logs = run_segmentation(
        image_path,
        use_baseline=use_baseline,
        text_direction=text_direction,
        segment_model=segment_model,
        work_dir=work_dir,
    )
    logs.extend(seg_logs)

    overlay_path = work_dir / f"{image.stem}_overlay.png"
    overlay_file = _render_overlay(image, seg_path, overlay_path, logs)

    results: list[ModelOcrResult] = []
    total = len(ocr_models)
    for index, (label, model_ref) in enumerate(ocr_models):
        if progress is not None:
            progress(
                (index, total),
                desc=f"OCR {index + 1}/{total} (sequential, CPU): {label[:50]}…",
            )
        model_logs: list[str] = []
        try:
            safe_stem = re.sub(r"[^\w.-]+", "_", label)[:80]
            transcription, model_logs = run_ocr_recognition(
                image_path,
                ocr_model=model_ref,
                use_baseline=use_baseline,
                text_direction=text_direction,
                segment_model=segment_model,
                work_dir=work_dir,
                output_stem=f"{image.stem}_{safe_stem}",
            )
        except Exception as exc:
            transcription = f"[ERROR] {exc}"
            model_logs.append(str(exc))
        logs.extend(model_logs)
        results.append(
            ModelOcrResult(
                label=label,
                model_ref=model_ref,
                transcription=transcription,
                log="\n\n".join(model_logs),
            )
        )
        gc.collect()

    if progress is not None:
        progress((total, total), desc="Done")

    return WorkbenchResult(
        log="\n\n".join(logs),
        overlay_path=overlay_file,
        seg_path=str(seg_path),
        results=results,
    )


def run_workflow(
    image_path: str,
    *,
    run_ocr: bool,
    use_baseline: bool,
    text_direction: str,
    segment_model: str,
    ocr_model: str,
    work_dir: Path | None = None,
) -> WorkflowResult:
    image = Path(image_path)
    if not image.is_file():
        raise FileNotFoundError(f"Image not found: {image}")

    work_dir = work_dir or Path(tempfile.mkdtemp(prefix="kraken_workflow_"))
    work_dir.mkdir(parents=True, exist_ok=True)

    logs: list[str] = []
    text_path = work_dir / f"{image.stem}.txt"
    overlay_path = work_dir / f"{image.stem}_overlay.png"

    seg_path, seg_logs = run_segmentation(
        image_path,
        use_baseline=use_baseline,
        text_direction=text_direction,
        segment_model=segment_model,
        work_dir=work_dir,
    )
    logs.extend(seg_logs)
    seg_text = seg_path.read_text(encoding="utf-8")
    transcription = ""

    if run_ocr:
        transcription, ocr_logs = run_ocr_recognition(
            image_path,
            ocr_model=ocr_model,
            use_baseline=use_baseline,
            text_direction=text_direction,
            segment_model=segment_model,
            work_dir=work_dir,
        )
        logs.extend(ocr_logs)
    else:
        text_path = None

    overlay_file = _render_overlay(image, seg_path, overlay_path, logs)

    try:
        pretty_seg = json.dumps(json.loads(seg_text), indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        pretty_seg = seg_text

    return WorkflowResult(
        log="\n\n".join(logs),
        seg_json=pretty_seg,
        transcription=transcription,
        overlay_path=overlay_file,
        seg_path=str(seg_path),
        text_path=str(text_path) if text_path else None,
    )

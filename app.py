#!/usr/bin/env python3
"""Gradio UI for Kraken segmentation + OCR workflows."""

from __future__ import annotations

import gc
import re
import shutil
import tempfile
import traceback
from pathlib import Path

import gradio as gr

from kraken_runner import (
    RTL_TEXT_DIRECTIONS,
    ModelOcrResult,
    download_model,
    run_ocr_recognition,
    run_segmentation,
    run_workflow,
    terminal_log,
)

# Recognition models from `kraken list`.
# kind: HTR = handwritten, OCR = printed/typewritten, Both = mixed training.
RECOGNITION_MODELS: list[dict[str, str]] = [
    # Arabic / Arabic-script / related prints
    {
        "language": "Arabic",
        "name": "Printed Arabic Base Model Trained on the OpenITI Corpus",
        "doi": "10.5281/zenodo.7050296",
        "kind": "OCR",
    },
    {
        "language": "Arabic-Script (multi)",
        "name": "Printed Arabic-Script Base Model Trained on the OpenITI Corpus",
        "doi": "10.5281/zenodo.7050270",
        "kind": "OCR",
    },
    {
        "language": "Ottoman Turkish",
        "name": "Printed Ottoman Base Model Trained on the OpenITI Corpus",
        "doi": "10.5281/zenodo.7050342",
        "kind": "OCR",
    },
    {
        "language": "Persian",
        "name": "Printed Persian Base Model Trained on the OpenITI Corpus",
        "doi": "10.5281/zenodo.7051644",
        "kind": "OCR",
    },
    {
        "language": "Urdu",
        "name": "Printed Urdu Base Model Trained on the OpenITI Corpus",
        "doi": "10.5281/zenodo.14585602",
        "kind": "OCR",
    },
    {
        "language": "Syriac",
        "name": "Experimental printed syriac model",
        "doi": "10.5281/zenodo.8425684",
        "kind": "OCR",
    },
    # English
    {
        "language": "English",
        "name": "A generalized model for English printed text",
        "doi": "10.5281/zenodo.2577813",
        "kind": "OCR",
    },
    # French
    {
        "language": "French",
        "name": "CATMuS-Print (Large, 2024-01-30) - Diachronic model for French prints and other languages",
        "doi": "10.5281/zenodo.10592716",
        "kind": "OCR",
    },
    {
        "language": "French",
        "name": "CATMuS-Print (Small, 2024-01-30) - Diachronic model for French prints and other languages",
        "doi": "10.5281/zenodo.10602307",
        "kind": "OCR",
    },
    {
        "language": "French",
        "name": "CATMuS-Print (Tiny, 2024-01-31) - Diachronic model for French prints and other languages",
        "doi": "10.5281/zenodo.10602357",
        "kind": "OCR",
    },
    {
        "language": "French",
        "name": "Gallicorpora+ ancient prints (Litterature)",
        "doi": "10.5281/zenodo.7410529",
        "kind": "OCR",
    },
    {
        "language": "French",
        "name": "LECTAUREP Contemporary French Model (Administration)",
        "doi": "10.5281/zenodo.6542744",
        "kind": "HTR",
    },
    {
        "language": "French",
        "name": "McCATMuS - Transcription model for handwritten, printed and typewritten documents from the 16th century to the 21st century",
        "doi": "10.5281/zenodo.13788177",
        "kind": "Both",
    },
    {
        "language": "French",
        "name": "Model train on openly licensed data from HTR-United from the 17th century to the 21st were used.",
        "doi": "10.5281/zenodo.10886224",
        "kind": "HTR",
    },
    {
        "language": "French",
        "name": "Model train on openly licensed data from HTR-United. All French manuscript data from the 17th century to the 21st were used (72k lines).",
        "doi": "10.5281/zenodo.6657809",
        "kind": "HTR",
    },
    {
        "language": "French",
        "name": "Model train on openly licensed data from HTR-United. All French manuscript data from the 17th century to the 21st were used.",
        "doi": "10.5281/zenodo.10874058",
        "kind": "HTR",
    },
    {
        "language": "French",
        "name": "Model trained on all available data, from 8th to 16th century, from GalliCorpora, CREMMA Medieval and CREMMA Medieval Lat, as well as data from Eutyches, Caroline Minuscule, DecameronFR. Transcription guidelines: https://hal.archives-ouvertes.fr/hal-03697382",
        "doi": "10.5281/zenodo.7631619",
        "kind": "HTR",
    },
    {
        "language": "French",
        "name": "Transcription model for Lucien Peraire's handwriting (French, 20th century)",
        "doi": "10.5281/zenodo.8193498",
        "kind": "HTR",
    },
    {
        "language": "French",
        "name": "Transcription model for Paul d'Estournelles de Constant French typewritten letters (1914-1924)",
        "doi": "10.5281/zenodo.10556673",
        "kind": "OCR",
    },
    # German
    {
        "language": "German",
        "name": "Bastarda HTR model related to the Augustinian canonesses in Inzigkofen",
        "doi": "10.5281/zenodo.18207779",
        "kind": "HTR",
    },
    {
        "language": "German",
        "name": "Cursive HTR model related to the Augustinian canonesses in Inzigkofen",
        "doi": "10.5281/zenodo.18207767",
        "kind": "HTR",
    },
    {
        "language": "German",
        "name": "Fanny loves Wilhelm. HTR Model trained on letters and notes by Fanny Mendelssohn (Fanny Hensel)",
        "doi": "10.5281/zenodo.18207676",
        "kind": "HTR",
    },
    {
        "language": "German",
        "name": "HTR model for German manuscripts trained from several datasets",
        "doi": "10.5281/zenodo.7933463",
        "kind": "HTR",
    },
    {
        "language": "German",
        "name": "Textualis HTR model related to the Augustinian canonesses in Inzigkofen",
        "doi": "10.5281/zenodo.18207719",
        "kind": "HTR",
    },
    {
        "language": "German (Fraktur)",
        "name": "Fraktur model trained from enhanced Austrian Newspapers dataset",
        "doi": "10.5281/zenodo.7933402",
        "kind": "OCR",
    },
    {
        "language": "German (Fraktur)",
        "name": "OCR model for German prints trained from several datasets",
        "doi": "10.5281/zenodo.10519596",
        "kind": "OCR",
    },
    # Hebrew
    {
        "language": "Hebrew",
        "name": "Medieval Hebrew manuscripts in Ashkenazi bookhand",
        "doi": "10.5281/zenodo.5468478",
        "kind": "HTR",
    },
    {
        "language": "Hebrew",
        "name": "Medieval Hebrew manuscripts in Italian bookhand version 1.0",
        "doi": "10.5281/zenodo.5468573",
        "kind": "HTR",
    },
    {
        "language": "Hebrew",
        "name": "Medieval Hebrew manuscripts in Sephardi bookhand version 1.0",
        "doi": "10.5281/zenodo.5468665",
        "kind": "HTR",
    },
    {
        "language": "Hebrew",
        "name": "Medieval Hebrew manuscripts version 1.0",
        "doi": "10.5281/zenodo.5468286",
        "kind": "HTR",
    },
    # Japanese
    {
        "language": "Japanese",
        "name": "Kuzushiji",
        "doi": "10.5281/zenodo.13942714",
        "kind": "HTR",
    },
    # Latin / medieval
    {
        "language": "Latin",
        "name": "Latin Incunabula and Early Prints",
        "doi": "10.5281/zenodo.11113737",
        "kind": "OCR",
    },
    {
        "language": "Latin",
        "name": "Model trained on 11th century manuscripts to produce expanded transcription (Latin).",
        "doi": "10.5281/zenodo.13736584",
        "kind": "HTR",
    },
    {
        "language": "Latin",
        "name": "Model trained on 11th century manuscripts to produce graphematic transcription (Latin).",
        "doi": "10.5281/zenodo.13741957",
        "kind": "HTR",
    },
    {
        "language": "Latin / Medieval (multi)",
        "name": "CATMuS Medieval",
        "doi": "10.5281/zenodo.10066219",
        "kind": "HTR",
    },
    {
        "language": "Latin / Medieval (multi)",
        "name": "CATMuS Medieval 1.5.0",
        "doi": "10.5281/zenodo.12743230",
        "kind": "HTR",
    },
    {
        "language": "Latin / Old French",
        "name": "HTR Model - Medieval Latin and French 12th-15th c. expanded (no abbr.)",
        "doi": "10.5281/zenodo.7516057",
        "kind": "HTR",
    },
    {
        "language": "Latin / Old French",
        "name": "HTR Model - Medieval Latin and French 12th-15th c. with abbreviations (no expansion)",
        "doi": "10.5281/zenodo.7516310",
        "kind": "HTR",
    },
    {
        "language": "Latin / Old French",
        "name": "HTR model for documentary Latin and Old French medieval manuscripts (12th-15th)",
        "doi": "10.5281/zenodo.7547438",
        "kind": "HTR",
    },
    {
        "language": "Latin / Old French / Spanish",
        "name": "HTR model for documentary Latin, Old French and Spanish medieval manuscripts (11th-16th)",
        "doi": "10.5281/zenodo.10800223",
        "kind": "HTR",
    },
    {
        "language": "Old French",
        "name": "Cremma-Medieval Old French Model (Litterature)",
        "doi": "10.5281/zenodo.6669508",
        "kind": "HTR",
    },
    {
        "language": "Old Norse",
        "name": "HTR model for AM 305 fol (Járnsíða/Magnúsbók, Old Norse law, 13th c.)",
        "doi": "10.5281/zenodo.20529753",
        "kind": "HTR",
    },
]

MODALITY_CHOICES = ["All", "HTR", "OCR"]
ALL_LANGUAGES = "All languages"
CUSTOM_LANGUAGE = "Custom"
DEFAULT_MODALITY = "All"
DEFAULT_LANGUAGE = "French"
DEFAULT_MODEL = (
    "CATMuS-Print (Large, 2024-01-30) - Diachronic model for French prints and other languages"
)

RTL_LANGUAGES = {
    "Arabic",
    "Arabic-Script (multi)",
    "Hebrew",
    "Ottoman Turkish",
    "Persian",
    "Syriac",
    "Urdu",
}

TEXT_DIRECTIONS = [
    "horizontal-lr",
    "horizontal-rl",
    "vertical-lr",
    "vertical-rl",
]


def _kind_matches(kind: str, modality: str) -> bool:
    if modality == "All":
        return True
    if kind == "Both":
        return True
    return kind == modality


def filtered_models(modality: str, language: str | None = None) -> list[dict[str, str]]:
    rows = [m for m in RECOGNITION_MODELS if _kind_matches(m["kind"], modality)]
    if language and language != CUSTOM_LANGUAGE:
        rows = [m for m in rows if m["language"] == language]
    return rows


def languages_for_modality(modality: str) -> list[str]:
    langs = sorted({m["language"] for m in filtered_models(modality)})
    return langs + [CUSTOM_LANGUAGE]


def model_names(modality: str, language: str) -> list[str]:
    return [m["name"] for m in filtered_models(modality, language)]


def workbench_languages(modality: str) -> list[str]:
    return [ALL_LANGUAGES] + sorted({m["language"] for m in filtered_models(modality)})


def workbench_models(modality: str, language: str) -> list[dict[str, str]]:
    rows = filtered_models(modality)
    if language and language != ALL_LANGUAGES:
        rows = [m for m in rows if m["language"] == language]
    return rows


def model_choice_label(model: dict[str, str]) -> str:
    return f"[{model['language']} · {model['kind']}] {model['name']}"


def model_choice_labels(modality: str, language: str) -> list[str]:
    return [model_choice_label(m) for m in workbench_models(modality, language)]


def model_ref_from_label(label: str) -> str:
    if not label.startswith("[") or "] " not in label:
        return ""
    meta, name = label[1:].split("] ", 1)
    language = meta.split(" · ", 1)[0]
    for model in RECOGNITION_MODELS:
        if model["language"] == language and model["name"] == name:
            return model["doi"]
    return ""


def short_model_label(label: str, index: int, max_len: int = 32) -> str:
    name = label.split("] ", 1)[1] if "] " in label else label
    if len(name) > max_len:
        name = name[: max_len - 1] + "…"
    return f"M{index + 1}: {name}"


def format_line_by_line_table(results: list[ModelOcrResult]) -> tuple[list[str], list[list[str]]]:
    if not results:
        return ["#"], []
    headers = ["#"] + [short_model_label(item.label, index) for index, item in enumerate(results)]
    line_sets = [item.transcription.strip().splitlines() for item in results]
    max_lines = max((len(lines) for lines in line_sets), default=0)
    rows = [
        [str(line_no + 1)]
        + [line_set[line_no] if line_no < len(line_set) else "" for line_set in line_sets]
        for line_no in range(max_lines)
    ]
    return headers, rows


def format_model_summary(results: list[ModelOcrResult]) -> list[list[str]]:
    rows: list[list[str]] = []
    for item in results:
        text = item.transcription.strip()
        failed = text.startswith("[ERROR]")
        line_count = 0 if failed else len(text.splitlines())
        rows.append([short_model_label(item.label, len(rows)), "failed" if failed else "ok", line_count, len(text)])
    return rows


def format_per_model_text(results: list[ModelOcrResult]) -> str:
    blocks: list[str] = []
    for item in results:
        blocks.append(f"=== {item.label} ===\n{item.transcription.strip()}")
    return "\n\n".join(blocks)


def format_workbench_status(results: list[ModelOcrResult], total: int, phase: str) -> str:
    done = len(results)
    lines = [f"{phase} ({done}/{total} models complete)", ""]
    for index, item in enumerate(results):
        text = item.transcription.strip()
        failed = text.startswith("[ERROR]")
        line_count = 0 if failed else len(text.splitlines())
        status = "FAILED" if failed else f"{line_count} lines"
        lines.append(f"• {short_model_label(item.label, index)} — {status}")
    return "\n".join(lines)


def lookup_doi(language: str, model_name: str) -> str:
    for m in RECOGNITION_MODELS:
        if m["language"] == language and m["name"] == model_name:
            return m["doi"]
    return ""


def resolve_ocr_model(language: str, model_name: str, ocr_custom: str) -> str:
    """Custom DOI/path wins when filled; otherwise use language + model."""
    custom = (ocr_custom or "").strip()
    if custom:
        return custom
    if language == CUSTOM_LANGUAGE or not model_name:
        return ""
    return lookup_doi(language, model_name)


def _text_direction_update(language: str):
    if language in RTL_LANGUAGES:
        return gr.update(value="horizontal-rl")
    return gr.update(value="horizontal-lr")


def _selection_updates(modality: str, language: str | None = None, model_name: str | None = None):
    """Return language dropdown, model dropdown, text direction, custom DOI updates."""
    langs = languages_for_modality(modality)
    if language not in langs:
        language = langs[0] if langs else CUSTOM_LANGUAGE

    text_dir = _text_direction_update(language)

    if language == CUSTOM_LANGUAGE:
        return (
            gr.update(choices=langs, value=language),
            gr.update(choices=[], value=None, interactive=False),
            text_dir,
            gr.update(),
        )

    names = model_names(modality, language)
    if not names:
        # No models for this language under the modality filter — fall back.
        language = next((lang for lang in langs if lang != CUSTOM_LANGUAGE), CUSTOM_LANGUAGE)
        if language == CUSTOM_LANGUAGE:
            return (
                gr.update(choices=langs, value=CUSTOM_LANGUAGE),
                gr.update(choices=[], value=None, interactive=False),
                _text_direction_update(CUSTOM_LANGUAGE),
                gr.update(),
            )
        names = model_names(modality, language)
        text_dir = _text_direction_update(language)

    if model_name not in names:
        model_name = names[0]
    doi = lookup_doi(language, model_name)
    return (
        gr.update(choices=langs, value=language),
        gr.update(choices=names, value=model_name, interactive=True),
        text_dir,
        gr.update(value=doi),
    )


def on_modality_change(modality: str, language: str, model_name: str):
    return _selection_updates(modality, language, model_name)


def on_language_change(modality: str, language: str):
    return _selection_updates(modality, language)[1:]


def on_model_change(language: str, model_name: str):
    if language == CUSTOM_LANGUAGE or not model_name:
        return gr.update()
    return gr.update(value=lookup_doi(language, model_name))


def _save_upload(upload) -> str:
    if upload is None:
        raise gr.Error("Upload an image first.")
    src = Path(upload)
    if not src.is_file():
        raise gr.Error("Uploaded file is missing.")
    return str(src)


def on_download(language: str, model_name: str, ocr_custom: str) -> str:
    model = resolve_ocr_model(language, model_name, ocr_custom)
    if not model:
        return "Choose a language + model, or enter a DOI / model path."
    return download_model(model)


def on_workbench_filter_change(modality: str, language: str):
    langs = workbench_languages(modality)
    if language not in langs:
        language = langs[0]
    labels = model_choice_labels(modality, language)
    return (
        gr.update(choices=langs, value=language),
        gr.update(choices=labels, value=[]),
    )


def on_workbench_run(
    image,
    selected_labels: list[str],
    custom_models: str,
    use_baseline: bool,
    text_direction: str,
    segment_model: str,
    progress=gr.Progress(),
):
    image_path = _save_upload(image)
    ocr_models: list[tuple[str, str]] = []
    for label in selected_labels or []:
        model_ref = model_ref_from_label(label)
        if model_ref:
            ocr_models.append((label, model_ref))

    for line in (custom_models or "").splitlines():
        ref = line.strip()
        if ref:
            ocr_models.append((ref, ref))

    if not ocr_models:
        raise gr.Error("Select at least one model, or add custom DOIs/paths (one per line).")

    work_dir = Path(tempfile.mkdtemp(prefix="kraken_workbench_"))
    image_stem = Path(image_path).stem
    results: list[ModelOcrResult] = []
    all_logs: list[str] = []
    total = len(ocr_models)

    def _yield(phase: str, overlay_file, seg_file):
        headers, rows = format_line_by_line_table(results)
        return (
            overlay_file,
            gr.update(headers=headers, value=rows),
            format_model_summary(results),
            format_per_model_text(results),
            format_workbench_status(results, total, phase),
            "\n\n".join(all_logs),
            seg_file,
        )

    try:
        terminal_log(f"[workbench] Starting: {total} model(s) on {image_path}")
        progress((0, total), desc="Segmentation (shared)…")
        terminal_log("[workbench] Running shared segmentation…")
        seg_path, seg_logs = run_segmentation(
            image_path,
            use_baseline=use_baseline,
            text_direction=text_direction,
            segment_model=segment_model.strip(),
            work_dir=work_dir,
        )
        all_logs.extend(seg_logs)

        overlay_file: str | None = None
        try:
            from visualize import visualize_segmentation

            overlay_path = work_dir / f"{image_stem}_overlay.png"
            visualize_segmentation(Path(image_path), seg_path, overlay_path)
            overlay_file = str(overlay_path)
        except Exception as exc:
            all_logs.append(f"Overlay rendering failed: {exc}")
            terminal_log(f"Overlay rendering failed: {exc}")

        yield _yield("Segmentation done — running OCR", overlay_file, str(seg_path))

        for index, (label, model_ref) in enumerate(ocr_models):
            progress(
                (index, total),
                desc=f"OCR {index + 1}/{total} (sequential, CPU): {label[:50]}…",
            )
            terminal_log(f"[workbench] OCR {index + 1}/{total}: {label}")
            model_logs: list[str] = []
            try:
                safe_stem = re.sub(r"[^\w.-]+", "_", label)[:80]
                transcription, model_logs = run_ocr_recognition(
                    image_path,
                    ocr_model=model_ref,
                    use_baseline=use_baseline,
                    text_direction=text_direction,
                    segment_model=segment_model.strip(),
                    work_dir=work_dir,
                    output_stem=f"{image_stem}_{safe_stem}",
                )
            except Exception as exc:
                transcription = f"[ERROR] {exc}"
                model_logs.append(str(exc))
                terminal_log(f"[workbench] FAILED {label}: {exc}")
            all_logs.extend(model_logs)
            results.append(
                ModelOcrResult(
                    label=label,
                    model_ref=model_ref,
                    transcription=transcription,
                    log="\n\n".join(model_logs),
                )
            )
            gc.collect()
            yield _yield(f"OCR in progress", overlay_file, str(seg_path))

        progress((total, total), desc="Done")
        terminal_log(f"[workbench] Complete: {total} model(s)")
        yield _yield("Complete", overlay_file, str(seg_path))

    except Exception as exc:
        detail = traceback.format_exc()
        raise gr.Error(f"{exc}\n\n{detail}") from exc


def on_run(
    image,
    run_ocr: bool,
    use_baseline: bool,
    text_direction: str,
    segment_model: str,
    language: str,
    model_name: str,
    ocr_custom: str,
):
    image_path = _save_upload(image)
    ocr_model = resolve_ocr_model(language, model_name, ocr_custom)
    if run_ocr and not ocr_model:
        raise gr.Error("Choose a language + model, or enter a custom model DOI / path.")

    work_dir = Path(tempfile.mkdtemp(prefix="kraken_gradio_"))
    try:
        result = run_workflow(
            image_path,
            run_ocr=run_ocr,
            use_baseline=use_baseline,
            text_direction=text_direction,
            segment_model=segment_model.strip(),
            ocr_model=ocr_model,
            work_dir=work_dir,
        )
    except Exception as exc:
        detail = traceback.format_exc()
        raise gr.Error(f"{exc}\n\n{detail}") from exc

    overlay = result.overlay_path
    seg_file = result.seg_path
    text_file = result.text_path

    is_rtl = text_direction in RTL_TEXT_DIRECTIONS

    return (
        overlay,
        gr.update(value=result.transcription, rtl=is_rtl),
        result.log,
        seg_file,
        text_file,
    )


def build_app() -> gr.Blocks:
    default_langs = languages_for_modality(DEFAULT_MODALITY)
    default_names = model_names(DEFAULT_MODALITY, DEFAULT_LANGUAGE)
    default_doi = lookup_doi(DEFAULT_LANGUAGE, DEFAULT_MODEL)
    wb_langs = workbench_languages(DEFAULT_MODALITY)
    wb_labels = model_choice_labels(DEFAULT_MODALITY, DEFAULT_LANGUAGE)

    with gr.Blocks(title="Kraken ATR Workflow") as demo:
        gr.Markdown(
            """
            # Kraken ATR Workflow

            Upload a page image, run **segmentation** (layout / line detection), and optionally **OCR**.

            Based on the [Kraken getting started guide](https://kraken.re/main/getting_started.html).
            """
        )

        with gr.Tabs():
            with gr.Tab("Workflow"):
                with gr.Row():
                    with gr.Column(scale=1):
                        image = gr.Image(type="filepath", label="Page image", sources=["upload", "clipboard"])
                        run_ocr = gr.Checkbox(value=True, label="Run OCR after segmentation")
                        use_baseline = gr.Checkbox(value=True, label="Use baseline segmenter (-bl)")
                        text_direction = gr.Dropdown(
                            choices=TEXT_DIRECTIONS,
                            value="horizontal-lr",
                            label="Text direction",
                        )
                        segment_model = gr.Textbox(
                            label="Segmentation model (optional)",
                            placeholder="Leave empty for default, or DOI / path",
                        )
                        model_modality = gr.Dropdown(
                            choices=MODALITY_CHOICES,
                            value=DEFAULT_MODALITY,
                            label="Model type (HTR / OCR)",
                            info="HTR = handwritten · OCR = printed/typewritten · Both-trained models appear in either filter",
                        )
                        ocr_language = gr.Dropdown(
                            choices=default_langs,
                            value=DEFAULT_LANGUAGE,
                            label="Language",
                        )
                        ocr_model_name = gr.Dropdown(
                            choices=default_names,
                            value=DEFAULT_MODEL,
                            label="Model",
                        )
                        ocr_custom = gr.Textbox(
                            label="Custom model",
                            value=default_doi,
                            placeholder="DOI, .mlmodel path, or filename after kraken get",
                        )
                        with gr.Row():
                            download_btn = gr.Button("Download model", variant="secondary")
                            run_btn = gr.Button("Run workflow", variant="primary")
                        download_log = gr.Textbox(label="Model download log", lines=4)

                    with gr.Column(scale=1):
                        overlay = gr.Image(label="Segmentation overlay", type="filepath")
                        transcription = gr.Textbox(label="Transcription", lines=16)
                        run_log = gr.Textbox(label="Run log", lines=10)
                        with gr.Row():
                            seg_download = gr.File(label="Download segmentation JSON")
                            text_download = gr.File(label="Download transcription")

                model_modality.change(
                    on_modality_change,
                    inputs=[model_modality, ocr_language, ocr_model_name],
                    outputs=[ocr_language, ocr_model_name, text_direction, ocr_custom],
                )
                ocr_language.change(
                    on_language_change,
                    inputs=[model_modality, ocr_language],
                    outputs=[ocr_model_name, text_direction, ocr_custom],
                )
                ocr_model_name.change(
                    on_model_change,
                    inputs=[ocr_language, ocr_model_name],
                    outputs=[ocr_custom],
                )
                download_btn.click(
                    on_download,
                    inputs=[ocr_language, ocr_model_name, ocr_custom],
                    outputs=[download_log],
                )
                run_btn.click(
                    on_run,
                    inputs=[
                        image,
                        run_ocr,
                        use_baseline,
                        text_direction,
                        segment_model,
                        ocr_language,
                        ocr_model_name,
                        ocr_custom,
                    ],
                    outputs=[overlay, transcription, run_log, seg_download, text_download],
                )

                gr.Markdown(
                    """
                    **Tips**
                    - Filter by **HTR** (handwritten) or **OCR** (printed), then **language**, then **model**.
                    - Models tagged **Both** (e.g. McCATMuS) appear under either HTR or OCR.
                    - First run on a new model may download weights (`kraken get`).
                    - **Custom model** overrides the dropdowns when edited; choose **Custom** language to use that field alone.
                    - RTL languages set **horizontal-rl**; Kraken OCR uses `--reorder --base-dir R` automatically for RTL.
                    """
                )

            with gr.Tab("Model Workbench"):
                gr.Markdown(
                    """
                    Compare multiple recognition models on the **same page**.
                    Segmentation runs once; each selected model runs OCR on that layout so you can review outputs side by side.
                    """
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        wb_image = gr.Image(type="filepath", label="Page image", sources=["upload", "clipboard"])
                        wb_use_baseline = gr.Checkbox(value=True, label="Use baseline segmenter (-bl)")
                        wb_text_direction = gr.Dropdown(
                            choices=TEXT_DIRECTIONS,
                            value="horizontal-lr",
                            label="Text direction",
                        )
                        wb_segment_model = gr.Textbox(
                            label="Segmentation model (optional)",
                            placeholder="Leave empty for default, or DOI / path",
                        )
                        wb_modality = gr.Dropdown(
                            choices=MODALITY_CHOICES,
                            value=DEFAULT_MODALITY,
                            label="Model type (HTR / OCR)",
                        )
                        wb_language = gr.Dropdown(
                            choices=wb_langs,
                            value=DEFAULT_LANGUAGE,
                            label="Language filter",
                            info="Narrow the checklist, or choose **All languages**",
                        )
                        wb_models = gr.CheckboxGroup(
                            choices=wb_labels,
                            label="Models to compare",
                            info="Select one or more catalog models",
                        )
                        wb_custom = gr.Textbox(
                            label="Extra custom models",
                            placeholder="One DOI or path per line (optional)",
                            lines=3,
                        )
                        wb_run_btn = gr.Button("Run all selected models", variant="primary")

                    with gr.Column(scale=1):
                        wb_overlay = gr.Image(label="Segmentation overlay (shared)", type="filepath")
                        wb_line_table = gr.Dataframe(
                            headers=["#"],
                            label="Line-by-line comparison",
                            wrap=True,
                            interactive=False,
                        )
                        wb_summary = gr.Dataframe(
                            headers=["Model", "Status", "Lines", "Chars"],
                            label="Model summary",
                            wrap=True,
                            interactive=False,
                        )
                        wb_status = gr.Textbox(label="Progress", lines=6, interactive=False)
                        with gr.Accordion("Full transcriptions (per model)", open=False):
                            wb_per_model = gr.Textbox(label="All transcriptions", lines=16, interactive=False)
                        with gr.Accordion("Full run log (Kraken commands)", open=False):
                            wb_run_log = gr.Textbox(label="Run log", lines=12, interactive=False)
                        wb_seg_download = gr.File(label="Download segmentation JSON")

                wb_modality.change(
                    on_workbench_filter_change,
                    inputs=[wb_modality, wb_language],
                    outputs=[wb_language, wb_models],
                )
                wb_language.change(
                    on_workbench_filter_change,
                    inputs=[wb_modality, wb_language],
                    outputs=[wb_language, wb_models],
                )
                wb_run_btn.click(
                    on_workbench_run,
                    inputs=[
                        wb_image,
                        wb_models,
                        wb_custom,
                        wb_use_baseline,
                        wb_text_direction,
                        wb_segment_model,
                    ],
                    outputs=[
                        wb_overlay,
                        wb_line_table,
                        wb_summary,
                        wb_per_model,
                        wb_status,
                        wb_run_log,
                        wb_seg_download,
                    ],
                    concurrency_limit=1,
                    concurrency_id="kraken_workbench",
                )

                gr.Markdown(
                    """
                    **Workbench tips**
                    - Models run **one at a time** on CPU; results appear after each model finishes.
                    - Use **Line-by-line comparison** to review the same line across models side by side.
                    - **Model summary** shows line/char counts; expand accordions for full text or Kraken logs.
                    - Segmentation is shared — only OCR differs per model.
                    """
                )

    return demo


def main() -> None:
    if not shutil.which("kraken"):
        raise SystemExit("kraken CLI not found. Install with: pipx install kraken")
    demo = build_app()
    demo.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()

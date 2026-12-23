"""FastAPI inference service for EVR multi-reference image editing.

Exposes:
- GET  /health       Health & readiness probe (model name, LoRA status, busy flag)
- POST /api/v1/edit  Multipart endpoint accepting image_1, image_2, and prompt,
                     returning Base vs. EVR edited PNGs encoded as base64 JSON.

Concurrency is serialized with an asyncio.Lock (concurrency=1) so a single GPU
never hits OOM under concurrent requests, while inference runs in a worker
thread so /health remains responsive.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Protocol

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

log = logging.getLogger(__name__)

ALLOWED_FORMATS = {"JPEG", "PNG"}
DEFAULT_MAX_IMAGE_BYTES = 10 * 1024 * 1024
DEFAULT_SEED = 18
DEFAULT_STEPS = 20
DEFAULT_TRUE_CFG_SCALE = 4.0
DEFAULT_GUIDANCE_SCALE = 1.0


@dataclass(frozen=True)
class EvrServiceConfig:
    base_model_path: str = "./ckpt/Qwen-Image-Edit"
    lora_path: str | None = "./ckpt/checkpoint/lora"
    device: str = "cuda"
    dtype: str = "bfloat16"
    model_name: str | None = None
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES
    true_cfg_scale: float = DEFAULT_TRUE_CFG_SCALE
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE

    @classmethod
    def from_env(cls) -> EvrServiceConfig:
        raw_lora = os.getenv("EVR_LORA_PATH", "./ckpt/checkpoint/lora").strip()
        return cls(
            base_model_path=os.getenv("EVR_BASE_MODEL_PATH", "./ckpt/Qwen-Image-Edit"),
            lora_path=raw_lora or None,
            device=os.getenv("EVR_DEVICE", "cuda"),
            dtype=os.getenv("EVR_DTYPE", "bfloat16"),
            model_name=os.getenv("EVR_MODEL_NAME") or None,
            max_image_bytes=int(os.getenv("EVR_MAX_IMAGE_BYTES", str(DEFAULT_MAX_IMAGE_BYTES))),
            true_cfg_scale=float(os.getenv("EVR_TRUE_CFG_SCALE", str(DEFAULT_TRUE_CFG_SCALE))),
            guidance_scale=float(os.getenv("EVR_GUIDANCE_SCALE", str(DEFAULT_GUIDANCE_SCALE))),
        )


@dataclass(frozen=True)
class EditRunResult:
    edited_png_bytes: bytes
    base_png_bytes: bytes | None
    elapsed_seconds: float


class EvrEngine(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def lora_loaded(self) -> bool: ...

    def load(self) -> None: ...

    def edit(
        self,
        *,
        image_1: Image.Image,
        image_2: Image.Image,
        prompt: str,
        seed: int,
        num_inference_steps: int,
        compare_base: bool,
    ) -> EditRunResult: ...


class HealthResponse(BaseModel):
    status: str
    model: str
    lora_loaded: bool
    busy: bool


class EditResponse(BaseModel):
    model: str
    prompt: str
    seed: int
    steps: int
    elapsed_seconds: float
    media_type: str = "image/png"
    edited_image_base64: str
    base_image_base64: str | None = None


def _pil_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _decode_uploaded_image(raw_bytes: bytes, label: str, max_bytes: int) -> Image.Image:
    if not raw_bytes:
        raise HTTPException(status_code=422, detail=f"{label} is empty.")
    if len(raw_bytes) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise HTTPException(
            status_code=422,
            detail=f"{label} exceeds maximum size limit ({max_mb} MB).",
        )
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail=f"{label} must be a JPEG or PNG image (got {img.format}).",
                )
            oriented = ImageOps.exif_transpose(img)
            return oriented.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"{label} could not be decoded as a valid image.",
        ) from exc


class DiffusersEvrEngine:
    """Single-GPU Qwen-Image-Edit-2509 + EVR LoRA engine.

    When `compare_base=True` and LoRA is loaded, reuses the single resident
    pipeline via PEFT's `disable_adapter()` context manager so Base and EVR
    share the exact same seed with zero extra VRAM overhead.
    """

    def __init__(self, config: EvrServiceConfig, *, pipeline: Any | None = None) -> None:
        self._config = config
        self._pipeline = pipeline
        self._lora_loaded = bool(config.lora_path) and pipeline is not None

    @property
    def lora_loaded(self) -> bool:
        return self._lora_loaded

    @property
    def model_name(self) -> str:
        if self._config.model_name:
            return self._config.model_name
        return (
            "Qwen-Image-Edit-2509 + EVR LoRA"
            if self._lora_loaded
            else "Qwen-Image-Edit-2509"
        )

    def load(self) -> None:
        if self._pipeline is not None:
            return

        import torch
        from diffusers import QwenImageEditPlusPipeline
        from peft import PeftModel

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self._config.dtype.lower(), torch.bfloat16)

        log.info("Loading base pipeline from %s (%s)", self._config.base_model_path, torch_dtype)
        pipeline = QwenImageEditPlusPipeline.from_pretrained(
            self._config.base_model_path,
            torch_dtype=torch_dtype,
        )
        if self._config.lora_path:
            log.info("Loading EVR LoRA adapter from %s", self._config.lora_path)
            pipeline.transformer = PeftModel.from_pretrained(
                pipeline.transformer,
                self._config.lora_path,
            )
            self._lora_loaded = True
        else:
            self._lora_loaded = False

        pipeline.to(self._config.device)
        pipeline.set_progress_bar_config(disable=True)
        self._pipeline = pipeline
        log.info("EVR pipeline ready on %s (lora_loaded=%s)", self._config.device, self._lora_loaded)

    def _run_pipeline(
        self,
        *,
        image_1: Image.Image,
        image_2: Image.Image,
        prompt: str,
        seed: int,
        num_inference_steps: int,
    ) -> Image.Image:
        assert self._pipeline is not None
        import torch

        generator = torch.Generator(device="cpu").manual_seed(seed)
        inputs = {
            "image": [image_1, image_2],
            "prompt": prompt,
            "generator": generator,
            "true_cfg_scale": self._config.true_cfg_scale,
            "negative_prompt": "",
            "num_inference_steps": num_inference_steps,
            "guidance_scale": self._config.guidance_scale,
            "num_images_per_prompt": 1,
        }
        with torch.inference_mode():
            output = self._pipeline(**inputs)
            return output.images[0]

    def edit(
        self,
        *,
        image_1: Image.Image,
        image_2: Image.Image,
        prompt: str,
        seed: int,
        num_inference_steps: int,
        compare_base: bool,
    ) -> EditRunResult:
        if self._pipeline is None:
            raise RuntimeError("EVR pipeline is not loaded.")

        started = time.perf_counter()
        base_png_bytes: bytes | None = None

        if compare_base and self._lora_loaded:
            with self._pipeline.transformer.disable_adapter():
                base_image = self._run_pipeline(
                    image_1=image_1,
                    image_2=image_2,
                    prompt=prompt,
                    seed=seed,
                    num_inference_steps=num_inference_steps,
                )
            base_png_bytes = _pil_to_png_bytes(base_image)

        edited_image = self._run_pipeline(
            image_1=image_1,
            image_2=image_2,
            prompt=prompt,
            seed=seed,
            num_inference_steps=num_inference_steps,
        )
        edited_png_bytes = _pil_to_png_bytes(edited_image)
        elapsed = round(time.perf_counter() - started, 3)

        return EditRunResult(
            edited_png_bytes=edited_png_bytes,
            base_png_bytes=base_png_bytes,
            elapsed_seconds=elapsed,
        )


def create_app(
    *,
    engine: EvrEngine | None = None,
    config: EvrServiceConfig | None = None,
) -> FastAPI:
    resolved_config = config or EvrServiceConfig.from_env()
    resolved_engine = engine or DiffusersEvrEngine(resolved_config)
    inference_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await run_in_threadpool(resolved_engine.load)
        yield

    app = FastAPI(
        title="EVR Image Edit Service",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model=resolved_engine.model_name,
            lora_loaded=resolved_engine.lora_loaded,
            busy=inference_lock.locked(),
        )

    @app.post("/api/v1/edit", response_model=EditResponse)
    async def edit_image(
        image_1: UploadFile = File(...),
        image_2: UploadFile = File(...),
        prompt: str = Form(...),
        seed: int = Form(DEFAULT_SEED),
        num_inference_steps: int = Form(DEFAULT_STEPS),
        compare_base: bool = Form(True),
    ) -> EditResponse:
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise HTTPException(status_code=422, detail="prompt must not be empty.")
        if not (1 <= num_inference_steps <= 100):
            raise HTTPException(
                status_code=422,
                detail="num_inference_steps must be between 1 and 100.",
            )

        raw_1 = await image_1.read()
        raw_2 = await image_2.read()
        pil_1 = _decode_uploaded_image(raw_1, "image_1", resolved_config.max_image_bytes)
        pil_2 = _decode_uploaded_image(raw_2, "image_2", resolved_config.max_image_bytes)

        async with inference_lock:
            result = await run_in_threadpool(
                resolved_engine.edit,
                image_1=pil_1,
                image_2=pil_2,
                prompt=cleaned_prompt,
                seed=seed,
                num_inference_steps=num_inference_steps,
                compare_base=compare_base,
            )

        return EditResponse(
            model=resolved_engine.model_name,
            prompt=cleaned_prompt,
            seed=seed,
            steps=num_inference_steps,
            elapsed_seconds=result.elapsed_seconds,
            media_type="image/png",
            edited_image_base64=base64.b64encode(result.edited_png_bytes).decode("ascii"),
            base_image_base64=(
                base64.b64encode(result.base_png_bytes).decode("ascii")
                if result.base_png_bytes is not None
                else None
            ),
        )

    return app


app = create_app()

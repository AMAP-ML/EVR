import asyncio
import base64
import io
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

import httpx
import pytest
from PIL import Image

from evr_api import DiffusersEvrEngine, EditRunResult, EvrServiceConfig, create_app


def _make_png_bytes(color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, format="PNG")
    return buf.getvalue()


class FakeEvrEngine:
    def __init__(self, *, delay_seconds: float = 0.0, lora_loaded: bool = True) -> None:
        self._delay_seconds = delay_seconds
        self._lora_loaded = lora_loaded
        self.loaded = False
        self.calls: list[dict[str, Any]] = []
        self.active_concurrency = 0
        self.max_observed_concurrency = 0

    @property
    def model_name(self) -> str:
        return "Qwen-Image-Edit-2509 + EVR LoRA" if self._lora_loaded else "Qwen-Image-Edit-2509"

    @property
    def lora_loaded(self) -> bool:
        return self._lora_loaded

    def load(self) -> None:
        self.loaded = True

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
        self.active_concurrency += 1
        self.max_observed_concurrency = max(self.max_observed_concurrency, self.active_concurrency)
        try:
            if self._delay_seconds > 0:
                time.sleep(self._delay_seconds)
            self.calls.append(
                {
                    "size_1": image_1.size,
                    "size_2": image_2.size,
                    "prompt": prompt,
                    "seed": seed,
                    "steps": num_inference_steps,
                    "compare_base": compare_base,
                }
            )
            return EditRunResult(
                edited_png_bytes=_make_png_bytes((10, 200, 80)),
                base_png_bytes=_make_png_bytes((200, 80, 10)) if (compare_base and self._lora_loaded) else None,
                elapsed_seconds=1.25,
            )
        finally:
            self.active_concurrency -= 1


@pytest.mark.asyncio
async def test_health_and_edit_with_base_comparison() -> None:
    engine = FakeEvrEngine()
    app = create_app(engine=engine)
    transport = httpx.ASGITransport(app=app)

    async with app.router.lifespan_context(app):
        assert engine.loaded is True
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json() == {
                "status": "ok",
                "model": "Qwen-Image-Edit-2509 + EVR LoRA",
                "lora_loaded": True,
                "busy": False,
            }

            resp = await client.post(
                "/api/v1/edit",
                files={
                    "image_1": ("laptop.png", _make_png_bytes((255, 0, 0)), "image/png"),
                    "image_2": ("office.png", _make_png_bytes((0, 0, 255)), "image/png"),
                },
                data={
                    "prompt": "Replace the laptop in Picture 2 with Picture 1.",
                    "seed": "42",
                    "num_inference_steps": "25",
                    "compare_base": "true",
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["model"] == "Qwen-Image-Edit-2509 + EVR LoRA"
            assert body["prompt"] == "Replace the laptop in Picture 2 with Picture 1."
            assert body["seed"] == 42
            assert body["steps"] == 25
            assert body["media_type"] == "image/png"
            assert base64.b64decode(body["edited_image_base64"]).startswith(b"\x89PNG")
            assert base64.b64decode(body["base_image_base64"]).startswith(b"\x89PNG")

            # compare_base=false omits base_image_base64
            resp_no_base = await client.post(
                "/api/v1/edit",
                files={
                    "image_1": ("laptop.png", _make_png_bytes(), "image/png"),
                    "image_2": ("office.png", _make_png_bytes(), "image/png"),
                },
                data={"prompt": "Edit object", "compare_base": "false"},
            )
            assert resp_no_base.status_code == 200
            assert resp_no_base.json()["base_image_base64"] is None


@pytest.mark.asyncio
async def test_edit_input_validation_errors() -> None:
    app = create_app(engine=FakeEvrEngine())
    transport = httpx.ASGITransport(app=app)
    valid_png = _make_png_bytes()

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Empty prompt -> 422
            empty_prompt = await client.post(
                "/api/v1/edit",
                files={
                    "image_1": ("a.png", valid_png, "image/png"),
                    "image_2": ("b.png", valid_png, "image/png"),
                },
                data={"prompt": "   "},
            )
            assert empty_prompt.status_code == 422

            # Invalid image bytes -> 422
            bad_img = await client.post(
                "/api/v1/edit",
                files={
                    "image_1": ("a.png", b"not-an-image", "image/png"),
                    "image_2": ("b.png", valid_png, "image/png"),
                },
                data={"prompt": "replace"},
            )
            assert bad_img.status_code == 422

            # Out-of-range steps -> 422
            bad_steps = await client.post(
                "/api/v1/edit",
                files={
                    "image_1": ("a.png", valid_png, "image/png"),
                    "image_2": ("b.png", valid_png, "image/png"),
                },
                data={"prompt": "replace", "num_inference_steps": "200"},
            )
            assert bad_steps.status_code == 422


@pytest.mark.asyncio
async def test_edit_serializes_concurrent_requests_with_lock() -> None:
    engine = FakeEvrEngine(delay_seconds=0.05)
    app = create_app(engine=engine)
    transport = httpx.ASGITransport(app=app)
    valid_png = _make_png_bytes()

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async def send_one(idx: int) -> httpx.Response:
                return await client.post(
                    "/api/v1/edit",
                    files={
                        "image_1": ("a.png", valid_png, "image/png"),
                        "image_2": ("b.png", valid_png, "image/png"),
                    },
                    data={"prompt": f"edit {idx}"},
                )

            responses = await asyncio.gather(send_one(1), send_one(2), send_one(3))
            assert all(r.status_code == 200 for r in responses)
            assert engine.max_observed_concurrency == 1
            assert len(engine.calls) == 3


def test_diffusers_engine_toggles_peft_adapter_for_base_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    @dataclass
    class _FakeOutput:
        images: list[Image.Image]

    class _FakeTransformer:
        def __init__(self) -> None:
            self.adapter_enabled = True
            self.disable_calls = 0

        @contextmanager
        def disable_adapter(self) -> Iterator[None]:
            self.disable_calls += 1
            self.adapter_enabled = False
            try:
                yield
            finally:
                self.adapter_enabled = True

    class _FakePipeline:
        def __init__(self) -> None:
            self.transformer = _FakeTransformer()
            self.recorded_adapter_states: list[bool] = []

        def __call__(self, **_kwargs: Any) -> _FakeOutput:
            self.recorded_adapter_states.append(self.transformer.adapter_enabled)
            color = (0, 255, 0) if self.transformer.adapter_enabled else (120, 120, 120)
            return _FakeOutput(images=[Image.new("RGB", (16, 16), color)])

    fake_pipe = _FakePipeline()
    engine = DiffusersEvrEngine(
        EvrServiceConfig(lora_path="./ckpt/checkpoint/lora"),
        pipeline=fake_pipe,
    )

    def _fake_run_pipeline(
        self: DiffusersEvrEngine,
        *,
        image_1: Image.Image,
        image_2: Image.Image,
        prompt: str,
        seed: int,
        num_inference_steps: int,
    ) -> Image.Image:
        del image_1, image_2, prompt, seed, num_inference_steps
        return fake_pipe().images[0]

    monkeypatch.setattr(DiffusersEvrEngine, "_run_pipeline", _fake_run_pipeline)

    res = engine.edit(
        image_1=Image.new("RGB", (16, 16)),
        image_2=Image.new("RGB", (16, 16)),
        prompt="replace",
        seed=18,
        num_inference_steps=20,
        compare_base=True,
    )

    assert fake_pipe.transformer.disable_calls == 1
    assert fake_pipe.recorded_adapter_states == [False, True]
    assert res.base_png_bytes is not None
    assert res.edited_png_bytes != res.base_png_bytes

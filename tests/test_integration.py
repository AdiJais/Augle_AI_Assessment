"""Integration tests against the *real* third-party library APIs.

Large checkpoints cannot be downloaded in CI, so tiny randomly-initialised
models of the genuine architectures are built on the fly and loaded through
``from_pretrained``. LLM SDKs are exercised over a mocked HTTP transport.
"""

import json
import os
import warnings

import httpx
import httpx2
import numpy as np
import pytest
import torch

warnings.filterwarnings("ignore")


# --------------------------- tiny model builders ---------------------------- #
@pytest.fixture(scope="session")
def tiny_dino(tmp_path_factory):
    from transformers import (
        BertConfig,
        BertTokenizer,
        GroundingDinoConfig,
        GroundingDinoForObjectDetection,
        GroundingDinoImageProcessor,
        GroundingDinoProcessor,
        SwinConfig,
    )

    out = tmp_path_factory.mktemp("tiny_dino")
    vocab = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "robot",
        "arm",
        ".",
        "gripper",
    ]
    tok = BertTokenizer(vocab={t: i for i, t in enumerate(vocab)})
    image_proc = GroundingDinoImageProcessor(
        size={"shortest_edge": 64, "longest_edge": 96}
    )
    backbone = SwinConfig(
        embed_dim=16,
        depths=[1, 1, 1, 1],
        num_heads=[1, 2, 2, 2],
        window_size=4,
        out_features=["stage2", "stage3", "stage4"],
        image_size=64,
    )
    text = BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    cfg = GroundingDinoConfig(
        backbone_config=backbone,
        text_config=text,
        use_pretrained_backbone=False,
        use_timm_backbone=False,
        d_model=64,
        encoder_layers=1,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        num_queries=12,
        num_feature_levels=4,
        encoder_n_points=2,
        decoder_n_points=2,
        max_text_len=32,
    )
    torch.manual_seed(0)
    GroundingDinoForObjectDetection(cfg).eval().save_pretrained(out)
    GroundingDinoProcessor(image_processor=image_proc, tokenizer=tok).save_pretrained(
        out
    )
    return str(out)


@pytest.fixture(scope="session")
def tiny_sam(tmp_path_factory):
    from transformers import (
        SamConfig,
        SamImageProcessor,
        SamMaskDecoderConfig,
        SamModel,
        SamProcessor,
        SamPromptEncoderConfig,
        SamVisionConfig,
    )

    out = tmp_path_factory.mktemp("tiny_sam")
    size = 128
    cfg = SamConfig(
        vision_config=SamVisionConfig(
            hidden_size=32,
            output_channels=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            mlp_dim=64,
            image_size=size,
            patch_size=16,
            window_size=4,
            global_attn_indexes=[1],
            num_pos_feats=8,
        ),
        prompt_encoder_config=SamPromptEncoderConfig(
            hidden_size=16, image_size=size, patch_size=16, mask_input_channels=4
        ),
        mask_decoder_config=SamMaskDecoderConfig(
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            mlp_dim=32,
            iou_head_hidden_dim=16,
        ),
    )
    torch.manual_seed(0)
    SamModel(cfg).eval().save_pretrained(out)
    SamProcessor(
        image_processor=SamImageProcessor(
            size={"longest_edge": size}, pad_size={"height": size, "width": size}
        )
    ).save_pretrained(out)
    return str(out)


# ------------------- Grounding DINO + SAM labeler (real API) ---------------- #
def _relabel(labeler):
    """Replace the (random-weight) text spans with valid prompt labels."""
    real = labeler._detect

    def patched(image, prompts):
        boxes, scores, labels = real(image, prompts)
        assert isinstance(labels[0], str)  # real post-processing returned text
        return boxes, scores, [prompts[i % len(prompts)] for i in range(len(boxes))]

    labeler._detect = patched


def test_labeler_real_api_shapes(tiny_dino, tiny_sam):
    from collect_and_annotate import GroundingDinoSamLabeler

    lab = GroundingDinoSamLabeler(
        dino_id=tiny_dino,
        sam_id=tiny_sam,
        box_threshold=0.0,
        text_threshold=0.0,
        max_boxes=3,
        device="cpu",
    )
    image = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    boxes, scores, labels = lab._detect(image, ("robot arm", "gripper"))
    assert boxes.shape == (12, 4) and scores.shape == (12,) and len(labels) == 12
    assert (boxes[:, 2] >= boxes[:, 0]).all()
    _relabel(lab)
    dets = lab(image, ("robot arm", "gripper"))
    assert len(dets) == 3
    for det in dets:
        assert det.label in ("robot arm", "gripper")
        assert det.mask.shape == (120, 160) and det.mask.dtype == np.uint8


def test_full_annotation_pipeline_with_real_model_classes(
    tiny_dino, tiny_sam, synthetic_dataset, tmp_path
):
    """Detector -> SAM -> curation -> polygons -> COCO -> validation."""
    from coco_utils import load_json, validate_coco
    from collect_and_annotate import (
        CurationConfig,
        GroundingDinoSamLabeler,
        annotate_images,
    )

    lab = GroundingDinoSamLabeler(
        dino_id=tiny_dino,
        sam_id=tiny_sam,
        box_threshold=0.0,
        text_threshold=0.0,
        max_boxes=3,
        device="cpu",
    )
    _relabel(lab)
    permissive = CurationConfig(
        prompts=("robot arm", "gripper"),
        min_score=0.0,
        min_rel_area=0.0,
        max_rel_area=1.0,
        min_mask_fill=0.0,
        nms_iou=1.0,
    )
    out_json = tmp_path / "annotations.json"
    report = annotate_images(synthetic_dataset / "images", out_json, lab, permissive)
    assert report["validation"] == "passed" and report["images_annotated"] > 0
    data = load_json(out_json)
    assert validate_coco(data, image_dir=synthetic_dataset / "images") == []
    assert all(len(a["segmentation"]) >= 1 for a in data["annotations"])


# --------------------------- LLM SDKs over HTTP ----------------------------- #
def _auditor(tmp_path, backend):
    from llm_auditor import DataAuditor, TfidfEmbedder
    from tests.test_auditor import _coco, _metrics

    coco = tmp_path / "c.json"
    coco.write_text(json.dumps(_coco()))
    met = tmp_path / "m.jsonl"
    met.write_text("\n".join(json.dumps(r) for r in _metrics()))
    return DataAuditor(coco, met, backend, TfidfEmbedder())


def test_anthropic_sdk_roundtrip_over_mock_http(tmp_path):
    import anthropic

    from llm_auditor import AnthropicBackend

    seen = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        seen.append(body)
        assert request.url.path == "/v1/messages"
        assert body["tools"] and body["system"] and body["model"]
        base = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        if len(seen) == 1:
            content = [
                {"type": "text", "text": "Checking."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "class_balance",
                    "input": {},
                },
            ]
            return httpx2.Response(
                200, json={**base, "content": content, "stop_reason": "tool_use"}
            )
        return httpx2.Response(
            200,
            json={
                **base,
                "content": [
                    {"type": "text", "text": "Severe imbalance [coco:summary]."}
                ],
                "stop_reason": "end_turn",
            },
        )

    client = anthropic.Anthropic(
        api_key="test",
        base_url="http://mock",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    auditor = _auditor(tmp_path, AnthropicBackend(client=client))
    resp = auditor.ask("Is the dataset balanced?")
    assert resp.answer.startswith("Severe imbalance")
    assert resp.tool_calls[0]["name"] == "class_balance"
    # The second request re-sent the assistant tool_use and our tool_result.
    second = seen[1]["messages"]
    assert second[1]["role"] == "assistant"
    assert any(b["type"] == "tool_use" for b in second[1]["content"])
    result_block = second[2]["content"][0]
    assert result_block["type"] == "tool_result"
    assert result_block["tool_use_id"] == "toolu_1"
    assert "annotations_per_class" in result_block["content"]


def test_openai_sdk_roundtrip_over_mock_http(tmp_path):
    import openai

    from llm_auditor import OpenAIBackend

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        assert request.url.path.endswith("/chat/completions")
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        if len(seen) == 1:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "find_suspicious_boxes",
                            "arguments": json.dumps({"min_side_px": 10}),
                        },
                    }
                ],
            }
            finish = "tool_calls"
        else:
            message = {"role": "assistant", "content": "One tiny gripper box."}
            finish = "stop"
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "usage": usage,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            },
        )

    client = openai.OpenAI(
        api_key="test",
        base_url="http://mock/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    auditor = _auditor(tmp_path, OpenAIBackend(client=client))
    resp = auditor.ask("Any tiny boxes?")
    assert resp.answer == "One tiny gripper box."
    assert resp.tool_calls[0]["result"]["flagged_annotations"] >= 1
    assert seen[1]["messages"][-1]["role"] == "tool"
    assert seen[0]["tools"][0]["type"] == "function"


# ------------------------------ embeddings ---------------------------------- #
def test_sentence_transformer_embedder_real_api(tmp_path):
    from sentence_transformers import SentenceTransformer, models
    from transformers import BertConfig, BertModel, BertTokenizer

    from llm_auditor import Chunk, SentenceTransformerEmbedder, VectorStore

    vocab = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "robot",
        "arm",
        "gripper",
        "loss",
        "epoch",
        "box",
        "small",
    ]
    base = tmp_path / "bert"
    BertTokenizer(vocab={t: i for i, t in enumerate(vocab)}).save_pretrained(base)
    torch.manual_seed(0)
    BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )
    ).save_pretrained(base)
    word = models.Transformer(str(base))
    dim_fn = getattr(word, "get_embedding_dimension", None)
    dim = (dim_fn or word.get_word_embedding_dimension)()
    pooling = models.Pooling(dim)
    saved = tmp_path / "st"
    SentenceTransformer(modules=[word, pooling]).save(str(saved))

    emb = SentenceTransformerEmbedder(str(saved))
    vecs = emb.embed(["robot arm", "small box", "epoch loss"])
    assert vecs.shape == (3, 16) and vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4)
    store = VectorStore(emb)
    store.build([Chunk("a", "s", "robot arm"), Chunk("b", "s", "epoch loss")])
    assert store.search("robot arm", k=1)[0][0].chunk_id == "a"


def test_auto_embedder_falls_back_to_tfidf(monkeypatch):
    import llm_auditor

    def boom(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(llm_auditor, "SentenceTransformerEmbedder", boom)
    assert isinstance(llm_auditor.make_embedder("auto"), llm_auditor.TfidfEmbedder)
    with pytest.raises(OSError):
        llm_auditor.make_embedder("sbert")


# ------------------------- W&B + multi-worker loading ----------------------- #
def test_wandb_tracker_offline(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_SILENT", "true")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    from train import Tracker

    tracker = Tracker("wandb", tmp_path, "t", {"lr": 1e-3}, wandb_project="p")
    img = np.zeros((32, 32, 3), np.uint8)
    tracker.scalars(1, {"val_total": 1.0, "val_ap50": 0.1})
    tracker.images("train/augmented_samples", [img, img], 1)
    tracker.close()
    runs = list((tmp_path / "wandb").glob("offline-run-*"))
    assert runs, os.listdir(tmp_path)


def test_fit_with_dataloader_workers_is_reproducible(synthetic_dataset, tmp_path):
    from train import TrainConfig, fit

    def run(name):
        cfg = TrainConfig(
            ann_file=str(synthetic_dataset / "annotations.json"),
            image_dir=str(synthetic_dataset / "images"),
            run_dir=str(tmp_path),
            run_name=name,
            epochs=2,
            batch_size=4,
            input_size=128,
            base_width=8,
            tracker="none",
            num_workers=2,
            seed=11,
        )
        fit(cfg)
        rows = (tmp_path / name / "metrics.jsonl").read_text().splitlines()
        return [json.loads(r)["train_total"] for r in rows]

    first, second = run("w1"), run("w2")
    assert first == second and all(np.isfinite(first))


# ------------------------------ CLI entry points ---------------------------- #
def test_cli_scrape_then_annotate_then_error_on_empty(
    tiny_dino, tiny_sam, tmp_path, monkeypatch
):
    """Drive ``main()`` the way a user would, against local fixtures."""
    import threading
    from http.server import HTTPServer

    import collect_and_annotate as cna
    from coco_utils import validate_coco
    from tests.test_scraper import Handler

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    out = tmp_path / "data"
    try:
        cna.main(
            [
                "scrape",
                "--out-dir",
                str(out),
                "--target",
                "2",
                "--queries",
                "robot",
                "--delay",
                "0",
                "--min-long-side",
                "1000",
                "--base-url",
                f"http://127.0.0.1:{httpd.server_port}",
            ]
        )
    finally:
        httpd.shutdown()
    assert len(list((out / "images").glob("*.jpg"))) == 2

    # Real-model-class annotate stage; permissive thresholds, relabelled spans.
    real_call = cna.GroundingDinoSamLabeler._detect

    def relabel(self, image, prompts):
        boxes, scores, labels = real_call(self, image, prompts)
        return boxes, scores, [prompts[i % len(prompts)] for i in range(len(boxes))]

    monkeypatch.setattr(cna.GroundingDinoSamLabeler, "_detect", relabel)
    monkeypatch.setattr(cna.CurationConfig, "min_mask_fill", 0.0)
    monkeypatch.setattr(cna.CurationConfig, "min_rel_area", 0.0)
    cna.main(
        [
            "annotate",
            "--out-dir",
            str(out),
            "--dino-id",
            tiny_dino,
            "--sam-id",
            tiny_sam,
            "--box-threshold",
            "0.0",
            "--text-threshold",
            "0.0",
        ]
    )
    from coco_utils import load_json

    data = load_json(out / "annotations.json")
    assert validate_coco(data, image_dir=out / "images") == []

    # Nothing detectable -> a clear, actionable error rather than an empty file.
    monkeypatch.setattr(
        cna.GroundingDinoSamLabeler,
        "_detect",
        lambda self, image, prompts: (np.zeros((0, 4)), np.zeros(0), []),
    )
    with pytest.raises(RuntimeError, match="No object was detected"):
        cna.main(
            [
                "annotate",
                "--out-dir",
                str(out),
                "--dino-id",
                tiny_dino,
                "--sam-id",
                tiny_sam,
            ]
        )


# ------------------------------ friendly errors ----------------------------- #
def test_missing_inputs_give_actionable_errors(tmp_path, monkeypatch):
    import llm_auditor
    from train import TrainConfig, fit

    with pytest.raises(FileNotFoundError, match="Build the dataset first"):
        fit(TrainConfig(ann_file=str(tmp_path / "nope.json")))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="--backend mock"):
        llm_auditor.make_backend("anthropic", None)
    with pytest.raises(SystemExit, match="not found"):
        llm_auditor.main(["--coco", str(tmp_path / "nope.json"), "--backend", "mock"])

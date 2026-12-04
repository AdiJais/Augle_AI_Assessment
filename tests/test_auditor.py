"""Auditor tests: tools, chunking, retrieval and tool-calling loops."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from llm_auditor import (
    SEARCH_TOOL_SPEC,
    TOOL_SPECS,
    AnthropicBackend,
    AuditTools,
    DataAuditor,
    MockBackend,
    OpenAIBackend,
    TfidfEmbedder,
    VectorStore,
    build_coco_chunks,
    build_metrics_chunks,
)


def _coco():
    images = [
        {"id": i, "file_name": f"img_{i}.jpg", "width": 1000, "height": 800}
        for i in (1, 2, 3)
    ]

    def ann(i, img, cat, box):
        x, y, w, h = box
        return {
            "id": i,
            "image_id": img,
            "category_id": cat,
            "bbox": list(box),
            "area": w * h,
            "iscrowd": 0,
            "segmentation": [],
        }

    anns = [
        ann(1, 1, 1, [100, 100, 400, 300]),
        ann(2, 1, 1, [100, 100, 400, 300]),  # exact duplicate of ann 1
        ann(3, 2, 1, [50, 60, 300, 200]),
        ann(4, 3, 1, [10, 10, 500, 400]),
        ann(5, 3, 2, [700, 700, 6, 5]),  # tiny gripper
    ]
    cats = [{"id": 1, "name": "robot arm"}, {"id": 2, "name": "gripper"}]
    return {"images": images, "annotations": anns, "categories": cats}


def _metrics(overfit=True):
    rows = []
    for e in range(1, 13):
        train = 2.0 / e
        val = 1.0 / e if e <= 6 else 0.17 + 0.05 * (e - 6)
        if not overfit:
            val = 1.1 / e
        rows.append(
            {
                "epoch": e,
                "train_total": train,
                "val_total": val,
                "val_ap50": min(0.9, 0.1 * e),
                "lr": 1e-3,
            }
        )
    return rows


def test_suspicious_boxes_flags_tiny_gripper():
    out = AuditTools(_coco()).find_suspicious_boxes()
    assert out["flagged_annotations"] == 1
    worst = out["worst_examples"][0]
    assert worst["annotation_id"] == 5 and "tiny_side" in worst["flags"]
    assert out["counts_by_flag"]["tiny_relative_area"] == 1


def test_class_balance_math():
    out = AuditTools(_coco()).class_balance()
    assert out["annotations_per_class"] == {"robot arm": 4, "gripper": 1}
    assert out["imbalance_ratio_max_over_min"] == 4.0
    assert out["verdict"] == "severe imbalance"
    p = np.array([0.8, 0.2])
    expected = float(-(p * np.log(p)).sum() / np.log(2))
    assert out["normalized_entropy"] == pytest.approx(expected, abs=1e-3)


def test_area_stats_exact():
    out = AuditTools(_coco()).compute_bbox_area_stats("gripper")
    assert out["per_category"]["gripper"]["bbox_area_px"]["median"] == 30.0
    arm = AuditTools(_coco()).compute_bbox_area_stats("robot arm")
    areas = [400 * 300, 400 * 300, 300 * 200, 500 * 400]
    assert arm["per_category"]["robot arm"]["bbox_area_px"]["mean"] == np.mean(areas)
    assert "error" in AuditTools(_coco()).compute_bbox_area_stats("cat")


def test_duplicates_and_dispatch_errors():
    tools = AuditTools(_coco())
    dup = tools.find_duplicate_boxes()
    assert dup["duplicate_pairs"] == 1 and dup["examples"][0]["annotation_ids"] == [
        1,
        2,
    ]
    assert "error" in tools.call("nope", {})
    assert "error" in tools.call("class_balance", {"bogus": 1})


def test_training_summary_flags():
    out = AuditTools(_coco(), _metrics(True)).summarize_training_metrics()
    assert out["best_epoch"] == 6
    assert any("overfitting" in f for f in out["flags"])
    ok = AuditTools(_coco(), _metrics(False)).summarize_training_metrics()
    assert not any("overfitting" in f for f in ok["flags"])
    assert "error" in AuditTools(_coco()).summarize_training_metrics()


def test_chunking_contains_expected_ids_and_numbers():
    chunks = build_coco_chunks(_coco(), images_per_chunk=2)
    ids = [c.chunk_id for c in chunks]
    assert "coco:summary" in ids and "coco:category:gripper" in ids
    assert "coco:images:1-2" in ids and "coco:images:3-3" in ids
    window = next(c for c in chunks if c.chunk_id == "coco:images:3-3")
    assert "ann 5 gripper" in window.text and "0.00" in window.text
    mchunks = build_metrics_chunks(_metrics(), epochs_per_chunk=5)
    assert [c.chunk_id for c in mchunks][:2] == [
        "metrics:summary",
        "metrics:epochs:1-5",
    ]


def test_retrieval_ranks_relevant_chunks_and_store_roundtrip(tmp_path):
    chunks = build_coco_chunks(_coco(), 2) + build_metrics_chunks(_metrics())
    store = VectorStore(TfidfEmbedder())
    store.build(chunks)
    top = store.search("training loss overfitting by epoch", k=2)
    assert top[0][0].source.startswith("metrics")
    top = store.search("gripper class statistics", k=3)
    assert "coco:category:gripper" in [c.chunk_id for c, _ in top]
    store.save(tmp_path / "vs")
    loaded = VectorStore.load(tmp_path / "vs", store.embedder)
    assert [c.chunk_id for c in loaded.chunks] == [c.chunk_id for c in chunks]
    assert np.allclose(loaded.matrix, store.matrix)


@pytest.fixture()
def auditor(tmp_path):
    coco_path = tmp_path / "a.json"
    coco_path.write_text(json.dumps(_coco()))
    met_path = tmp_path / "m.jsonl"
    met_path.write_text("\n".join(json.dumps(r) for r in _metrics()))
    return DataAuditor(coco_path, met_path, MockBackend(), TfidfEmbedder())


def test_auditor_end_to_end_with_mock(auditor):
    resp = auditor.ask("Are there suspiciously small boxes?")
    assert [c["name"] for c in resp.tool_calls] == ["find_suspicious_boxes"]
    assert resp.retrieved and resp.tool_calls[0]["result"]["flagged_annotations"] == 1
    multi = auditor.ask("Compare area per class and check duplicate boxes")
    assert {c["name"] for c in multi.tool_calls} == {
        "compute_bbox_area_stats",
        "find_duplicate_boxes",
    }
    search = auditor._dispatch("search_context", {"query": "gripper", "k": 2})
    assert len(search["chunks"]) == 2


def _anthropic_reply(stop, blocks):
    return NS(stop_reason=stop, content=blocks)


def test_anthropic_tool_loop_with_fake_client(auditor):
    sent = []

    class FakeMessages:
        def create(self, **kwargs):
            sent.append(json.loads(json.dumps(kwargs["messages"], default=str)))
            assert kwargs["tools"][0]["input_schema"]["type"] == "object"
            if len(sent) == 1:
                block = NS(type="tool_use", id="tu_1", name="class_balance", input={})
                return _anthropic_reply("tool_use", [block])
            return _anthropic_reply("end_turn", [NS(type="text", text="Done.")])

    backend = AnthropicBackend(client=NS(messages=FakeMessages()))
    auditor.backend = backend
    resp = auditor.ask("anything")
    assert resp.answer == "Done." and resp.tool_calls[0]["name"] == "class_balance"
    tool_result_msg = sent[1][-1]
    assert tool_result_msg["role"] == "user"
    assert tool_result_msg["content"][0]["tool_use_id"] == "tu_1"
    assert "imbalance" in tool_result_msg["content"][0]["content"]


def test_openai_tool_loop_with_fake_client(auditor):
    history = []

    class FakeCompletions:
        def create(self, **kwargs):
            history.append(list(kwargs["messages"]))
            assert kwargs["tools"][0]["type"] == "function"
            if len(history) == 1:
                call = NS(
                    id="c1",
                    function=NS(
                        name="find_suspicious_boxes", arguments='{"min_side_px": 10}'
                    ),
                )
                msg = NS(content=None, tool_calls=[call])
            else:
                msg = NS(content="Final.", tool_calls=None)
            return NS(choices=[NS(message=msg)])

    backend = OpenAIBackend(client=NS(chat=NS(completions=FakeCompletions())))
    auditor.backend = backend
    resp = auditor.ask("anything")
    assert resp.answer == "Final."
    assert resp.tool_calls[0]["arguments"] == {"min_side_px": 10}
    assert history[1][-1]["role"] == "tool"


def test_tool_specs_are_well_formed():
    names = [s["name"] for s in TOOL_SPECS + [SEARCH_TOOL_SPEC]]
    assert len(names) == len(set(names)) == 6
    for spec in TOOL_SPECS:
        assert spec["description"] and spec["input_schema"]["type"] == "object"

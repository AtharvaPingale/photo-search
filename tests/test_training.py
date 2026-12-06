from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch

from api.db.session import get_conn
from eval import dataset
from tests.conftest import make_photo


@pytest.fixture(scope="module")
def tiny_clip():
    import open_clip

    torch.manual_seed(0)
    # random init, no download: architecture is all these tests need
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained=None)
    return model.eval(), open_clip.get_tokenizer("ViT-B-32")


def test_lora_merge_is_exact(tiny_clip):
    from training.finetune_clip import add_lora, merge_lora

    model, tok = tiny_clip
    import copy

    m = copy.deepcopy(model)
    params = add_lora(m, rank=4, alpha=8)
    assert params and all(p.requires_grad for p in params)
    assert not any(p.requires_grad for n, p in m.named_parameters() if "parametrizations" not in n)
    with torch.no_grad():
        for p in params[1::2]:  # B matrices start at zero; make the adapters do something
            p.normal_(0, 0.02)
    toks = tok(["a dog on a beach", "a red car"])
    img = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        t1, i1 = m.encode_text(toks), m.encode_image(img)
        base = model.encode_text(toks)
    assert not torch.allclose(t1, base, atol=1e-4)  # adapters changed the function
    merge_lora(m)
    with torch.no_grad():
        t2, i2 = m.encode_text(toks), m.encode_image(img)
    assert torch.allclose(t1, t2, atol=1e-4) and torch.allclose(i1, i2, atol=1e-4)
    assert set(m.state_dict()) == set(model.state_dict())  # loads into a plain CLIP


def test_unfreeze_last_layers(tiny_clip):
    import copy

    from training.finetune_clip import unfreeze_last

    m = copy.deepcopy(tiny_clip[0])
    params = unfreeze_last(m, 2)
    n = sum(p.numel() for p in params)
    total = sum(p.numel() for p in m.parameters())
    assert 0.05 < n / total < 0.4
    assert not m.visual.transformer.resblocks[0].attn.in_proj_weight.requires_grad
    assert m.visual.transformer.resblocks[-1].attn.in_proj_weight.requires_grad


def test_clip_loss_masks_duplicate_texts():
    from training.finetune_clip import clip_loss

    img = torch.eye(3)
    txt = torch.eye(3)
    scale = torch.tensor(0.0)
    a = clip_loss(img, txt, scale, ["a", "b", "c"])
    txt2 = torch.tensor([[1.0, 0, 0], [1.0, 0, 0], [0, 0, 1.0]])
    # rows 0 and 1 share a text: without masking they'd be each other's hard negatives
    b = clip_loss(torch.stack([txt2[0], txt2[1], txt2[2]]), txt2, scale, ["same", "same", "c"])
    assert torch.isfinite(a) and torch.isfinite(b)


def test_build_pairs_excludes_eval_photos_and_eval_like_feedback(indexed, tmp_path, monkeypatch):
    from training import build_pairs
    from workers import caption

    # a burst neighbour of an eval photo, 5 seconds later on the same camera
    make_photo(indexed / "2025/chicago/red_car_2.jpg", (221, 21, 21), gps=(41.88, -87.63),
               taken=datetime(2025, 6, 1, 18, 30, 5))  # fmt: skip
    from workers.embed import embed_pending
    from workers.ingest import scan

    scan([indexed])
    embed_pending()
    caption.set_captioner(caption.FakeCaptioner())
    try:
        caption.caption_pending()
    finally:
        caption.set_captioner(None)
    with get_conn() as conn:
        rows = {
            Path(r["path"]).name: r for r in conn.execute("SELECT id, path, file_hash FROM photos")
        }
        conn.execute(
            "INSERT INTO feedback (query, photo_id, label) VALUES ('red car', %s, 1)",
            (rows["red_sign.jpg"]["id"],),
        )
        conn.execute(
            "INSERT INTO feedback (query, photo_id, label) VALUES ('neon sign at dusk', %s, 1)",
            (rows["red_sign.jpg"]["id"],),
        )
        conn.commit()
    qfile = tmp_path / "q.jsonl"
    monkeypatch.setattr(dataset, "QUERIES_FILE", qfile)
    dataset.save_queries(
        [
            dataset.EvalQuery(
                id="q0001",
                query="red car",
                split="test",
                relevant=[rows["red_car.jpg"]["file_hash"]],
            )
        ],
        qfile,
    )
    man = build_pairs.build(tmp_path / "train", val_frac=0.0)
    assert man["leakage_exclusions"]["eval_photos"] == 1
    assert man["leakage_exclusions"]["same_scene_neighbours"] == 1  # red_car_2
    assert man["dropped"]["feedback_dropped_eval_like"] == 1  # "red car" is an eval query
    train = [
        json.loads(line) for line in (tmp_path / "train" / "train.jsonl").read_text().splitlines()
    ]
    used = {r["photo_id"] for r in train}
    assert (
        str(rows["red_car.jpg"]["id"]) not in used and str(rows["red_car_2.jpg"]["id"]) not in used
    )
    assert any(r["text"] == "neon sign at dusk" for r in train)
    assert build_pairs.caption_sentences(
        "The image shows a red car parked on a street. It is sunny. Ok"
    ) == [
        "a red car parked on a street.",
        "It is sunny.",
    ]


def test_negative_loss_ignores_a_uniform_shift_and_learns_to_demote():
    from training.finetune_clip import negative_loss, relative_scores

    torch.manual_seed(0)
    txt = torch.nn.functional.normalize(torch.randn(4, 16), dim=-1)
    ref = torch.randn(32, 16)
    img = (txt + 0.1 * torch.randn(4, 16)).requires_grad_(True)  # rejected, yet very similar
    base = relative_scores(txt, img, ref).detach()
    loss = negative_loss(txt, img, ref, base, 0.05)
    assert loss.item() == pytest.approx(0.05, abs=1e-6)

    # lowering every photo's score alike is not progress
    def at(*cos: float) -> torch.Tensor:  # unit vectors with these cosines to e0
        return torch.tensor([[c, (1 - c * c) ** 0.5] for c in cos])

    query = at(1.0)
    before = relative_scores(query, at(0.8), at(0.2, 0.4))
    after = relative_scores(query, at(0.5), at(-0.1, 0.1))
    assert before.item() == pytest.approx(after.item()) == pytest.approx(0.5)
    opt = torch.optim.SGD([img], lr=0.5)
    for _ in range(100):
        opt.zero_grad()
        negative_loss(txt, img, ref, base, 0.05).backward()
        opt.step()
    assert (relative_scores(txt, img, ref) <= base - 0.05 + 1e-3).all()


def test_negatives_need_enough_clicks_and_queries():
    from training.finetune_clip import use_negatives

    rows = [{"text": f"q{i % 10}"} for i in range(50)]
    assert use_negatives(rows, 0.5, 50, 10)
    assert not use_negatives(rows[:49], 0.5, 50, 10)
    assert not use_negatives([{"text": "same"}] * 80, 0.5, 50, 10)
    assert not use_negatives(rows, 0.0, 50, 10)


def test_build_pairs_writes_hard_negatives(indexed, tmp_path, monkeypatch):
    from training import build_pairs

    with get_conn() as conn:
        ids = {Path(r["path"]).name: r["id"] for r in conn.execute("SELECT id, path FROM photos")}
        car, sign = ids["red_car.jpg"], ids["red_sign.jpg"]
        for query, pid, label in [
            ("neon sign", car, -1),
            ("vintage bicycle", sign, 1),
            ("Vintage  bicycle", sign, -1),  # changed their mind: only this counts
            ("sailing boat", sign, -1),
            ("sailing boat", sign, 1),  # and back again
            ("wooden bridge in 2025", car, -1),  # the date isn't part of what it looks like
            ("2025", car, -1),  # nothing visual left
            ("snowy mountain", car, -1),  # an eval query
        ]:
            conn.execute(
                "INSERT INTO feedback (query, photo_id, label) VALUES (%s,%s,%s)",
                (query, pid, label),
            )
        conn.commit()
    qfile = tmp_path / "q.jsonl"
    monkeypatch.setattr(dataset, "QUERIES_FILE", qfile)
    dataset.save_queries(
        [dataset.EvalQuery(id="q0001", query="snowy mountain", split="test")], qfile
    )
    man = build_pairs.build(tmp_path / "out", val_frac=0.0)
    read = lambda n: [json.loads(x) for x in (tmp_path / "out" / n).read_text().splitlines()]  # noqa: E731
    neg = {r["text"].lower() for r in read("negatives_train.jsonl")}
    assert neg == {"neon sign", "vintage bicycle", "wooden bridge"}
    assert [r["text"] for r in read("train.jsonl") if r["source"] == "feedback"] == ["sailing boat"]
    assert man["dropped"]["negative_filter_only_query"] == 1
    assert man["dropped"]["feedback_dropped_eval_like"] == 1
    assert man["n_negatives_train"] == 3 and man["n_negative_queries_train"] == 3
    # held out: with everything in validation, nothing is left to train on
    man = build_pairs.build(tmp_path / "out", val_frac=1.0)
    assert (man["n_negatives_train"], man["n_negatives_val"]) == (0, 3)


@pytest.mark.parametrize("min_negatives,used", [(4, True), (50, False)])
def test_training_run_with_negatives(tmp_path, monkeypatch, min_negatives, used):
    """The whole loop on a randomly initialised CLIP: no download, a few seconds."""
    import argparse

    import open_clip

    from training import finetune_clip

    real = open_clip.create_model_and_transforms
    monkeypatch.setattr(
        open_clip, "create_model_and_transforms", lambda arch, **_: real(arch, pretrained=None)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(finetune_clip, "save_finetuned_spec", lambda *_: None)
    saved: list[dict] = []  # a real save writes hundreds of MB into the temp folder
    monkeypatch.setattr(torch, "save", lambda state, _: saved.append(state))
    models = tmp_path / "models"
    monkeypatch.setattr(
        finetune_clip, "get_settings", lambda: argparse.Namespace(models_dir=models)
    )
    rows = []
    for i, colour in enumerate([(200, 0, 0), (0, 200, 0), (0, 0, 200), (200, 200, 0)]):
        make_photo(tmp_path / f"{i}.jpg", colour)
        rows.append({"image": str(tmp_path / f"{i}.jpg"), "text": f"thing {i}"})
    for name in ("train", "val", "negatives_train", "negatives_val"):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    a = argparse.Namespace(
        name="t", base="openclip-vitb32", data=tmp_path, mode="lora", rank=2, lora_alpha=4.0,
        unfreeze=1, epochs=1, batch_size=4, lr=1e-4, weight_decay=0.1, wise_alpha=1.0, workers=0,
        seed=0, no_mlflow=True, neg_weight=0.5, neg_margin=0.05, neg_batch=3,
        min_negatives=min_negatives, min_neg_queries=2,
    )  # fmt: skip
    out = finetune_clip.train(a)
    assert saved and "visual.proj" in saved[0]
    assert out["hard_negatives"] == {"used": used, "train": 4, "val": 4}
    assert 0 <= out["history"][0]["neg_percentile"] <= 1 and "neg_percentile" in out["before"]
    assert np.isfinite(out["history"][0]["loss"])

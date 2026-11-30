import torch

from gpt2_reproduced import GPT, GPTConfig


def tiny_model():
    config = GPTConfig(
        block_size=16,
        vocab_size=100,
        n_layer=2,
        n_head=2,
        n_embd=32,
    )
    return GPT(config)


def test_forward_shape():
    model = tiny_model()

    x = torch.randint(0, 100, (2, 8))
    logits, loss = model(x)

    assert logits.shape == (2, 8, 100)
    assert loss is None


def test_forward_with_targets():
    model = tiny_model()

    x = torch.randint(0, 100, (2, 8))
    y = torch.randint(0, 100, (2, 8))

    logits, loss = model(x, y)

    assert logits.shape == (2, 8, 100)
    assert loss is not None
    assert torch.isfinite(loss)


def test_weight_tying():
    model = tiny_model()

    assert (
        model.transformer["wte"].weight.data_ptr()
        == model.lm_head.weight.data_ptr()
    )


def test_generation_shape():
    model = tiny_model()

    x = torch.randint(0, 100, (1, 4))
    y = model.generate(x, max_new_tokens=3, top_k=10)

    assert y.shape == (1, 7)


def test_block_size_guard():
    model = tiny_model()

    x = torch.randint(0, 100, (1, 17))

    try:
        model(x)
    except ValueError:
        return

    raise AssertionError("Expected ValueError for sequence exceeding block size")
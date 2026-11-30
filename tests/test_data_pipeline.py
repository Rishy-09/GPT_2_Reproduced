import numpy as np
import torch


def test_causal_token_shift(tmp_path):
    tokens = np.arange(100, dtype=np.uint16)

    shard = tmp_path / "edufineweb_train_000001.npy"
    np.save(shard, tokens)

    data = np.load(shard, mmap_mode="r")

    block_size = 16
    start = 10

    x = torch.from_numpy(
        data[start:start + block_size].astype(np.int64)
    )

    y = torch.from_numpy(
        data[start + 1:start + block_size + 1].astype(np.int64)
    )

    assert x.shape == (block_size,)
    assert y.shape == (block_size,)
    assert torch.equal(x[1:], y[:-1])


def test_uint16_supports_gpt2_vocab():
    assert np.iinfo(np.uint16).max >= 50256
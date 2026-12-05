"""Pretraining data loading: pack documents into one id stream, then cut
fixed-length ``(x, y)`` training windows out of it.

This is the data pipeline of Module 4 (`lessons/module-04/lesson-03.md`) and the
one the training loop in Module 7 calls each step. The whole corpus is encoded
once (by `llmre.tokenizer.bpe.BPETokenizer`) into a single 1-D tensor of token
ids, with documents separated by an end-of-text id. Each training example is a
``block_size``-long slice ``x`` together with the same slice shifted one
position to the left, ``y`` — so position ``t`` of ``x`` predicts ``y[t]``,
which is ``x[t + 1]``. That "predict the next token" shift is the entire
supervision signal for pretraining.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import torch


def pack_documents(list_of_id_lists: list[list[int]], eot_id: int) -> torch.Tensor:
    """Concatenate encoded documents into one id stream, separated by ``eot_id``.

    Each document's ids are followed by a single ``eot_id`` marker, so the model
    sees an explicit boundary between documents and does not learn to "run on"
    from the end of one document into the start of an unrelated one.

    Args:
        list_of_id_lists: one list of ``int`` token ids per document.
        eot_id: the id of the ``<|endoftext|>`` separator token appended after
            every document.

    Returns:
        A 1-D ``torch.long`` tensor on the CPU of length
        ``sum(len(doc) + 1 for doc in list_of_id_lists)``.
    """
    stream: list[int] = []
    for doc in list_of_id_lists:
        stream.extend(doc)
        stream.append(eot_id)
    return torch.tensor(stream, dtype=torch.long)


def get_batch(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of ``(x, y)`` next-token training windows.

    ``batch_size`` start positions are drawn uniformly at random from the id
    stream. For each start ``i`` the input window is ``data[i : i + block_size]``
    and the target window is that same slice shifted one to the right,
    ``data[i + 1 : i + block_size + 1]``. Therefore ``y[b, t] == x[b, t + 1]``
    for every position ``t`` before the last: the target at each position is
    simply the next input token.

    Args:
        data: a 1-D ``torch.long`` tensor of token ids (e.g. from
            ``pack_documents``). Must have length ``> block_size``.
        block_size: context length ``T`` — the number of tokens per window.
        batch_size: number of windows ``B`` to stack into the batch.
        device: device string for the returned tensors (e.g. ``"cpu"`` or
            ``"cuda"``). Sampling happens on CPU; the batch is moved at the end.

    Returns:
        ``(x, y)``, each a ``torch.long`` tensor of shape ``(batch_size,
        block_size)`` on ``device``.
    """
    if data.dim() != 1:
        raise ValueError(f"data must be 1-D, got shape {tuple(data.shape)}")
    if data.numel() <= block_size:
        raise ValueError(
            f"data length {data.numel()} must exceed block_size {block_size}"
        )

    # Highest valid start index: we need block_size + 1 tokens (window + its shift).
    high = data.numel() - block_size
    ix = torch.randint(low=0, high=high, size=(batch_size,))

    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


def write_token_file(
    docs: Iterable[str],
    encode: Callable[[str], list[int]],
    eot_id: int,
    path: str,
    dtype: type = np.uint16,
    flush_every: int = 1_000_000,
) -> int:
    """Stream documents through the tokenizer and append their ids to a binary file.

    The disk version of ``pack_documents``: same layout (each document's ids
    followed by ``eot_id``), but only ``flush_every`` ids are held in RAM at a
    time, so the corpus can be far larger than memory. ``docs`` can be any
    iterator (a generator reading files line by line, a streaming dataset, ...).

    Args:
        docs: iterable of document strings.
        encode: function mapping a string to a list of token ids
            (e.g. ``BPETokenizer.encode``).
        eot_id: id of the ``<|endoftext|>`` separator.
        path: output file; overwritten if it exists.
        dtype: on-disk integer type. ``np.uint16`` holds ids up to 65535
            (enough for GPT-2's 50257); use ``np.uint32`` for larger vocabularies.
        flush_every: buffer size in ids before writing to disk.

    Returns:
        Total number of ids written.
    """
    max_id = int(np.iinfo(dtype).max)
    buf: list[int] = []
    total = 0

    def flush(f) -> int:
        arr = np.asarray(buf, dtype=np.int64)
        if arr.size and (arr.min() < 0 or arr.max() > max_id):
            raise ValueError(f"token id out of range for {np.dtype(dtype).name}")
        arr.astype(dtype).tofile(f)
        n = len(buf)
        buf.clear()
        return n

    with open(path, "wb") as f:
        for doc in docs:
            buf.extend(encode(doc))
            buf.append(eot_id)
            if len(buf) >= flush_every:
                total += flush(f)
        total += flush(f)
    return total


def get_batch_memmap(
    path: str,
    block_size: int,
    batch_size: int,
    device: str = "cpu",
    dtype: type = np.uint16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``get_batch`` reading from a token file written by ``write_token_file``.

    ``np.memmap`` maps the file into virtual memory without reading it; slicing
    a window makes the OS load only the disk pages that window touches. The map
    is reopened on every call so pages read by earlier batches are not kept
    referenced by a long-lived object.

    Returns:
        ``(x, y)``, each ``torch.long`` of shape ``(batch_size, block_size)`` on ``device``.
    """
    data = np.memmap(path, dtype=dtype, mode="r")
    if len(data) <= block_size:
        raise ValueError(f"data length {len(data)} must exceed block_size {block_size}")

    ix = torch.randint(low=0, high=len(data) - block_size, size=(batch_size,)).tolist()
    # uint16 -> int64: torch embedding lookups need long indices.
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])

    if device.startswith("cuda"):
        # Page-locked host memory lets the copy to the GPU run asynchronously.
        return (x.pin_memory().to(device, non_blocking=True),
                y.pin_memory().to(device, non_blocking=True))
    return x.to(device), y.to(device)

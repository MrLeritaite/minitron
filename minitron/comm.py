import torch
import torch.distributed as dist


def naive_all_reduce(t):
    rank = dist.get_rank()
    size = dist.get_world_size()
    if rank == 0:
        buf = torch.empty_like(t)
        for r in range(1, size):
            dist.recv(buf, src=r)
            t += buf
        for r in range(1, size):
            dist.send(t, dst=r)
    else:
        dist.send(t, dst=0)
        dist.recv(t, src=0)


def _ring_neighbors():
    rank = dist.get_rank()
    n = dist.get_world_size()
    return rank, n, (rank + 1) % n, (rank - 1) % n


def _exchange(send, recv, right, left):
    reqs = [dist.isend(send, dst=right), dist.irecv(recv, src=left)]
    for req in reqs:
        req.wait()


def ring_reduce_scatter(t):
    rank, n, right, left = _ring_neighbors()
    flat = t.view(-1)
    chunks = list(torch.tensor_split(flat, n))
    if n == 1:
        return chunks[0]
    for s in range(n - 1):
        send_idx = (rank - s - 1) % n
        recv_idx = (rank - s - 2) % n
        buf = torch.empty_like(chunks[recv_idx])
        _exchange(chunks[send_idx], buf, right, left)
        chunks[recv_idx] += buf
    return chunks[rank]


def ring_all_gather(chunk, out=None):
    rank, n, right, left = _ring_neighbors()
    if out is None:
        out = torch.empty(chunk.numel() * n, dtype=chunk.dtype, device=chunk.device)
    flat = out.view(-1)
    chunks = list(torch.tensor_split(flat, n))
    mine = chunk.reshape(-1)
    if mine.numel() != chunks[rank].numel():
        raise ValueError(
            f"rank {rank}: chunk has {mine.numel()} elements, "
            f"slot {rank} of out has {chunks[rank].numel()}"
        )
    if mine.data_ptr() != chunks[rank].data_ptr() or mine.numel() == 0:
        chunks[rank].copy_(mine)

    for s in range(n - 1):
        send_idx = (rank - s) % n
        recv_idx = (rank - s - 1) % n
        _exchange(chunks[send_idx], chunks[recv_idx], right, left)
    return out


def ring_all_reduce(t):
    if dist.get_world_size() == 1:
        return t
    mine = ring_reduce_scatter(t)
    ring_all_gather(mine, out=t.view(-1))
    return t

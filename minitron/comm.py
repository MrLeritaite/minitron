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


def ring_all_reduce(t):
    rank = dist.get_rank()
    n = dist.get_world_size()
    if n == 1:
        return t

    right = (rank + 1) % n
    left = (rank - 1) % n

    flat = t.view(-1)
    chunks = list(torch.tensor_split(flat, n))

    for s in range(n - 1):
        send_idx = (rank - s) % n
        recv_idx = (rank - s - 1) % n
        buf = torch.empty_like(chunks[recv_idx])
        reqs = [dist.isend(chunks[send_idx], dst=right), dist.irecv(buf, src=left)]
        for req in reqs:
            req.wait()
        chunks[recv_idx] += buf

    for s in range(n - 1):
        send_idx = (rank + 1 - s) % n
        recv_idx = (rank - s) % n
        reqs = [
            dist.isend(chunks[send_idx], dst=right),
            dist.irecv(chunks[recv_idx], src=left),
        ]
        for req in reqs:
            req.wait()

    return t

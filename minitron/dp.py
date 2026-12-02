from typing import Literal

import torch.distributed as dist
import torch.nn as nn

from minitron.comm import ring_all_reduce


class NaiveDDP(nn.Module):
    def __init__(self, model, allreduce: Literal["torch", "ring"] = "torch"):
        super().__init__()
        for param in model.parameters():
            dist.broadcast(param.data, src=0)
        self.allreduce = allreduce
        self.model = model

    def forward(self, *args, **kwargs):
        output = self.model(*args, **kwargs)
        return output

    def all_reduce_grads(self):
        world_size = dist.get_world_size()
        for param in self.model.parameters():
            if self.allreduce == "torch":
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            else:
                ring_all_reduce(param.grad)
            param.grad /= world_size

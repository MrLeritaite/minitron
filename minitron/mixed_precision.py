from typing import Literal

import torch
import torch.distributed as dist
import torch.nn as nn

Precision = Literal["fp32", "bf16", "bf16-pure"]


def cast_params(model: nn.Module, dtype: torch.dtype) -> nn.Module:
    for param in model.parameters():
        param.data = param.data.to(dtype)
    return model


class MixedPrecisionOptimizer:
    def __init__(
        self,
        model: nn.Module,
        opt_cls=torch.optim.AdamW,
        param_groups: list[dict] | None = None,
        grad_clip: float | None = None,
        all_reduce_grads: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        **opt_kwargs,
    ) -> None:
        if param_groups is None:
            param_groups = [
                {"params": [p for p in model.parameters() if p.requires_grad]}
            ]

        self._pairs: list[tuple[nn.Parameter, torch.Tensor]] = []
        self._master_of: dict[int, torch.Tensor] = {}
        for param in model.parameters():
            if id(param) in self._master_of:
                continue
            master = param.detach().float().clone()
            master.requires_grad_(param.requires_grad)
            self._master_of[id(param)] = master
            if param.requires_grad:
                self._pairs.append((param, master))
        cast_params(model, dtype)

        master_groups = []
        for group in param_groups:
            g = dict(group)
            g["params"] = [self._master_of[id(p)] for p in group["params"]]
            master_groups.append(g)
        self.optimizer = opt_cls(master_groups, **opt_kwargs)

        self.model = model
        self.grad_clip = grad_clip
        self.all_reduce_grads = all_reduce_grads

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    def state_dict(self):
        return self.optimizer.state_dict()

    def masters(self) -> list[torch.Tensor]:
        return [master for _, master in self._pairs]

    def step(self) -> torch.Tensor:
        for param, master in self._pairs:
            master.grad = None if param.grad is None else param.grad.detach().float()

        if (
            self.all_reduce_grads
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            world_size = dist.get_world_size()
            for master in self.masters():
                if master.grad is not None:
                    dist.all_reduce(master.grad, op=dist.ReduceOp.SUM)
                    master.grad /= world_size

        grads = [m for m in self.masters() if m.grad is not None]
        if self.grad_clip is not None:
            grad_norm = torch.nn.utils.clip_grad_norm_(grads, self.grad_clip)
        else:
            grad_norm = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(m.grad) for m in grads])
            )

        self.optimizer.step()
        with torch.no_grad():
            for param, master in self._pairs:
                param.copy_(master)
        return grad_norm

    def zero_grad(self, set_to_none: bool = True) -> None:
        for param, master in self._pairs:
            master.grad = None
            if param.grad is None:
                continue
            if set_to_none:
                param.grad = None
            else:
                param.grad.zero_()

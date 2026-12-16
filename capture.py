"""Single-sequence capture. Hook only the loaded decoder and its actual projection."""

from contextlib import ExitStack

import torch


class CaptureError(RuntimeError):
    pass


def require(valid, reason):
    if not valid:
        raise CaptureError(reason)


class FinalNorm:
    """One scoped tap, owned by one synchronous generate() call.

    Gaudi's prefill bucket can contain more rows than the user's prompt.
    Preserve row P-1 and compare it with the input selected for logits.
    Decode rows are needed only by the calibration endpoint.
    """

    def __init__(self, model, prompt, width, *, evidence=False, projection=None):
        self.model = model
        self.projection = projection or (model.logits_processor, 1)
        self.width = width
        self.prompt = tuple(prompt)
        self.evidence = evidence
        self.frames = []
        self.handles = ExitStack()
        self.frame = None

    def __enter__(self):
        with ExitStack() as staged:
            staged.callback(
                self.model.register_forward_pre_hook(self.begin, with_kwargs=True).remove
            )
            staged.callback(self.model.model.norm.register_forward_hook(self.norm).remove)
            staged.callback(self.projection[0].register_forward_pre_hook(self.logits).remove)
            self.handles = staged.pop_all()
        return self

    def __exit__(self, *args):
        self.handles.close()

    def begin(self, module, args, kw):
        require(self.frame is None, "Previous forward never reached logits")
        if self.frames and not self.evidence:
            return
        ids = kw.get("input_ids")
        positions = kw.get("positions", kw.get("position_ids"))
        require(
            isinstance(ids, torch.Tensor) and isinstance(positions, torch.Tensor),
            "No explicit token and position tensors",
        )
        require(ids.numel() == positions.numel() and ids.numel() > 0, "Input shape mismatch")
        require(
            all(t.dtype in (torch.int32, torch.int64) for t in (ids, positions)),
            "Non-integer input",
        )
        self.frame = [t.detach().flatten().clone() for t in (ids, positions)]

    def norm(self, module, args, result):
        if self.frame is None:
            return
        require(len(self.frame) == 2, "More than one final norm")
        states = result[0] if isinstance(result, tuple) else result
        require(
            states.dtype == torch.bfloat16
            and states.ndim in (2, 3)
            and states.shape[-1] == self.width,
            "Unexpected final norm",
        )
        states = states.detach().reshape(-1, self.width)
        count = 1 if self.frames else len(self.prompt)
        require(
            len(states) == len(self.frame[0]) and count <= len(states),
            "Partial or ambiguous prefill",
        )
        start = 0 if self.evidence else count - 1
        self.frame.append(states[start:count].clone())

    def logits(self, module, args):
        if self.frame is None:
            return
        require(len(self.frame) == 3, "Logits without final norm")
        projected = args[self.projection[1]]
        require(
            projected.dtype == torch.bfloat16 and projected.shape[-1] == self.width,
            "Unexpected projection",
        )
        self.frame.append(projected.detach().reshape(-1, self.width)[0].clone())
        self.frames.append(self.frame)
        self.frame = None

    def finish(self, generated, *, as_tensor=False):
        expected = len(generated) if self.evidence else 1
        require(
            generated and self.frame is None and len(self.frames) == expected, "Incomplete capture"
        )
        p = len(self.prompt)
        rows = []
        for i, (tokens, pos, states, projected) in enumerate(self.frames):
            ids = tokens.cpu().tolist()
            positions = pos.cpu().tolist()
            if i == 0:
                require(
                    tuple(ids[:p]) == self.prompt and positions[:p] == list(range(p)),
                    "Wrong prefill tokens or positions",
                )
                require(all(x == -1 for x in ids[p:] + positions[p:]), "Ambiguous prefill padding")
            else:
                require(
                    ids[0] == generated[i - 1] and positions[0] == p + i - 1,
                    "Wrong decode trajectory",
                )
                require(
                    all(x in (-1, 0) for x in ids[1:] + positions[1:]), "Ambiguous decode padding"
                )
            host = states.cpu()
            require(
                torch.equal(host[-1].view(torch.int16), projected.cpu().view(torch.int16)),
                "Logits selected a different row",
            )
            require(torch.isfinite(host.float()).all().item(), "Non-finite activation")
            rows.append(host)
        result = torch.cat(rows)
        return result if as_tensor else result.float().tolist()

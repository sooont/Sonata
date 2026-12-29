"""Exchange one packed dispatch in each direction using pinned CPU memory.

Only the two large routed projections run on the peer. No expert weights
move at decode time. Use one relay per origin stream, with private remote
scratch. All intermediate peer buffers are allocated outside graph capture.
"""

import torch


class Relay:
    def __init__(self, device, peer, capacity):
        self.device = device
        self.peer = peer
        self.capacity = capacity
        if peer.device == device.device:
            raise ValueError("expected two devices")
        self.recv = torch.cuda.Stream(device=peer.device)
        self.input = torch.empty(capacity * 788, dtype=torch.float32, pin_memory=True)
        self.result = torch.empty((capacity, 768), dtype=torch.float32, pin_memory=True)
        self.packet = torch.empty_like(self.input, device=peer.device)
        self.output = torch.empty_like(self.result, device=peer.device)

    def project(self, bank, latent, ids, coef):
        n = len(ids)
        if (
            not 1 <= n <= self.capacity
            or ids.shape != (n, 10)
            or latent.shape != (n, 768)
            or coef.shape != (n, 10)
            or ids.dtype != torch.int32
        ):
            raise ValueError("wrong dimensions for expert relay")
        sender = torch.cuda.current_stream(self.device.device)
        packet = torch.cat((latent.flatten(), ids.view(torch.float32).flatten(), coef.flatten()))
        size = packet.numel()
        self.input[:size].copy_(packet, non_blocking=True)
        self.recv.wait_stream(sender)
        with torch.cuda.stream(self.recv):
            self.packet[:size].copy_(self.input[:size], non_blocking=True)
            hidden, logical, weight = self.packet[:size].split([768 * n, 10 * n, 10 * n])
            result = self.peer.moe.project(
                bank,
                hidden.view(n, 768),
                logical.view(torch.int32).view(n, 10),
                weight.view(n, 10),
                out=self.output[:n],
            )
            self.result[:n].copy_(result, non_blocking=True)
        sender.wait_stream(self.recv)
        answer = torch.empty_like(latent)
        answer.copy_(self.result[:n], non_blocking=True)
        return answer

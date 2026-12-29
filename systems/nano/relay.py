"""Exchange one packed dispatch in each direction using pinned CPU memory.

The peer runs the two large routed projections, with an option to run the
router and input projection there as well. Use one relay per origin stream.
Allocate the peer workspace before graph capture.
"""

import torch


class Relay:
    def __init__(self, device, peer, capacity, router=False, share=0):
        self.device = device
        self.peer = peer
        self.capacity = capacity
        if peer.device == device.device:
            raise ValueError("expected two devices")
        self.recv = torch.cuda.Stream(device=peer.device)
        self.router = router
        if not 0 <= share < 512 or (share and router):
            raise ValueError("expert shards require a local router")
        self.share = share
        cols = 3072 if router else 788
        self.input = torch.empty(capacity * cols, dtype=torch.float32, pin_memory=True)
        output_shape = (capacity, 10, 768) if share else (capacity, 768)
        self.result = torch.empty(output_shape, dtype=torch.float32, pin_memory=True)
        self.packet = torch.empty_like(self.input, device=peer.device)
        self.output = torch.empty_like(self.result, device=peer.device)

        if router:
            self.scratch = (
                self.packet.new_empty((4, 512)),
                self.packet.new_empty((4, 10), dtype=torch.int32),
                self.packet.new_empty((4, 10)),
            )
            self.latent = self.packet.new_empty((4, 768))

    def dispatch(self, block, z, small):
        """Send the normalized hidden vector as soon as the shortcut is ready."""
        n = len(z)
        if (
            not self.router
            or not 1 <= n <= self.capacity
            or z.shape != (n, 3072)
            or not z.is_contiguous()
        ):
            raise ValueError("invalid early relay")
        sender = torch.cuda.current_stream(self.device.device)
        span = n * 3072
        self.input[:span].copy_(z.view(-1), non_blocking=True)
        self.recv.wait_stream(sender)
        with torch.cuda.stream(self.recv):
            incoming = self.packet[:span].view(n, 3072)
            incoming.copy_(self.input[:span].view(n, 3072), non_blocking=True)
            hidden, ids, coef = block.route(
                incoming, self.peer, small, self.scratch, self.latent[:n] if small else None
            )
            result = self.peer.moe.project(block.bank, hidden, ids, coef, out=self.output[:n])
            self.result[:n].copy_(result, non_blocking=True)
        sender.wait_stream(self.recv)
        answer = z.new_empty((n, 768))
        answer.copy_(self.result[:n], non_blocking=True)
        return answer

    def project(self, bank, latent, ids, coef, home=None):
        n = len(ids)
        if (
            not 1 <= n <= self.capacity
            or ids.shape != (n, 10)
            or latent.shape != (n, 768)
            or coef.shape != (n, 10)
            or ids.dtype != torch.int32
            or (home is not None) != bool(self.share)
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
        if home is not None:
            # Only the reduction depends on both projections. Keep the
            # original position of every job for a single ordered merge.
            own = self.device.moe.project(home, latent, ids, coef)
            sender.wait_stream(self.recv)
            remote = torch.empty_like(own)
            remote.copy_(self.result[:n], non_blocking=True)
            return self.device.moe.merge(own, remote, ids, home.table, coef)
        sender.wait_stream(self.recv)
        answer = torch.empty_like(latent)
        answer.copy_(self.result[:n], non_blocking=True)
        return answer

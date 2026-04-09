from __future__ import annotations

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from tqdm import tqdm

from ..datasets.voc import ImageReadError, read_image_bgr
from ..utils import amp_autocast_context, maybe_pin_tensor


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(min=self.eps).pow(self.p)
        x = torch.mean(x, dim=(2, 3), keepdim=True).pow(1.0 / self.p)
        return x.flatten(1)


def _mnetv3_small_backbone() -> nn.Module:
    try:
        weights = models.MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
    except Exception:
        model = models.mobilenet_v3_small(pretrained=True)
    feats = model.features.eval()
    for param in feats.parameters():
        param.requires_grad_(False)
    return feats


class FixedChannelProjector(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self._init_weights(in_channels, out_channels)
        for param in self.parameters():
            param.requires_grad_(False)

    def _init_weights(self, in_channels: int, out_channels: int) -> None:
        weight = torch.zeros((out_channels, in_channels, 1, 1), dtype=torch.float32)
        for out_idx in range(out_channels):
            start = int(out_idx * in_channels / out_channels)
            end = int((out_idx + 1) * in_channels / out_channels)
            if end <= start:
                end = min(in_channels, start + 1)
            weight[out_idx, start:end, 0, 0] = 1.0 / max(1, end - start)
        self.proj.weight.data.copy_(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def _resize_feature(x: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    if x.shape[-2:] == target_hw:
        return x
    if x.shape[-2] > target_hw[0] or x.shape[-1] > target_hw[1]:
        return F.adaptive_avg_pool2d(x, target_hw)
    return F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)


def _high_pass(x: torch.Tensor) -> torch.Tensor:
    return x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)


class RVQ(nn.Module):
    def __init__(self, levels: int, code_dim: int, codebook_size: int) -> None:
        super().__init__()
        self.code_dim = int(code_dim)
        self.codebook_size = int(codebook_size)
        self.levels = nn.ModuleList([nn.Embedding(self.codebook_size, self.code_dim) for _ in range(levels)])
        for embedding in self.levels:
            nn.init.orthogonal_(embedding.weight)
        self.register_buffer("_bootstrapped", torch.tensor(False), persistent=False)

    @staticmethod
    def _sample_diverse_vectors(pool: torch.Tensor, k: int) -> torch.Tensor:
        if pool.size(0) == 0:
            raise RuntimeError("Cannot bootstrap RVQ codebooks from an empty feature pool.")
        if pool.size(0) <= k:
            repeat = (k + pool.size(0) - 1) // pool.size(0)
            return pool.repeat((repeat, 1))[:k]

        normalized = F.normalize(pool, dim=1)
        chosen = [int(torch.randint(pool.size(0), (1,), device=pool.device).item())]
        min_distance = (1.0 - torch.matmul(normalized, normalized[chosen[0] : chosen[0] + 1].t())).squeeze(1)
        for _ in range(1, k):
            next_index = int(torch.argmax(min_distance).item())
            chosen.append(next_index)
            dist_next = (1.0 - torch.matmul(normalized, normalized[next_index : next_index + 1].t())).squeeze(1)
            min_distance = torch.minimum(min_distance, dist_next)
        return pool[torch.tensor(chosen, device=pool.device, dtype=torch.long)]

    @torch.no_grad()
    def bootstrap_from_feature_map(self, z0: torch.Tensor, max_tokens: int = 2048) -> None:
        residual = z0.permute(0, 2, 3, 1).contiguous().view(-1, z0.size(1)).float()
        if residual.size(0) > max_tokens:
            keep = torch.randperm(residual.size(0), device=residual.device)[:max_tokens]
            residual = residual.index_select(0, keep)

        working = residual
        for embedding in self.levels:
            code = self._sample_diverse_vectors(working, embedding.num_embeddings)
            embedding.weight.data.copy_(code.to(embedding.weight.dtype))
            sim = F.normalize(working, dim=1) @ F.normalize(code, dim=1).t()
            assign = sim.argmax(dim=1)
            working = working - code.index_select(0, assign)
        self._bootstrapped.fill_(True)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, code_dim, height, width = x.shape
        residual = x.permute(0, 2, 3, 1).contiguous().view(-1, code_dim)
        out = torch.zeros_like(residual)
        indices = []
        for embedding in self.levels:
            code = embedding.weight.data
            r = F.normalize(residual - out, dim=1)
            c = F.normalize(code, dim=1).t()
            sim = r @ c
            ix = sim.argmax(1)
            out = out + code[ix]
            indices.append(ix.view(batch_size, height, width))
        z = out.view(batch_size, height, width, code_dim).permute(0, 3, 1, 2).contiguous()
        idx = torch.stack(indices, dim=1)
        return z, idx


class PeRVQEncoder(nn.Module):
    def __init__(
        self,
        *,
        code_dim: int,
        rvq_levels: int,
        rvq_m: int,
        use_amp: bool,
        low_stage: int,
        mid_stage: int,
        high_stage: int,
        low_channels: int,
        mid_channels: int,
        high_channels: int,
        target_stride: int,
        use_multiscale_fusion: bool,
        use_skip_connections: bool,
        use_detail_enhance: bool,
        low_weight: float,
        mid_weight: float,
        high_weight: float,
        skip_weight: float,
        detail_weight: float,
        low_detail_weight: float,
        mid_detail_weight: float,
        max_token_count: int,
        shared_latent: bool,
        token_reuse: bool,
        feature_reuse: bool,
        global_encoding_mode: str,
        memory_efficient_mode: bool,
        log_shapes: bool,
    ) -> None:
        super().__init__()
        self.use_amp = bool(use_amp)
        self.code_dim = int(code_dim)
        self.low_stage = int(low_stage)
        self.mid_stage = int(mid_stage)
        self.high_stage = int(high_stage)
        self.target_stride = int(target_stride)
        self.use_multiscale_fusion = bool(use_multiscale_fusion)
        self.use_skip_connections = bool(use_skip_connections)
        self.use_detail_enhance = bool(use_detail_enhance)
        self.low_weight = float(low_weight)
        self.mid_weight = float(mid_weight)
        self.high_weight = float(high_weight)
        self.skip_weight = float(skip_weight)
        self.detail_weight = float(detail_weight)
        self.low_detail_weight = float(low_detail_weight)
        self.mid_detail_weight = float(mid_detail_weight)
        self.max_token_count = int(max_token_count)
        self.shared_latent = bool(shared_latent)
        self.token_reuse = bool(token_reuse)
        self.feature_reuse = bool(feature_reuse)
        self.global_encoding_mode = str(global_encoding_mode)
        self.memory_efficient_mode = bool(memory_efficient_mode)
        self.log_shapes = bool(log_shapes)

        self.feats = _mnetv3_small_backbone()
        self.low_proj = FixedChannelProjector(int(low_channels), self.code_dim)
        self.mid_proj = FixedChannelProjector(int(mid_channels), self.code_dim)
        self.high_proj = FixedChannelProjector(int(high_channels), self.code_dim)
        self.rvq = RVQ(levels=rvq_levels, code_dim=self.code_dim, codebook_size=rvq_m)
        self.gem = GeM()
        self.last_debug: dict[str, tuple[int, ...] | str] = {}

        for param in self.feats.parameters():
            param.requires_grad_(False)

    def _extract_backbone_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        low = mid = high = None
        y = x
        for index, layer in enumerate(self.feats):
            y = layer(y)
            if index == self.low_stage:
                low = y
            if index == self.mid_stage:
                mid = y
            if index == self.high_stage:
                high = y
        if low is None or mid is None or high is None:
            raise RuntimeError(
                f"Encoder stage capture failed. Got low={low is not None}, mid={mid is not None}, high={high is not None}."
            )
        return low, mid, high

    def _target_hw(self, x: torch.Tensor, high: torch.Tensor) -> tuple[int, int]:
        if self.target_stride > 0:
            target_hw = (
                max(1, int(x.shape[-2] // self.target_stride)),
                max(1, int(x.shape[-1] // self.target_stride)),
            )
        else:
            target_hw = high.shape[-2], high.shape[-1]
        if self.memory_efficient_mode and self.max_token_count > 0:
            tokens = max(1, target_hw[0] * target_hw[1])
            if tokens > self.max_token_count:
                scale = (self.max_token_count / float(tokens)) ** 0.5
                target_hw = (
                    max(1, int(target_hw[0] * scale)),
                    max(1, int(target_hw[1] * scale)),
                )
        return target_hw

    def encode_continuous(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, tuple[int, ...] | str | int]]:
        low, mid, high = self._extract_backbone_features(x)
        target_hw = self._target_hw(x, high)
        low_proj = _resize_feature(self.low_proj(low), target_hw)
        mid_proj = _resize_feature(self.mid_proj(mid), target_hw)
        high_proj = _resize_feature(self.high_proj(high), target_hw)

        if self.use_multiscale_fusion:
            fused = self.high_weight * high_proj + self.mid_weight * mid_proj + self.low_weight * low_proj
        else:
            fused = high_proj

        if self.use_skip_connections:
            fused = fused + self.skip_weight * (mid_proj + 0.5 * low_proj)

        if self.use_detail_enhance:
            detail = self.low_detail_weight * _high_pass(low_proj) + self.mid_detail_weight * _high_pass(mid_proj)
            fused = fused + self.detail_weight * detail

        fused = F.group_norm(fused.float(), num_groups=1).to(fused.dtype)
        debug = {
            "low_shape": tuple(low.shape),
            "mid_shape": tuple(mid.shape),
            "high_shape": tuple(high.shape),
            "low_proj_shape": tuple(low_proj.shape),
            "mid_proj_shape": tuple(mid_proj.shape),
            "high_proj_shape": tuple(high_proj.shape),
            "fused_shape": tuple(fused.shape),
            "token_stride": self.target_stride,
            "encoder_variant": "multiscale_pyramid_rvq",
            "max_token_count": self.max_token_count,
            "shared_latent": self.shared_latent,
            "token_reuse": self.token_reuse,
            "feature_reuse": self.feature_reuse,
            "global_encoding_mode": self.global_encoding_mode,
            "memory_efficient_mode": self.memory_efficient_mode,
        }
        self.last_debug = debug
        return fused, debug

    @torch.no_grad()
    def bootstrap_codebooks(self, x: torch.Tensor, max_tokens: int, logger=None) -> None:
        if bool(self.rvq._bootstrapped.item()):
            return
        z0, debug = self.encode_continuous(x)
        self.rvq.bootstrap_from_feature_map(z0, max_tokens=max_tokens)
        if logger:
            logger.info(
                "encoder codebook bootstrap complete | fused_shape=%s | codebook_tokens=%d",
                debug["fused_shape"],
                max_tokens,
            )

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x.to(memory_format=torch.channels_last)
        with amp_autocast_context(use_amp=self.use_amp and x.is_cuda, device_type=x.device.type):
            z0, debug = self.encode_continuous(x)
            z, idx = self.rvq(z0)
            zg = self.gem(z)
        if self.log_shapes:
            debug = dict(debug)
            debug["quantized_shape"] = tuple(z.shape)
            debug["pooled_shape"] = tuple(zg.shape)
            self.last_debug = debug
        return z, idx, zg


def build_encoder(device: torch.device, cfg: dict, use_amp: bool | None = None) -> PeRVQEncoder:
    encoder_cfg = cfg["encoder"]
    resolved_use_amp = bool(cfg["training"]["use_amp"]) and device.type == "cuda" if use_amp is None else bool(use_amp)
    encoder = PeRVQEncoder(
        code_dim=int(encoder_cfg["token_dim"]),
        rvq_levels=int(encoder_cfg["rvq_levels"]),
        rvq_m=int(encoder_cfg["codebook_size"]),
        use_amp=resolved_use_amp,
        low_stage=int(encoder_cfg["encoder_low_stage"]),
        mid_stage=int(encoder_cfg["encoder_mid_stage"]),
        high_stage=int(encoder_cfg["encoder_high_stage"]),
        low_channels=int(encoder_cfg["encoder_low_channels"]),
        mid_channels=int(encoder_cfg["encoder_mid_channels"]),
        high_channels=int(encoder_cfg["encoder_high_channels"]),
        target_stride=int(encoder_cfg["target_stride"]),
        use_multiscale_fusion=bool(encoder_cfg["multi_scale_fusion"]),
        use_skip_connections=bool(encoder_cfg["skip_connections"]),
        use_detail_enhance=bool(encoder_cfg["detail_enhance"]),
        low_weight=float(encoder_cfg["low_weight"]),
        mid_weight=float(encoder_cfg["mid_weight"]),
        high_weight=float(encoder_cfg["high_weight"]),
        skip_weight=float(encoder_cfg["skip_weight"]),
        detail_weight=float(encoder_cfg["detail_weight"]),
        low_detail_weight=float(encoder_cfg["low_detail_weight"]),
        mid_detail_weight=float(encoder_cfg["mid_detail_weight"]),
        max_token_count=int(encoder_cfg["max_token_count"]),
        shared_latent=bool(encoder_cfg["shared_latent"]),
        token_reuse=bool(encoder_cfg["token_reuse"]),
        feature_reuse=bool(encoder_cfg["feature_reuse"]),
        global_encoding_mode=str(encoder_cfg["global_encoding_mode"]),
        memory_efficient_mode=bool(encoder_cfg["memory_efficient_mode"]),
        log_shapes=bool(encoder_cfg["log_shapes"] or cfg["logging"]["log_shapes"]),
    )
    return encoder.to(device).eval()


@torch.no_grad()
def load_tensor_fast(
    path: str,
    device: torch.device,
    size: int,
    *,
    sample_id: str | None = None,
    data_root: str | None = None,
    stage: str = "token table build",
) -> torch.Tensor:
    image = read_image_bgr(
        path,
        stage=stage,
        sample_id=sample_id,
        data_root=data_root,
        raised_from="src\\rl_detection\\encoders\\pervq.py:load_tensor_fast",
    )
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    return tensor.unsqueeze(0).to(device)


@torch.no_grad()
def build_token_table(
    encoder: PeRVQEncoder,
    samples: list[dict],
    device: torch.device,
    cfg: dict,
    logger=None,
    use_pin_memory: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int], tuple[int, int], list[torch.Tensor], list[dict]]:
    class SampleDataset(Dataset):
        def __init__(self, items: list[dict]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int) -> dict:
            return self.items[index]

    def collate_fn(batch: list[dict]):
        return batch

    table_batch = int(cfg["train"]["table_batch"])
    table_workers = int(cfg["train"]["table_workers"])
    table_fp16 = bool(cfg["train"]["table_fp16"])
    image_size = int(cfg["encoder"]["image_size"])
    rvq_levels = int(cfg["encoder"]["rvq_levels"])
    bootstrap_images = max(1, int(cfg["encoder"]["codebook_bootstrap_images"]))
    bootstrap_tokens = max(128, int(cfg["encoder"]["codebook_bootstrap_tokens"]))
    use_pin_memory = device.type == "cuda" if use_pin_memory is None else bool(use_pin_memory)

    loader = DataLoader(
        SampleDataset(samples),
        batch_size=table_batch,
        shuffle=False,
        num_workers=table_workers,
        pin_memory=use_pin_memory,
        collate_fn=collate_fn,
    )

    bootstrap_tensors: list[torch.Tensor] = []
    for sample in samples[:bootstrap_images]:
        try:
            bootstrap_tensors.append(
                load_tensor_fast(
                    sample["img"],
                    device=device,
                    size=image_size,
                    sample_id=sample.get("id"),
                    data_root=sample.get("data_root"),
                    stage="encoder bootstrap",
                )
            )
        except ImageReadError as exc:
            if logger:
                logger.error("%s", exc)
    if bootstrap_tensors:
        encoder.bootstrap_codebooks(torch.cat(bootstrap_tensors, dim=0), max_tokens=bootstrap_tokens, logger=logger)

    dtype = torch.float16 if table_fp16 else torch.float32
    z_chunks: list[torch.Tensor] = []
    idx_chunks: list[torch.Tensor] = []
    id_to_index: dict[str, int] = {}
    valid_samples: list[dict] = []
    skipped_samples: list[dict] = []
    height = width = -1
    shape_logged = False

    offset = 0
    count = len(samples)
    if logger:
        logger.info(
            "token table build starting | samples=%d | batch_size=%d | workers=%d | pin_memory=%s | token_stride=%s | max_tokens=%s | rvq_levels=%d | codebook=%d",
            count,
            table_batch,
            table_workers,
            use_pin_memory,
            cfg["model"].get("token_stride"),
            cfg["encoder"].get("max_token_count"),
            rvq_levels,
            int(cfg["encoder"]["codebook_size"]),
        )
    progress = tqdm(
        loader,
        desc="Stage token-table",
        total=len(loader),
        ascii=True,
        dynamic_ncols=True,
        leave=False,
        mininterval=0.5,
    )
    for batch_index, batch in enumerate(progress, start=1):
        tensors: list[torch.Tensor] = []
        valid_batch: list[dict] = []
        for sample in batch:
            try:
                tensor = load_tensor_fast(
                    sample["img"],
                    device=device,
                    size=image_size,
                    sample_id=sample.get("id"),
                    data_root=sample.get("data_root"),
                    stage="token table build",
                )
            except ImageReadError as exc:
                skipped_samples.append(sample)
                if logger:
                    logger.error("%s", exc)
                continue
            tensors.append(tensor)
            valid_batch.append(sample)

        if not tensors:
            if logger:
                logger.warning(
                    "token table batch skipped | batch=%d/%d | all samples in this batch were unreadable",
                    batch_index,
                    len(loader),
                )
            continue

        batch_x = torch.cat(tensors, dim=0)
        z, idx, _ = encoder(batch_x)
        if logger and encoder.log_shapes and not shape_logged:
            logger.info("encoder shape trace | %s", encoder.last_debug)
            shape_logged = True
        z_cpu = (z.half() if table_fp16 else z.float()).cpu()
        idx_cpu_batch = idx.cpu().short()
        z_chunks.append(maybe_pin_tensor(z_cpu.to(dtype), use_pin_memory))
        idx_chunks.append(maybe_pin_tensor(idx_cpu_batch, use_pin_memory))
        if height < 0 or width < 0:
            _, _, height, width = z_cpu.shape
        batch_size = z_cpu.size(0)
        for local_idx, sample in enumerate(valid_batch):
            id_to_index[sample["id"]] = offset + local_idx
        valid_samples.extend(valid_batch)
        offset += batch_size
        progress.set_postfix(samples=f"{offset}/{count}")
        if logger and (batch_index == 1 or batch_index == len(loader) or batch_index % max(1, len(loader) // 5) == 0):
            logger.info(
                "token table progress | batch=%d/%d | valid_samples=%d/%d | skipped=%d",
                batch_index,
                len(loader),
                offset,
                count,
                len(skipped_samples),
            )

    progress.close()

    if not z_chunks or offset == 0:
        raise RuntimeError(
            "token table build could not find a single readable training image. "
            "Check the error log for the failing image paths and run scripts\\check_dataset.py."
        )

    z_grid_cpu = maybe_pin_tensor(torch.cat(z_chunks, dim=0), use_pin_memory)
    idx_cpu = maybe_pin_tensor(torch.cat(idx_chunks, dim=0), use_pin_memory)

    codebooks = []
    for level in range(rvq_levels):
        code = encoder.rvq.levels[level].weight.detach().cpu().float()
        codebooks.append(code)
    if logger:
        logger.info(
            "token table build finished | valid_samples=%d | skipped_samples=%d | grid_hw=%s",
            len(valid_samples),
            len(skipped_samples),
            (height, width),
        )
        if skipped_samples:
            skipped_ids = ", ".join(sample["id"] for sample in skipped_samples[:8])
            logger.warning(
                "token table build skipped unreadable samples | count=%d | examples=%s",
                len(skipped_samples),
                skipped_ids,
            )
    return z_grid_cpu, idx_cpu, id_to_index, (height, width), codebooks, valid_samples

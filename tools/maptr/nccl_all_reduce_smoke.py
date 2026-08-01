#!/usr/bin/env python3
"""Minimal NCCL collective smoke test for the visible GPUs."""
import os

import torch
import torch.distributed as dist


def main():
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    value = torch.tensor([float(rank + 1)], device='cuda')
    dist.all_reduce(value)
    print(
        'rank={} local_rank={} device={} all_reduce={}'.format(
            rank, os.environ.get('LOCAL_RANK'), torch.cuda.current_device(),
            value.item()),
        flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()

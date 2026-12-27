"""Print a PyTorch trace for tests/check.cpp without changing bundled fixtures."""
import argparse
from pathlib import Path
import torch
from compress import decode


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    net = decode(parser.parse_args().model.read_bytes())
    ids = torch.tensor([[3, 7, 0, 2, 10, 2, 0, 7]])
    scores, routes = net(ids)
    for token, pair, row in zip(ids[0], routes[0], scores[0]):
        print(int(token), *pair.tolist(), *row.tolist())


if __name__ == "__main__":
    main()

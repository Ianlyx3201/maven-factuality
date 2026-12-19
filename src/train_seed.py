"""Run the frozen trainer with the four RNG calls used for the paper."""
import argparse
import hashlib
from pathlib import Path
import sys


def training_source(seed):
    data = Path(__file__).with_name("train.py").read_bytes()
    if hashlib.sha256(data).hexdigest() != "598f93b9f2030b434926472357bc5ffab8371f5bd48d8c47c43ed0b036787f8b":
        raise ValueError("Expected the original trainer with LF line endings")
    source = data.decode("utf-8")
    for call in ("random.seed", "torch.manual_seed", "torch.cuda.manual_seed_all",
                 "torch.Generator().manual_seed"):
        if source.count(call + "(42)") != 1:
            raise ValueError(f"Unexpected seed call for {call}")
        source = source.replace(call + "(42)", f"{call}({seed})")
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(42, 43, 44))
    seed = parser.parse_args().seed
    source = training_source(seed)
    target = Path("models") / f"seed{seed}"
    target.mkdir(parents=True, exist_ok=False)
    sys.argv = ["train.py", "--epochs", "3", "--batch-size", "8", "--sampling",
                "sqrt", "--log-every", "200", "--output-dir", str(target)]
    exec(compile(source, "train.py", "exec"), {"__name__": "__main__"})

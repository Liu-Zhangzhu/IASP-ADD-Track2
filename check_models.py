"""Optional component checks with user-provided checkpoints."""
import sys
import json
import numpy as np
import torch
from iasp.editor import load_editor, revise
from iasp.rare import HalfResNet34, classify, flags
from iasp.core import parse

if __name__ == "__main__":
    net = load_editor(sys.argv[1])
    dim = net.verifier.audio.in_features
    torch.manual_seed(7)
    with open("example.jsonl", encoding="utf8") as f:
        row = json.load(f)
    vec = {s:torch.randn(dim) for x in [row["base"],*row["donors"]] for s in parse(x)[0]}
    y = revise(net,row["base"],row["donors"],torch.randn(16,dim),vec)
    assert parse(y)[1] == "Fake"
    print("Editor OK")
    if len(sys.argv)>2:
        model = HalfResNet34()
        model.load_state_dict(torch.load(sys.argv[2], map_location="cpu", weights_only=True)["state"])
        x = np.random.default_rng(0).normal(0,.1,32000)
        assert not any(flags(x))
        x[12000:13000] = 0
        assert flags(x)[0] and classify(model,x)["label"]=="fake"
        print("Classifier OK")

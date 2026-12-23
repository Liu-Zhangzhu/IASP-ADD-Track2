"""Score one 16 kHz WAV file on CPU."""
import argparse
import json
import torch
import soundfile as sf
from .rare import classify, HalfResNet34

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("checkpoint")
    cli.add_argument("wav")
    args=cli.parse_args()
    model=HalfResNet34()
    model.load_state_dict(torch.load(args.checkpoint,map_location="cpu",weights_only=True)["state"])
    x,sr=sf.read(args.wav,dtype="float32",always_2d=True)
    if sr!=16000:
        cli.error("Expected 16 kHz WAV")
    print(json.dumps(classify(model,x.mean(1))))

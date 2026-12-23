import math
import torch
import torch.nn.functional as F
from .core import edit

class Verifier(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.audio = torch.nn.Linear(dim,64,bias=False)
        self.query = torch.nn.Linear(dim,64,bias=False)
        self.out = torch.nn.Sequential(torch.nn.Linear(128,64),torch.nn.GELU(),torch.nn.Linear(64,1))

    def forward(self,a,t):
        t = self.query(F.normalize(t,dim=-1)*16)
        a = self.audio(F.normalize(a,dim=-1)*16)
        weights = torch.softmax((a*t[:,None]).sum(-1)/8,dim=-1)
        context = (weights[:,:,None]*a).sum(1)
        return self.out(torch.cat([t*context, (t-context).abs()],dim=-1)).squeeze(-1)

class Editor(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.verifier=Verifier(dim)
        self.context=torch.nn.Linear(dim,32)
        self.text=torch.nn.Linear(dim,32)
        self.head=torch.nn.Sequential(torch.nn.Linear(104,64),torch.nn.GELU(),
                                      torch.nn.Linear(64,1))

    def forward(self,a,old,new,context,slot):
        match=self.verifier(a,new)-self.verifier(a,old)
        project=lambda x: self.text(F.normalize(x,dim=-1)*16)
        c=self.context(F.normalize(context,dim=-1)*16)
        z=torch.cat([project(old),project(new),c,slot,match[:,None]],dim=-1)
        return self.head(z).squeeze(-1)

def load_editor(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Editor(state["verifier.audio.weight"].shape[1])
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def revise(model, base, donors, audio, vectors):
    """CPU inference. vectors maps each stripped section string to a 1D tensor."""
    def score(parts, i, new):
        old = parts[i]
        slot = [float(i == j) for j in range(5)] + [
            0., math.log((1+len(new.split()))/(1+len(old.split())))]
        context = torch.stack([vectors[s].float() for s in parts]).mean(0)
        return model(audio.float()[None], vectors[old].float()[None],
                     vectors[new].float()[None], context[None], torch.tensor([slot])).item()
    return edit(base, donors, score)

"""Two separate GPU stages using the competition-era swift.llm API."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from xml.etree.ElementTree import ParseError
import torch
from .core import parse, with_label
from .editor import load_editor, revise

PREFIX = "<Evidence>\n<Spectral>"
ARMS = ("dpo", "lora", "baseline")


def generate(args, rows):
    from swift.llm import InferRequest, PtEngine, RequestConfig, get_template
    torch.manual_seed(42)
    engine = PtEngine(str(args.weights), torch_dtype=torch.bfloat16,
                      model_type="qwen2_5_omni", attn_impl="sdpa", max_batch_size=1)
    if getattr(engine.model, "has_talker", False) and hasattr(engine.model, "disable_talker"):
        engine.model.disable_talker()
    template = get_template("qwen2_5_omni", engine.processor,
                            response_prefix=PREFIX, max_length=4096)
    config = RequestConfig(temperature=0, top_p=1, max_tokens=768)
    for name in ("lora", "dpo"):
        engine._add_adapter(str(getattr(args,name).resolve(strict=True)), name)
    engine.model.eval()
    for row in rows:
        if row["label"] not in ("real", "fake"):
            raise ValueError("Use lower-case labels")
        reports = {}
        for arm in ARMS:
            ctx = engine.model.disable_adapter() if arm=="baseline" else nullcontext()
            if arm!="baseline":
                engine.model.set_adapter(arm)
            req = InferRequest(messages=with_label(row["messages"],row["label"]), audios=[row["audio"]])
            with ctx:
                res = engine.infer([req],config,template=template,use_tqdm=False)
            text = res[0].choices[0].message.content
            reports[arm] = text if text.startswith(PREFIX) else PREFIX+text
        yield dict(row,reports=reports)


def valid(report, label):
    try:
        return parse(report)[1].lower()==label
    except (ParseError,ValueError):
        return False


def edit_reports(args, rows):
    from swift.llm import get_model_tokenizer, get_template
    model, proc = get_model_tokenizer(str(args.weights),torch_dtype=torch.bfloat16,
                 device_map="cuda:0",model_type="qwen2_5_omni",attn_impl="sdpa")
    thinker = model.eval().requires_grad_(False).thinker
    template = get_template("qwen2_5_omni",proc,max_length=4096)
    template.set_mode("pt")
    editor = load_editor(args.editor)
    for row in rows:
        reports = [row["reports"][k] for k in ARMS if valid(row["reports"][k],row["label"])]
        if not reports:
            raise ValueError(f"No valid candidate for {row['id']}")
        output = reports[0]
        if len(reports)==3:
            data = dict(id=row["id"],messages=row["messages"],audios=[row["audio"]])
            batch = template.data_collator([template.encode(data)])
            feats = thinker.get_audio_features(batch["input_features"].cuda(),batch["feature_attention_mask"].cuda())
            audio = torch.nn.functional.adaptive_avg_pool1d(feats.T[None].float(),16)[0].T.cpu().half()
            texts = sorted({s for r in reports for s in parse(r)[0]})
            tokens = proc.tokenizer(texts,padding=True,truncation=True,max_length=180,
                                    return_tensors="pt",add_special_tokens=False).to("cuda:0")
            mask = tokens.attention_mask.unsqueeze(-1)
            vec = thinker.get_input_embeddings()(tokens.input_ids).float()
            vectors = ((vec*mask).sum(1)/mask.sum(1).clamp_min(1)).cpu().half()
            output = revise(editor,reports[0],reports[1:],audio,dict(zip(texts,vectors)))
        yield dict(id=row["id"],label=row["label"],report=output,valid_arms=len(reports))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=["generate","edit"])
    for key in ("weights","input","output","lora","dpo","editor"):
        cli.add_argument("--"+key,type=Path,required=key in ("weights","input","output"))
    args = cli.parse_args()
    if args.stage=="generate" and not (args.lora and args.dpo):
        cli.error("Provide --lora and --dpo")
    if args.stage=="edit" and not args.editor:
        cli.error("Provide --editor")
    fn = generate if args.stage=="generate" else edit_reports
    with args.input.open(encoding="utf8") as stream, args.output.open("x",encoding="utf8") as out, torch.inference_mode():
        for item in fn(args,(json.loads(line) for line in stream if line.strip())):
            print(json.dumps(item,ensure_ascii=False),file=out,flush=True)

"""Run a JSONL postprocessing job. No network or model download."""
import json
import sys
from .core import dove, edit, with_label, joint_score


def process(row):
    label = dove(*[row[k] for k in ("veri","pella","arena","anti")])
    messages = with_label(row["messages"], label)
    from .core import parse
    if parse(row["base"])[1].lower() != label:
        raise ValueError("Regenerate base report using fixed label")
    report = edit(row["base"], row["donors"], lambda parts,i,text: row["gains"][str(i)][text])
    return dict(file_id=row["id"], label=label, report=report, messages=messages)


if __name__ == "__main__":
    with open(sys.argv[1],encoding="utf8") as stream:
        for line in stream:
            print(json.dumps(process(json.loads(line)),ensure_ascii=False))

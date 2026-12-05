from pathlib import Path
import random,json,argparse,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(); p.add_argument("--seed",type=int,default=42); a=p.parse_args()
df=pd.read_csv(ROOT/"dataset"/"conditions.csv"); ids=list(range(len(df))); random.Random(a.seed).shuffle(ids)
cut=int(.8*len(ids)); split={"train":ids[:cut],"test":ids[cut:]}
(ROOT/"dataset"/"split.json").write_text(json.dumps(split,indent=2),encoding="utf-8")
print("Train:",len(split["train"]),"Test:",len(split["test"]))

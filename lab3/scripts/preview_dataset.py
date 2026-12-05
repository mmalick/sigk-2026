from pathlib import Path
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]; files=sorted((ROOT/"dataset"/"images").glob("*.png"))[:36]
if not files: raise SystemExit("Brak obrazów w dataset/images")
sheet=Image.new("RGB",(900,900),"white"); d=ImageDraw.Draw(sheet)
for i,f in enumerate(files):
    im=Image.open(f).convert("RGB"); im.thumbnail((128,128)); x=(i%6)*150; y=(i//6)*150
    sheet.paste(im,(x,y+18)); d.text((x+2,y+2),f.name,fill="black")
out=ROOT/"results"/"dataset_preview.png"; out.parent.mkdir(exist_ok=True); sheet.save(out); print(out)

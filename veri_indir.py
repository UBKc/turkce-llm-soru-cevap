import urllib.request
from pathlib import Path

# squad-tr lisansi cc by-nc-nd 4.0, veriyi repoya koymuyorum, buradan indiriliyor
ADRESLER = {
    "xquad.tr.json": "https://raw.githubusercontent.com/google-deepmind/xquad/master/xquad.tr.json",
    "squad-tr-train-v1.0.0.json.gz": "https://github.com/boun-tabi/squad-tr/raw/beta/data/squad-tr-train-v1.0.0.json.gz",
    "squad-tr-dev-v1.0.0.json.gz": "https://github.com/boun-tabi/squad-tr/raw/beta/data/squad-tr-dev-v1.0.0.json.gz",
}

if __name__ == "__main__":
    klasor = Path(__file__).parent / "data"
    klasor.mkdir(exist_ok=True)
    for ad, adres in ADRESLER.items():
        hedef = klasor / ad
        if not hedef.exists():
            urllib.request.urlretrieve(adres, hedef)
        print(hedef, hedef.stat().st_size, "bayt")

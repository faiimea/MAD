from pathlib import Path
import argparse, csv, hashlib, os, tarfile

D = Path(__file__).resolve().parent / "data"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["test", "all"], default="all")
    parser.add_argument("--archives", type=Path, default=D / "archives")
    parser.add_argument(
        "--output", type=Path, default=Path(os.getenv("MAD_DATA", D / "frames"))
    )
    args = parser.parse_args()
    rows = list(csv.DictReader((D / "clips.csv").open()))
    for split in ["test"] if args.split == "test" else ["test", "val", "train"]:
        clips = [r for r in rows if r["split"] == split]
        for j in range(0, len(clips), 200):
            path = args.archives / f"{split}_{j//200:02d}.tar"
            with tarfile.open(path, "r:") as tar:
                for row in clips[j : j + 200]:
                    dst = (args.output / row["path"]).resolve()
                    if args.output.resolve() not in dst.parents:
                        raise ValueError(dst)
                    images = {}
                    h = hashlib.sha256()
                    for i in range(1, 49):
                        name = f"{i:04d}.png"
                        item = tar.next()
                        if (
                            not item
                            or not item.isfile()
                            or item.name != row["path"] + "/" + name
                            or item.size > 4000000
                        ):
                            raise ValueError(f"Unexpected entry in {path}")
                        data = tar.extractfile(item).read()
                        h.update(data)
                        images[name] = data
                    if h.hexdigest() != row["sha256"]:
                        raise ValueError(row["path"])
                    dst.mkdir(exist_ok=True, parents=True)
                    for name, data in images.items():
                        file = dst / name
                        if file.exists():
                            if file.read_bytes() != data:
                                raise FileExistsError(file)
                        else:
                            with file.open("xb") as f:
                                f.write(data)
                if tar.next() is not None:
                    raise ValueError(path)
            print(path.name, "verified", flush=True)


if __name__ == "__main__":
    main()

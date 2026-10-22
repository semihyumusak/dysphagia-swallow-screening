import argparse
import sys

from . import data, pipeline, swallow_detect, synthetic


def main(argv=None):
    p = argparse.ArgumentParser(prog="dysphagia")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inspect", help="Veri yapısını yazdır (şemayı doldurmak için)")
    a.add_argument("--data", required=True)
    b = sub.add_parser("run", help="Her iki görevi çalıştır")
    b.add_argument("--data", required=True)
    b.add_argument("--schema", default="configs/schema.yaml")
    b.add_argument("--out", default="results")
    z = sub.add_parser("zenodo", help="Zenodo 4539695 yutma olayı tespiti")
    z.add_argument("--data", required=True)
    z.add_argument("--out", default="results")
    c = sub.add_parser("synthetic", help="Sentetik veri üret (yalnızca boru hattı testi)")
    c.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.cmd == "inspect":
        data.inspect(args.data)
    elif args.cmd == "run":
        pipeline.run(args.data, args.schema, args.out)
    elif args.cmd == "zenodo":
        swallow_detect.run(args.data, args.out)
    else:
        synthetic.make(args.out)


if __name__ == "__main__":
    sys.exit(main())

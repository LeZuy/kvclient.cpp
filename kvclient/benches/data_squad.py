#!/usr/bin/env python3
"""Turns SQuAD into a request sequence for kvc-bench (one JSON object per line).

    python3 prepare_squad.py --shared 50 --docs 20 --out data/s050-d20.jsonl

Each request = one document (consecutive paragraphs of one Wikipedia article) followed by one question.
SQuAD does not say who asks what, so that part is synthetic:
  - every user sends the same number of requests, in random order;
  - --shared % of the requests are about one of --docs documents that all users share,
    picked with a Zipf(--zipf) popularity; otherwise it is about one of the user's own documents.
With the same --seed, changing --shared or --docs changes nothing else: users, order and private documents stay.

Only the standard library is needed (Python >= 3.6). SQuAD 1.1 is distributed under CC BY-SA 4.0.
"""
import argparse
import json
import os
import random
import sys
import urllib.request

URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v1.1.json"
CHARS_PER_TOKEN = 4.6                 # rough, for English with the Qwen2.5 tokenizer; kvc-bench records exact counts
DOC_TOKENS = (300, 600, 1000)         # target lengths, used in turn


def download(path):
    print("downloading %s" % URL)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        urllib.request.urlretrieve(URL, path + ".tmp")
    except OSError as e:
        sys.exit("cannot download SQuAD (%s).\nOn a machine with internet access (login node), run once:\n"
                 "    python3 %s --download-only --squad %s" % (e, sys.argv[0], path))
    os.replace(path + ".tmp", path)


def build_docs(squad, n_docs, rng):
    """n_docs disjoint documents: (text, [questions])"""
    articles = [a["paragraphs"] for a in squad["data"]]
    rng.shuffle(articles)
    docs = []
    pos = [0] * len(articles)
    a = 0
    while len(docs) < n_docs:
        if all(p >= len(x) for p, x in zip(pos, articles)):
            sys.exit("SQuAD file too small for %d documents" % n_docs)
        art, k = articles[a], pos[a]
        target = DOC_TOKENS[len(docs) % len(DOC_TOKENS)] * CHARS_PER_TOKEN
        text, questions = [], []
        while k < len(art) and sum(map(len, text)) < 0.85 * target:
            text.append(art[k]["context"].strip())
            questions += [q["question"].strip() for q in art[k]["qas"]]
            k += 1
        pos[a] = k
        a = (a + 1) % len(articles)   # neighbouring documents come from different articles
        if sum(map(len, text)) >= 0.85 * target and questions:
            rng.shuffle(questions)
            docs.append(("\n".join(text), questions))
    return docs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--squad", default="data/dev-v1.1.json", help="downloaded if missing")
    ap.add_argument("--out", help="output .jsonl")
    ap.add_argument("--users", type=int, default=20)
    ap.add_argument("--requests", type=int, default=100)
    ap.add_argument("--shared", type=int, default=50, help="%% of requests about shared documents")
    ap.add_argument("--docs", type=int, default=20, help="number of shared documents")
    ap.add_argument("--private-docs", type=int, default=2, help="documents of each user")
    ap.add_argument("--zipf", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--download-only", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(args.squad):
        download(args.squad)
    if args.download_only:
        return
    if not args.out:
        ap.error("--out is required")
    if not 0 <= args.shared <= 100 or min(args.users, args.requests, args.docs, args.private_docs) < 1:
        ap.error("bad argument")

    with open(args.squad, encoding="utf-8") as f:
        squad = json.load(f)

    # private documents first, so that --docs does not change them
    n_priv = args.users * args.private_docs
    docs = build_docs(squad, n_priv + args.docs, random.Random(args.seed))

    # every random number is drawn whether it is used or not: that keeps the sequences comparable
    rng = random.Random(args.seed + 1000003)
    users = [i % args.users for i in range(args.requests)]
    rng.shuffle(users)
    u_shareds = [(i + 0.5) / args.requests for i in range(args.requests)]  # evenly spread: exactly --shared % fall below
    rng.shuffle(u_shareds)
    weights = [(r + 1) ** -args.zipf for r in range(args.docs)]
    total = sum(weights)

    next_q = {}
    n_shared = n_repeat = 0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".tmp", "w", encoding="utf-8") as out:
        for user, u_shared in zip(users, u_shareds):
            u_doc, u_priv = rng.random(), rng.randrange(args.private_docs)
            shared = u_shared * 100 < args.shared
            if shared:
                x, d = u_doc * total, 0
                while d < args.docs - 1 and x >= weights[d]:
                    x -= weights[d]
                    d += 1
                d += n_priv
            else:
                d = user * args.private_docs + u_priv
            text, questions = docs[d]
            k = next_q.get(d, 0)      # a new question each time, until the document has no more
            next_q[d] = k + 1
            n_shared += shared
            n_repeat += k >= len(questions)
            out.write(json.dumps({
                "user": user, "doc": d, "shared": int(shared),
                "p_shared": args.shared, "n_docs": args.docs,
                "prompt": "%s\n\nQuestion: %s\nAnswer:" % (text, questions[k % len(questions)]),
            }, ensure_ascii=False) + "\n")
    os.replace(args.out + ".tmp", args.out)

    print("%s: %d requests, %d users, %d about shared documents, %d different documents, %d repeated prompts"
          % (args.out, args.requests, args.users, n_shared, len(next_q), n_repeat))


if __name__ == "__main__":
    main()

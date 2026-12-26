import argparse
import json
import os
import random
import sys
import urllib.request

URL = "https://raw.githubusercontent.com/nyu-mll/quality/main/data/v1.0.1/"
FILES = ("QuALITY.v1.0.1.htmlstripped.dev", "QuALITY.v1.0.1.htmlstripped.train")


def download(directory):
    os.makedirs(directory, exist_ok=True)
    for name in FILES:
        path = os.path.join(directory, name)
        if os.path.exists(path):
            continue
        print("downloading %s" % (URL + name))
        try:
            urllib.request.urlretrieve(URL + name, path + ".tmp")
        except OSError as e:
            sys.exit("cannot download QuALITY (%s).\nOn a machine with internet access (login node), run once:\n"
                     "    python3 %s --download-only --quality %s" % (e, sys.argv[0], directory))
        os.replace(path + ".tmp", path)


def format_question(q, options):
    text = q["question"].strip()
    if options:
        text += "".join("\n%s. %s" % (c, o.strip()) for c, o in zip("ABCD", q["options"]))
    return text


def build_docs(directory, n_docs, options, rng):
    """n_docs different articles: (text, [questions])"""
    articles = {}                     # an article has two lines, one per question writer
    for name in FILES:
        with open(os.path.join(directory, name), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                _, questions = articles.setdefault(r["article_id"], (r["article"].strip(), []))
                for q in r["questions"]:
                    q = format_question(q, options)
                    if q not in questions:
                        questions.append(q)
    if n_docs > len(articles):
        sys.exit("QuALITY has %d articles, but users x private-docs + docs = %d" % (len(articles), n_docs))
    docs = [articles[k] for k in sorted(articles)]
    rng.shuffle(docs)
    docs = docs[:n_docs]
    for _, questions in docs:
        rng.shuffle(questions)
    return docs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quality", default="data/quality", help="directory of the QuALITY files, downloaded if missing")
    ap.add_argument("--out", help="output .jsonl")
    ap.add_argument("--users", type=int, default=20)
    ap.add_argument("--requests", type=int, default=100)
    ap.add_argument("--shared", type=int, default=50, help="%% of requests about shared documents")
    ap.add_argument("--docs", type=int, default=20, help="number of shared documents")
    ap.add_argument("--private-docs", type=int, default=2, help="documents of each user")
    ap.add_argument("--zipf", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--options", action="store_true", help="add the four answer choices to each question")
    ap.add_argument("--download-only", action="store_true")
    args = ap.parse_args()

    if not args.download_only:
        if not args.out:
            ap.error("--out is required")
        if not 0 <= args.shared <= 100 or min(args.users, args.requests, args.docs, args.private_docs) < 1:
            ap.error("bad argument")
    download(args.quality)
    if args.download_only:
        return

    n_priv = args.users * args.private_docs
    docs = build_docs(args.quality, n_priv + args.docs, args.options, random.Random(args.seed))
    rng = random.Random(args.seed + 1000003)
    users = [i % args.users for i in range(args.requests)]
    rng.shuffle(users)
    u_shareds = [(i + 0.5) / args.requests for i in range(args.requests)] 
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
            k = next_q.get(d, 0)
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
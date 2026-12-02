"""Build references.json for the RAG projects from the two editable tables in this folder.

    books.csv       the 22 volumes of the e-library
    documents.csv   every citable document the RAG projects can return: ijCSCL articles
                    (ids "ijcscl:...") and e-library chapters (ids "elibrary:<book>.<chapter>")

Edit the CSV files (in a spreadsheet or an editor, saved as CSV UTF-8), then run

    python3 build_references.py

It checks the tables, writes references.json here and copies it to the projects that read it
(TARGETS below). Nothing else holds reference data, so a correction is made once, here.

How a reference is written (see README.md):
  chapter  Stahl, G. (1999). Title. In Stahl, G. (2010). *Volume* (pp. 19-32). Publisher. URL
           cited as (Stahl, 1999) -- `year` in documents.csv is the year the essay was first
           published; the volume's year is `year` in books.csv.
  article  the usual APA journal reference, cited by its own year.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOOKS = HERE / "books.csv"
DOCUMENTS = HERE / "documents.csv"
OUTPUT = HERE / "references.json"
TARGETS = [  # generated copies, so that each project runs from its own folder
    (
        HERE.parent.parent / "csclbot" / "data" / "references.json",
        True,
    ),  # True: public only
    (HERE.parent.parent / "mybot" / "data" / "library" / "references.json", False),
]
PUBLIC_VALUES = {
    "",
    "full",
    "summary",
    "none",
}  # `public` column; "none" keeps a document out of the hosted CSCLbot
JOURNAL = "International Journal of Computer-Supported Collaborative Learning"
TYPES = {"journal_article", "editorial", "book_review", "correction", "book_chapter"}
OTHER_TYPES = {
    "preprint",
    "article",
    "web_page",
    "book",
}  # other works, e.g. AI papers; see `venue`
TYPES |= OTHER_TYPES
RELATIONS = {"reprint_of", "reprinted_in", "same_text_as"}


# ---------------------------------------------------------------- names
def initials_of(given: str) -> str:
    """'Hans-Rudiger' -> 'H.-R.', 'Christa S. C.' -> 'C. S. C.', 'J.W.' -> 'J. W.'."""
    out: list[str] = []
    for token in given.replace("\u2010", "-").split():
        if re.fullmatch(r"(?:[^\W\d_]\.)+", token):
            out.extend(c + "." for c in token if c != ".")
        elif "-" in token:
            out.append("-".join(p[0].upper() + "." for p in token.split("-") if p))
        elif token and token[0].isalpha():
            out.append(token[0].upper() + ".")
    return " ".join(out).replace(". -", ".-")


def parse_authors(text: str) -> list[dict]:
    """'Stahl, Gerry; Hesse, Friedrich' -> author dicts; a part without a comma is a group name.
    'Unknown' or an empty cell means no author: the work is then cited by its title (APA)."""
    out = []
    for part in filter(None, (p.strip() for p in text.split(";"))):
        if part.lower() in {"unknown", "anonymous", "none", "n/a"}:
            continue
        if "," in part:
            family, given = (x.strip() for x in part.split(",", 1))
            out.append(
                {"family": family, "given": given, "initials": initials_of(given)}
            )
        else:
            out.append({"literal": part})
    return out


def format_authors(authors: list[dict]) -> str:
    names = [
        a.get("literal") or f"{a['family']}, {a['initials']}".rstrip(", ")
        for a in authors
    ]
    if len(names) <= 1:
        return "".join(names)
    if len(names) > 20:
        return ", ".join(names[:19]) + ", . . . " + names[-1]
    return ", ".join(names[:-1]) + ", & " + names[-1]


def cite_short(authors: list[dict], year: str, title: str = "") -> str:
    """APA in-text author-date: 'Kapur & Kinzer, 2009', 'Stahl et al., 2014'. Without an author the
    (shortened) title stands in: '"How LLMs think", 2025'."""
    families = [a.get("family") or a.get("literal", "") for a in authors]
    if not families:
        words = title.replace("\xa0", " ").split()
        short = " ".join(words[:5]).rstrip(":,;.") + ("…" if len(words) > 5 else "")
        return f'"{short or "Untitled"}", {year}'
    if len(families) > 2:
        who = f"{families[0]} et al."
    else:
        who = " & ".join(families)
    return f"{who}, {year}"


# ---------------------------------------------------------------- references
def sentence(title: str) -> str:
    return title if title[-1] in ".?!" else title + "."


def other_reference(row: dict, head: str) -> str:
    """Preprints (venue 'arXiv'), papers in other journals or proceedings, web pages and books.
    `head` is 'Authors. (year).'; without authors it is empty and the title comes first (APA)."""
    link = f"https://doi.org/{row['doi']}" if row["doi"] else row["url"]
    tail = f" {link}" if link else ""
    venue, title = row["venue"], row["title"]
    when = f"({row['year']})."
    if row["type"] == "preprint":
        body = f"{sentence(title)} *{venue or 'arXiv'}*."
    elif row["type"] == "article":
        body = f"{sentence(title)} *{venue}*." if venue else sentence(title)
    else:  # web page, book: the title is the work
        body = f"*{title.rstrip('.')}*." + (f" {venue}." if venue else "")
    if not head:  # no author: title, (year). rest
        first, _, rest = body.partition(". ") if row["type"] in {"preprint", "article"} else body.partition(".")
        return f"{first}. {when}{' ' + rest.strip() if rest.strip() else ''}{tail}".replace("..", ".")
    return f"{head} {body}{tail}".replace("..", ".")


def reference(row: dict, book: dict | None, authors: list[dict]) -> str:
    """The APA reference with *italics* marked by asterisks."""
    names = format_authors(authors)
    head = f"{names if names.endswith('.') else names + '.'} ({row['year']})." if names else ""
    if book:  # chapter: the essay's own year first, then the volume it is printed in
        pages = row["pages"]
        label = "pp." if "\u2013" in pages else "p."
        where = f" ({label} {pages})" if pages else ""
        publisher = f" {book['publisher']}." if book["publisher"] else ""
        url = f" {book['url']}" if book["url"] else ""
        volume = f"In {format_authors(book['authors_list'])} ({book['year']}). *{book['title']}*{where}."
        return f"{head} {sentence(row['title'])} {volume}{publisher}{url}".replace(
            "..", "."
        )
    if row["type"] in OTHER_TYPES:
        return other_reference(row, head)
    title = row["title"] + (" [Editorial]" if row["type"] == "editorial" else "")
    issue = f"({row['journal_issue']})" if row["journal_issue"] else ""
    if row["pages"]:
        place = f", {row['pages']}"
    elif row["article_number"]:
        place = f", Article {row['article_number']}"
    else:
        place = ""
    tail = (
        f" https://doi.org/{row['doi']}"
        if row["doi"]
        else (f" {row['url']}" if row["url"] else "")
    )
    return f"{head} {sentence(title)} *{JOURNAL}, {row['journal_volume']}*{issue}{place}.{tail}".replace(
        "..", "."
    )


# ---------------------------------------------------------------- build
def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{k: v.strip() for k, v in row.items()} for row in csv.DictReader(f)]


def build() -> tuple[dict, list[str]]:
    problems: list[str] = []
    books = {}
    for row in read(BOOKS):
        row["authors_list"] = parse_authors(row["authors"])
        books[row["id"]] = row
    rows = read(DOCUMENTS)
    ids = [r["id"] for r in rows]
    problems += [f"duplicate id {i}" for i in {i for i in ids if ids.count(i) > 1}]

    documents = []
    for row in rows:
        doc_id = row["id"]
        if row["type"] not in TYPES:
            problems.append(f"{doc_id}: unknown type {row['type']!r}")
        if row.get("public", "") not in PUBLIC_VALUES:
            problems.append(f"{doc_id}: public must be full, summary, none or empty")
        if not re.fullmatch(r"\d{4}", row["year"]):
            problems.append(f"{doc_id}: year {row['year']!r} is not a four-digit year")
        authors = parse_authors(row["authors"])
        if (not authors and row["type"] not in OTHER_TYPES) or not row["title"]:
            problems.append(f"{doc_id}: authors (only works of the other types may have none) and title are required")
            continue
        chapter = row["type"] == "book_chapter"
        book = books.get(row["book_id"]) if chapter else None
        if chapter and not book:
            problems.append(f"{doc_id}: unknown book_id {row['book_id']!r}")
            continue
        related = []
        for part in filter(None, (p.strip() for p in row["related"].split(";"))):
            relation, other = part.split(":", 1)
            if relation not in RELATIONS or other not in ids:
                problems.append(f"{doc_id}: bad related entry {part!r}")
            related.append({"relation": relation, "id": other})
        first, _, last = row["pages"].partition("\u2013")
        apa_md = reference(row, book, authors)
        issue = re.match(r"\d+", row["journal_issue"])
        record = re.match(
            r"ijCSCL_(\d+)_(\d+)_", doc_id.split(":", 1)[1]
        )  # the issue the file was filed under
        documents.append(
            {
                "id": doc_id,
                "type": row["type"],
                "in_corpus": True,
                "authors": authors,
                "year": int(row["year"]),
                "title": row["title"],
                "container": (
                    {
                        "title": book["title"],
                        "publisher": book["publisher"],
                        "book_id": book["id"],
                    }
                    if book
                    else {"title": row["venue"]}
                    if row["type"] in OTHER_TYPES
                    else {
                        "title": JOURNAL,
                        "volume": row["journal_volume"],
                        "issue": row["journal_issue"],
                    }
                ),
                "pages": {
                    "first": first,
                    "last": last or first,
                    "display": row["pages"],
                }
                if row["pages"]
                else None,
                "article_number": row["article_number"] or None,
                "doi": row["doi"] or None,
                "url": (book["url"] if book else row["url"]) or None,
                "apa_md": apa_md,
                "apa": apa_md.replace("*", ""),
                "cite_short": cite_short(authors, row["year"], row["title"]),
                "corpus": (
                    {"project": "ai-papers", "record_id": doc_id.split(":", 1)[1]}
                    if row["type"] in OTHER_TYPES
                    else {
                        "project": "elibrary",
                        "book_number": int(book["number"]),
                        "chapter_number": int(row["chapter_number"]),
                    }
                    if book
                    else {
                        "project": "anniversary",
                        "record_id": doc_id.split(":", 1)[1],
                        "volume": int(
                            record.group(1) if record else row["journal_volume"] or 0
                        ),
                        "issue": int(
                            record.group(2) if record else issue.group() if issue else 0
                        ),
                    }
                ),
                "related": related,
                "license": {"name": row["license"], "url": row["license_url"]}
                if row["license"]
                else None,
                "original_reference": row["original_reference"] or None,
                "public": row.get("public") or None,
                "review": {
                    "status": "review" if row["review"] else "ok",
                    "issues": [row["review"]] if row["review"] else [],
                },
            }
        )
    data = {
        "schema_version": "2.0",
        "generated": date.today().isoformat(),
        "generated_from": "elibrary/references/books.csv and documents.csv (edit those, not this file)",
        "style": "APA 7, with the volume cited after the essay's own year",
        "books": [
            {
                "id": b["id"],
                "number": int(b["number"]),
                "title": b["title"],
                "authors": b["authors_list"],
                "year": int(b["year"]),
                "copyright_years": [
                    int(y) for y in b["copyright_years"].split(";") if y.strip()
                ],
                "publisher": b["publisher"],
                "url": b["url"],
                "pdf": b["pdf"],
                "pdf_pages": int(b["pdf_pages"]) if b["pdf_pages"] else None,
                "original_reference": b["original_reference"],
            }
            for b in books.values()
        ],
        "documents": documents,
    }
    return data, problems


def main() -> None:
    data, problems = build()
    if problems:
        print("\n".join(problems[:30]))
        raise SystemExit(f"{len(problems)} problem(s); nothing written.")
    text = json.dumps(data, ensure_ascii=False, indent=1)
    OUTPUT.write_text(text, encoding="utf-8")
    copied = []
    public = {
        **data,
        "documents": [d for d in data["documents"] if d["public"] != "none"],
    }  # for the hosted CSCLbot: documents marked "none" (e.g. a personally licensed book) are left out
    public_text = json.dumps(public, ensure_ascii=False, indent=1)
    for target, public_only in TARGETS:
        if target.parent.is_dir():
            target.write_text(public_text if public_only else text, encoding="utf-8")
            copied.append(
                str(target) + (" (public documents only)" if public_only else "")
            )
    documents = data["documents"]
    flagged = sum(d["review"]["status"] == "review" for d in documents)
    print(
        f"{len(documents)} documents ({flagged} flagged in the review column), {len(data['books'])} books"
    )
    print("Wrote", OUTPUT, *[f"\n and {c}" for c in copied])


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit(__doc__)
    main()

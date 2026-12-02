# References for the RAG projects

The single source of reference data for MYbot, CSCLbot and the e-library. Nothing else holds
years, authors, titles or page ranges.

| File | What it is |
|---|---|
| `books.csv` | the 22 volumes: title, author, `year` (when the volume was first published), publisher, URL |
| `documents.csv` | one row per citable document: 470 ijCSCL articles, 337 e-library chapters and about 60 AI papers |
| `build_references.py` | checks both tables and writes `references.json` |
| `references.json` | generated; copied to `csclbot/data/` and `mybot/data/library/` (see `TARGETS` in the script) |

## Changing something

1. Edit `books.csv` or `documents.csv` in a spreadsheet or editor and save as **CSV UTF-8**.
2. Run `python3 build_references.py`. It stops with a list if a row is wrong (unknown type or book,
   year that is not four digits, missing author or title, bad `related` entry); otherwise it writes
   `references.json` here and in the other projects.

No search index or embedding has to be rebuilt: the indexes hold text and page numbers, and
the references are looked up by `id` when an answer is shown.

## How a reference is written and cited

For a chapter, `year` in `documents.csv` is the year the essay was **first published**, and the volume's
own year is `year` in `books.csv`:

- Reference: `Stahl, G. (1975). The Alternative of Marx and Heidegger. In Stahl, G. (2010). *Marx and Heidegger* (pp. 19–32). Gerry Stahl at Lulu. https://gerrystahl.net/elibrary/marx`
- Cited as `(Stahl, 1975)`; the search adds page numbers: `(Stahl, 1975, pp. 19, 22)`.

An essay may be dated later than its volume (essays added to an existing volume). That is not an
error. If you do not know when an essay first appeared, use the volume's year. The wording of the
reference is in `reference()` in the script. Journal articles keep the usual APA form with their own
year.

## Columns of `documents.csv`

`id` (never change an id: the search indexes use it) · `type` (journal_article, editorial,
book_review, correction, book_chapter, and for other works preprint, article, web_page, book) · `authors` (`Family, Given; Family, Given`; for AI papers, preprints, web pages and books it may be empty or `Unknown`: the work is then cited by its title, as APA does) · `year` ·
`title` · `journal_volume`, `journal_issue` (articles) · `book_id`, `chapter_number` (chapters) ·
`pages` (`19–32`, with an en dash) · `article_number`, `doi`, `url` (articles and other works) · `venue` (other works: site, journal or publisher; "arXiv" for preprints) · `license`,
`license_url` (open-access articles) · `related` (`reprint_of:`, `reprinted_in:`, `same_text_as:` and
an id, separated by `;`) · `original_reference` (the reference as you recorded it for the original
publication, kept for your information) · `review` (a note; empty means checked) · `public` (AI papers: `full` = full text may be public, `summary` = only summaries, keyword index and a link, `none` = left out of the hosted CSCLbot completely; `build_references.py` writes CSCLbot's copy of `references.json` without the `none` documents).

## Adding documents

New ijCSCL articles and e-library chapters are new rows (the next `ijcscl:...` or `elibrary:<book>.<chapter>` id);
a new volume is a row in `books.csv`. Other works, such as the AI papers (ids `ai:...`), use the types preprint, article, web_page and book (`other_reference()` in the script writes their references). MYbot's `scripts/catalog_papers.py` adds rows for new PDFs. The text of any new document must also be added to a search index (a separate step).

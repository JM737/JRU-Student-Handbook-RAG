import re


PRESIDENT_QUESTION = re.compile(
    r"(?:who (?:is|serves as)|who['’]s) (?:the )?(?:current )?"
    r"(?:president(?: of (?:jos[eé] rizal university|jru|the university))?"
    r"|(?:jru|jos[eé] rizal university) president)",
    re.IGNORECASE,
)

PRESIDENT_ENTRY = re.compile(
    r"^[ \t]*officers of the administration[ \t]*\r?\n\s*"
    r"(?P<name>\S[^\r\n]*)\r?\n[ \t]*president[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE,
)


def answer_university_president(question, documents):
    query = " ".join(question.split()).rstrip("?.! ")
    if not PRESIDENT_QUESTION.fullmatch(query):
        return None

    names = {}
    sources = set()
    for document in documents:
        if "page" not in document.metadata:
            continue
        entry = PRESIDENT_ENTRY.search(document.page_content)
        if entry:
            name = " ".join(entry["name"].split())
            names.setdefault(name.casefold(), name.title() if name.isupper() else name)
            sources.add(f"{document.metadata['source']} · page {document.metadata['page'] + 1}")

    if not names:
        return None
    if len(names) == 1:
        name = next(iter(names.values()))
        answer = f"The JRU handbooks list **{name}** as university president."
    else:
        answer = "The JRU handbooks list different names for university president, so they do not confirm who currently holds the role."

    return answer + "\n\n**Sources**\n" + "\n".join(f"- {source}" for source in sorted(sources))

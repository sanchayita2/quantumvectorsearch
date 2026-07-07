import pymupdf4llm

md_text = []

md_text.append(pymupdf4llm.to_markdown(".save/DS-Forouzan.pdf", pages=list(range(26, 616))))
md_text.append(pymupdf4llm.to_markdown(".save/DS-Kahate.pdf", pages=list(range(23, 493))))

data = "\n\n".join(md_text)

with open(".save/data.txt", "w",  encoding="utf-8") as file:
    file.write(data)
from semantic_text_splitter import MarkdownSplitter
import json

with open(".save/data.txt", "r", encoding="utf-8") as file:
    data = file.read()

splitter = MarkdownSplitter(1000)
chunks = splitter.chunks(data)

with open(".save/chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, indent=4, ensure_ascii=False)
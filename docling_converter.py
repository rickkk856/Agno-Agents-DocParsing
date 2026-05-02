# pip install docling
from docling.document_converter import DocumentConverter

source = "matricula_imovel.pdf"
converter = DocumentConverter()
doc = converter.convert(source).document

full_text = doc.export_to_markdown()
print(full_text)

with open('matricula_imovel.txt', 'w') as f:
    f.write(full_text)
"""
main.py
-------------------
Reads a house/property PDF document and extracts structured data
(address, type, area) using Agno Agents Framework + Google Gemini.

Inference:
    Binds the structured output schema directly to the agent, so that the response is automatically parsed.
    agent = agent(model=model, description=description, instructions=instructions, output_schema=PropertyInfo)

Requirements:
    pip install agno google-generativeai google-genai pdfplumber pydantic python-dotenv

Usage:
    Add GEMINI_API_KEY=your_key to .env file and run:
    python ./agno/main.py matricula_imovel.pdf
    python ./agno/main.py matricula_imovel.txt
"""

import os
import sys
import json
import time
import pdfplumber
from pydantic import BaseModel, Field
from typing import Optional

from agno.agent import Agent
from agno.models.google import Gemini
from dotenv import load_dotenv

load_dotenv()


# --------- Simple Structured output schema

class PropertyInfo(BaseModel):
    """Structured data extracted from a property/house document."""
    # Registry Details
    registry_office_name: Optional[str] = Field(None, description="Nome do cartório de registro de imóveis.")
    property_office_number: Optional[str] = Field(None, description="Número da matrícula do imóvel.")
    
    # Property Address
    property_city: Optional[str] = Field(None, description="Nome da cidade.")
    property_state_uf: Optional[str] = Field(None, description="UF Estado (eg. SP, RJ).")
    property_address: Optional[str] = Field(None, description="Endereço completo do imóvel (rua, número, bairro, CEP, etc).")
    property_complement: Optional[str] = Field(None, description="Complemento do endereço.")
    
    # Property Details
    property_type: Optional[str] = Field(None, description="Tipo de imóvel (Terreno, Residencia Unifamiliar, Residencia Multifamiliar, Apartamento, Condomínio, Comércio, Rural, Outro).")
    property_built_area_sqm: Optional[float] = Field(None, description="Área total do imóvel em metros quadrados (m²).")
    property_value: Optional[float] = Field(None, description="Valor do imóvel em Reais (R$).")
    property_value_currency: Optional[str] = Field(None, description="Moeda do valor do imóvel (ex: BRL, CRU, USD).")
    property_value_notes: Optional[str] = Field(None, description="Qualquer detalhe relevante sobre o valor encontrado (data da avaliação, tipo de valor, etc.).")
    property_notes: Optional[str] = Field(None, description="Qualquer detalhe relevante encontrado (andar, tamanho do lote, área útil, etc.).")

    # Owner Details
    owner_name: Optional[str] = Field(None, description="Nome completo do proprietário.")
    owner_id_number: Optional[str] = Field(None, description="Número de identificação do proprietário (CPF ou CNPJ).")
    owner_civil_status: Optional[str] = Field(None, description="Estado civil do proprietário (Solteiro, Casado, Divorciado, Viúvo).")
    owner_marriage_regime: Optional[str] = Field(None, description="Se casado - Regime de bens do proprietário (Sócio, Comunhão, Separação, etc.).")
'''

# --------- Complete structured output

from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import date


class RegistryOffice(BaseModel):
    name: Optional[str] = Field(None, description="Nome do cartório")
    city: Optional[str] = None
    state_uf: Optional[str] = None


class Address(BaseModel):
    full: Optional[str] = Field(None, description="Endereço completo")
    street: Optional[str] = None
    number: Optional[str] = None
    complement: Optional[str] = None
    neighborhood: Optional[str] = None
    city: Optional[str] = None
    state_uf: Optional[str] = None
    cep_code: Optional[str] = None


class PropertyValue(BaseModel):
    amount: Optional[float] = None
    currency: Optional[str] = "BRL"
    reference_date: Optional[date] = None
    notes: Optional[str] = None


class PropertyOwner(BaseModel):
    name: Optional[str] = None
    document_id: Optional[str] = Field(None, description="CPF ou CNPJ")
    civil_status: Optional[str] = None
    marital_regime: Optional[str] = None


class PropertyDetails(BaseModel):
    matricula_number: Optional[str] = Field(None, description="Número da matrícula")
    property_type: Optional[str] = Field(None, description="Tipo de imóvel (Terreno, Residencia Unifamiliar, Residencia Multifamiliar, Apartamento, Condomínio, Comércio, Rural, Outro)")
    built_area_sqm: Optional[float] = Field(None, description="Área construída em metros quadrados (m²)")
    land_area_sqm: Optional[float] = Field(None, description="Área do terreno em metros quadrados (m²)")
    notes: Optional[str] = Field(None, description="Qualquer outro detalhe relevante encontrado sobre o imóvel")


class RegistryEvent(BaseModel):
    event_type: Optional[str] = Field(None, description="Ex: compra, venda, hipoteca, averbação")
    date: Optional[str] = Field(None, description="Data no formato YYYY-MM-DD")
    description: Optional[str] = None
    parties: Optional[List[str]] = None


class PropertyInfo(BaseModel):
    registry_office: Optional[RegistryOffice] = None
    property_details: Optional[PropertyDetails] = None
    address: Optional[Address] = None
    value: Optional[PropertyValue] = None

    owners: Optional[List[PropertyOwner]] = None

    # Registry History - a list of events (registrations, annotations) that have occurred on the property over time
    events: Optional[List[RegistryEvent]] = Field(None, description="Histórico da matrícula (registros e averbações)")

'''
# --------- PDF text extraction

def extract_text(file_path: str) -> str:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    # --------- TXT handling
    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        if not text:
            raise ValueError("The TXT file is empty.")
        return text

    # --------- PDF handling
    elif ext == ".pdf":
        text_parts = []
        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(f"--- Page {i} ---\n{page_text}")

        if not text_parts:
            raise ValueError("No extractable text found in the PDF. It may be a scanned image.")

        return "\n\n".join(text_parts)

    else:
        raise ValueError(f"Unsupported file type: {ext}")

# --------- Agent setup 

def build_agent() -> Agent:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not set. Add it to your .env file: GEMINI_API_KEY=your_key"
        )

    return Agent(
        # Shift models according to availability and needs
        model=Gemini(id="gemini-2.5-flash", api_key=api_key),
        #model=Gemini(id="gemini-2.5-flash-lite", api_key=api_key),
        #model=Gemini(id="gemini-3-flash-preview", api_key=api_key),        
        
        description="Você é um analista de extração de informações de documentos imobiliários.",
        instructions=[
            "Extraia as informações do imóvel do texto fornecido.",
            "Retorne APENAS os campos estruturados solicitados. Se um campo estiver ausente, retorne null.",
            "Converta os valores de área para m² quando possível.",
            "Para property_type, normalize para: Terreno, Residencia Unifamiliar, Residencia Multifamiliar, Apartamento, Condomínio, Comércio, ou Outro.",
            "Responda SOMENTE com um objeto JSON válido, sem texto adicional, sem markdown.",
        ],
        output_schema=PropertyInfo,
    )


# --------- Response parsing 

def parse_response(response) -> PropertyInfo:
    """
    Safely parse an Agno RunResponse into PropertyInfo.
    """
    content = response.content

    print("Raw Agent Response Content:\n", content)

    # Validate Pydantic object
    if isinstance(content, PropertyInfo):
        return content

    if not isinstance(content, str):
        raise RuntimeError(f"Unexpected response.content type: {type(content)}\n{content}")

    # Detect Possible API-level errors before trying to parse JSON
    error_keywords = ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "quota", "error", "Error")
    if any(kw in content for kw in error_keywords):
        # Check edge cases
        if not content.strip().startswith("{"):
            raise RuntimeError(
                f"Gemini API error:\n{content}\n\n"
                "💡 Fix options for 429 RESOURCE_EXHAUSTED:\n"
                "   • Wait for your daily free-tier quota to reset\n"
                "   • Enable billing: https://ai.dev/rate-limit\n"
                "   • Use a different model, e.g. gemini-2.0-flash"
            )

    # Strip markdown fences if the model wrapped its JSON anyway
    clean = content.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[-1]
        clean = clean.rsplit("```", 1)[0].strip()

    try:
        return PropertyInfo.model_validate_json(clean)
    except Exception as e:
        raise RuntimeError(
            f"Could not parse response as PropertyInfo.\n"
            f"Raw content:\n{content}\n"
            f"Parse error: {e}"
        )


# Main
def main():
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "matricula_imovel.pdf"

    print(f"📄 Reading PDF: {pdf_path}")
    pdf_text = extract_text(pdf_path)
    print(f"   Extracted {len(pdf_text):,} characters from the document.\n")

    prompt = f"""
Abaixo está o texto extraído de um documento de imóvel.
Extraia as informações do imóvel e retorne como dados estruturados.

=== TEXTO DO DOCUMENTO ===
{pdf_text}
=== FIM DO DOCUMENTO ===
"""

    print("🤖 Enviando para Gemini via Agno Agent…")
    agent = build_agent()

    max_retries = 3
    result = None
    for attempt in range(1, max_retries + 1):
        try:
            response = agent.run(prompt)
            print("Agent Response: ", response)
            result = parse_response(response)
            break
        except RuntimeError as e:
            print(f"\n❌ Error.\n{e}")

    print("\n✅ Informações do Imóvel Extraídas")
    print("─" * 40)
    
    output = json.dumps(
        result.model_dump(),
        indent=2,
        ensure_ascii=False,
        default=str
    )
    print(output)

    with open("./agno/output.json", "w") as f:
        f.write(output)

if __name__ == "__main__":
    main()
"""
main.py
-------------------
Reads a house/property PDF document and extracts structured data
(address, type, area) using the openai SDK pointed to Google's 
OpenAI-compatible endpoint for Gemini.

Inference:
    This workaround uses the OpenAI library's "Tool Use" feature to bind the 
    structured output schema to the model call, ensuring a parsed JSON response
    from the Gemini model.

Requirements:
    pip install openai google-generativeai google-genai pdfplumber pydantic python-dotenv

Usage:
    Add GEMINI_API_KEY=your_key to .env file and run:
    python openai_sdk/main.py matricula_imovel.pdf
"""

import os
import sys
import json
import pdfplumber
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import date

import openai  # Using the OpenAI library for the compatible API
from dotenv import load_dotenv

load_dotenv()

# --------- Simple Structured output schema
'''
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


# --------- PDF text extraction

def extract_text_from_pdf(pdf_path: str) -> str:
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(f"--- Page {i} ---\n{page_text}")

    if not text_parts:
        raise ValueError(
            "No extractable text found in the PDF. It may be a scanned image."
        )

    return "\n\n".join(text_parts)


# --------- OpenAI-Compatible Client and Proxy Setup

def setup_openai_compatible_client() -> openai.OpenAI:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not set.")
    
    return openai.OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )


def run_extraction_with_gemini_proxy(
    client: openai.OpenAI, pdf_text: str
) -> PropertyInfo:
    system_prompt = """Você é um analista de extração de informações de documentos imobiliários.
Sua tarefa é extrair as informações do imóvel do texto fornecido.
Retorne APENAS os campos estruturados solicitados. Se um campo estiver ausente, retorne null.
Converta os valores de área para m² quando possível.
Para property_type, normalize para: Terreno, Residencia Unifamiliar, Residencia Multifamiliar, Apartamento, Condomínio, Comércio, ou Outro."""

    user_prompt = f"""
Abaixo está o texto extraído de um documento de imóvel.
Extraia as informações estruturadas do imóvel.

=== TEXTO DO DOCUMENTO ===
{pdf_text}
=== FIM DO DOCUMENTO ===
"""

    print("🤖 Sending prompt to Gemini via OpenAI-compatible proxy...")

    completion = client.beta.chat.completions.parse(
        model="gemini-2.5-flash",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=PropertyInfo,
    )

    print("✅ Raw API Response Received.")

    result = completion.choices[0].message.parsed
    if result is None:
        raise RuntimeError("Model returned no parsed output.")

    return result

# --------- Main Execution Block

def main():
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "matricula_imovel.pdf"

    print(f"📄 Reading PDF: {pdf_path}")
    pdf_text = extract_text_from_pdf(pdf_path)
    print(f"   Extracted {len(pdf_text):,} characters from the document.\n")

    client = setup_openai_compatible_client()
    
    max_retries = 3
    result = None
    for attempt in range(1, max_retries + 1):
        try:
            result = run_extraction_with_gemini_proxy(client, pdf_text)
            break  # Success
        except Exception as e:
            print(f"\n❌ Attempt {attempt} failed. Error: {e}")
            if attempt == max_retries:
                print("\nMaximum retries reached. Exiting.")
                return

    if not result:
        print("\nCould not extract information after all attempts.")
        return

    print("\n✅ Property Information Extracted")
    print("─" * 40)

    output = json.dumps(
        result.model_dump(), indent=2, ensure_ascii=False, default=str
    )
    print(output)
    
    output_filename = "openai_sdk/output.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(output)
    print(f"\n📄 Output saved to {output_filename}")


if __name__ == "__main__":
    main()
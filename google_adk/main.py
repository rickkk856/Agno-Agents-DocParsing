"""
main.py
-------------------
Reads a house/property PDF document and extracts structured data
(address, type, area) using Google Agent Development Kit (ADK) + Gemini.

Inference:
    Structured output is enforced at the agent level via:
        output_schema=PropertyInfo   → forces JSON response matching the schema
        output_key="property_info"   → stores result in session state

Requirements:
    pip install google-adk pdfplumber pydantic python-dotenv

Usage:
    Add GEMINI_API_KEY=your_key to .env file and run:
    python ./adk/main.py matricula_imovel.pdf
"""

import os
import sys
import json
import asyncio  # <-- Required for async operations
import pdfplumber
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import date

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

# --------- Constants

APP_NAME    = "property_extractor"
USER_ID     = "user_001"
SESSION_ID  = "session_001"
OUTPUT_KEY  = "property_info"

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

# --------- Structured output schema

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
    property_type: Optional[str] = Field(
        None,
        description="Tipo de imóvel (Terreno, Residencia Unifamiliar, Residencia Multifamiliar, Apartamento, Condomínio, Comércio, Rural, Outro)"
    )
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
    events: Optional[List[RegistryEvent]] = Field(
        None, description="Histórico da matrícula (registros e averbações)"
    )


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
        raise ValueError("No extractable text found in the PDF. It may be a scanned image.")

    return "\n\n".join(text_parts)


# --------- ADK Agent setup

def build_agent() -> LlmAgent:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not set. Add it to your .env file: GEMINI_API_KEY=your_key"
        )

    return LlmAgent(
        #model="gemini-2.5-flash",
        model="gemini-2.5-flash-lite",
        name="property_extractor_agent",
        description="Extrai informações estruturadas de documentos de imóveis brasileiros.",
        instruction=(
            "Você é um analista de extração de informações de documentos imobiliários. "
            "Extraia as informações do imóvel do texto fornecido. "
            "Se um campo estiver ausente, retorne null. "
            "Converta os valores de área para m² quando possível. "
            "Para property_type, normalize para: Terreno, Residencia Unifamiliar, "
            "Residencia Multifamiliar, Apartamento, Condomínio, Comércio, ou Outro. "
            "Responda SOMENTE com o objeto JSON estruturado, sem texto adicional."
        ),
        output_schema=PropertyInfo,
        output_key=OUTPUT_KEY,
        include_contents="none",
        generate_content_config=types.GenerateContentConfig(temperature=0),
    )


# --------- Async runner (Corrected)

async def run_extraction(pdf_text: str) -> PropertyInfo:
    agent = build_agent()
    session_service = InMemorySessionService()

    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID,
    )

    runner = Runner(
        agent=agent,
        app_name=APP_NAME,
        session_service=session_service,
    )

    prompt = (
        "Abaixo está o texto extraído de um documento de imóvel.\n"
        "Extraia as informações e preencha todos os campos disponíveis.\n\n"
        f"=== TEXTO DO DOCUMENTO ===\n{pdf_text}\n=== FIM DO DOCUMENTO ==="
    )

    user_message = types.Content(
        role="user",
        parts=[types.Part(text=prompt)],
    )

    async for _ in runner.run_async(
        user_id=USER_ID,
        session_id=SESSION_ID,
        new_message=user_message,
    ):
        pass

    session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=SESSION_ID,
    )

    raw_dict = session.state.get(OUTPUT_KEY)

    if not raw_dict:
        raise RuntimeError("Agent returned no structured output.")

    # Use .model_validate() for dictionaries, not .model_validate_json()
    return PropertyInfo.model_validate(raw_dict)


# --------- Main

def main():
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "matricula_imovel.pdf"

    print(f"📄 Reading PDF: {pdf_path}")
    pdf_text = extract_text_from_pdf(pdf_path)
    print(f"   Extracted {len(pdf_text):,} characters from the document.\n")

    print("🤖 Enviando para Gemini via Google ADK…")

    max_retries = 3
    result: Optional[PropertyInfo] = None

    for attempt in range(1, max_retries + 1):
        try:
            result = asyncio.run(run_extraction(pdf_text))
            break
        except Exception as e:
            print(f"\n❌ Attempt {attempt}/{max_retries} failed: {e}")
            if attempt == max_retries:
                raise

    if result is None:
        print("\n❌ Failed to extract information after all attempts.")
        return

    print("\n✅ Informações do Imóvel Extraídas")
    print("─" * 40)

    output = json.dumps(
        result.model_dump(),
        indent=2,
        ensure_ascii=False,
        default=str,
    )
    print(output)

    os.makedirs("./google_adk", exist_ok=True)
    with open("./google_adk/output.json", "w") as f:
        f.write(output)
    print("\n💾 Saved to ./google_adk/output.json")


if __name__ == "__main__":
    main()
# Agno-Agents Demo for Real-State Document Parsing

- Extract content from PDF to parse in prompt
- Use structured outputs to organize data and save output.json
- Usable with free API Keys from Google AI Studio
- Random PDF example was taken from the internet [url_here](https://armazviplprd.blob.core.windows.net/controle/estoque/documento/683130/0ae1da52b87d4afca05a1fc600ae6991.pdf)

## Environment Windows
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

- add to .env `GEMINI_API_KEY="YOUR_API_KEY_HERE"`

## Run
```bash
python main.py matricula_imovel.pdf
```
### Simple Output:

```json
{
  "registry_office_name": "CARTÓRIO DO 7º OFÍCIO DE REGISTRO DE IMOVEIS, NOTAS E PROTESTO",
  "property_office_number": "1.193",
  "property_city": "Campos dos Goytacazes",
  "property_state_uf": "RJ",
  "property_address": "Praça Salvador nº 21",
  "property_complement": "Loja nº 101 do Edifício “Cidade de Campos”",
  "property_type": "Comércio",
  "property_built_area_sqm": 1291.43,
  "property_value": 7144698.92,
  "property_value_currency": "CRU",
  "property_value_notes": "Valor de compra em 15 de Agosto de 1977, para loja e vaga de garagem.",
  "property_notes": "Imóvel composto de salão térreo com local para caixa forte e banheiros, sobreloja com salão, copa e banheiros e 2º pavimento com salão comercial. Inclui uma vaga na garagem com área real de 25,14m2 e fração ideal de 0,001830 do terreno.",
  "owner_name": "Banco Berj S.A",
  "owner_id_number": "33.147.315/0001-15",
  "owner_civil_status": null,
  "owner_marriage_regime": null
}
```
### Complete Output:

```json
{
  "registry_office": {
    "name": "CARTÓRIO DO 7º OFÍCIO DE CAMPOS DOS GOYTACAZES/RJ",
    "city": "Campos dos Goytacazes",
    "state_uf": "RJ"
  },
  "property_details": {
    "matricula_number": "1.193",
    "property_type": "Comércio",
    "built_area_sqm": 1266.29,
    "land_area_sqm": null,
    "notes": "Loja nº 101 do Edifício “Cidade de Campos”, composto de salão térreo, sobreloja e 2º pavimento, com área real de 1.266,29m2 sendo salão térreo constituído de local para caixa forte e banheiros, a sobreloja com salão, copa e banheiros e o 2º pavimento com salão comercial e respectiva fração de 0,160 e 48 do terreno e uma vaga na garagem, com área real de 25,14m2 e a respectiva fração ideal de 0,001830 do terreno que lhe corresponde."
  },
  "address": {
    "full": "Praça Salvador nº 21, nesta cidade, 1º subdistrito do 1º distrito municipal",
    "street": "Praça Salvador",
    "number": "21",
    "complement": null,
    "neighborhood": null,
    "city": "Campos dos Goytacazes",
    "state_uf": "RJ",
    "cep_code": null
  },
  "value": {
    "amount": 7106698.92,
    "currency": "CR$",
    "reference_date": "1977-08-15",
    "notes": "Valor para loja. Valor para vaga de garagem: Cr$38.000,00"
  },
  "owners": [
    {
      "name": "Banrio - Administração Empreendimentos e Participações S/A.",
      "document_id": "42.517.326/0001-30",
      "civil_status": null,
      "marital_regime": null
    },
    {
      "name": "Banco do Estado do Rio de Janeiro S/A",
      "document_id": "33.147.315/0001-15",
      "civil_status": null,
      "marital_regime": null
    }
  ],
  "events": [
    {
      "event_type": "Compra e Venda",
      "date": "1977-08-17",
      "description": "Aquisição do imóvel (loja e vaga de garagem) por Banco do Estado do Rio de Janeiro S/A.",
      "parties": [
        "Banco do Estado do Rio de Janeiro S/A",
        "Banrio - Administração Empreendimentos e Participações S/A."
      ]
    },
    {
      "event_type": "Alteração de Denominação",
      "date": "2012-10-11",
      "description": "Alteração de denominação do Banco do Estado do Rio de Janeiro S/A para Banco do Estado do Rio de Janeiro S.A Berj e posteriormente para Banco Berj S.A.",
      "parties": [
        "Banco do Estado do Rio de Janeiro S.A Berj",
        "Banco Berj S.A"
      ]
    }
  ]
}
```
---

#### Known Limitations

- There's no universal file-format for this type of document, which makes parsing more challenging.
- Old documents are usually scanned or pictures so second page was not parsed as text properly.
- Consider OCR algorithms or parse the image itself to the LLM, or both (OCR + LLM).
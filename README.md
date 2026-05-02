# Demo for Real-State Document Parsing

This repository showcases few methods to get LLMs to generate structured outputs; There might be additional features not fully investigated in the presented frameworks, but it's a good start for checking how frameworks differ one from another. 

- Extract content from PDF to parse in prompt
- Use structured outputs to organize data and save output.json
- Usable with free API Keys from Google AI Studio
- Random PDF example was taken from the internet [url_here](https://armazviplprd.blob.core.windows.net/controle/estoque/documento/683130/0ae1da52b87d4afca05a1fc600ae6991.pdf)

## Environment Windows
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# Or check installation guides on individual files
```

- add to `.env` file on root -> `GEMINI_API_KEY="YOUR_API_KEY_HERE"`

## Run
```bash
python agno/main.py matricula_imovel.pdf
python gemini_api/main.py matricula_imovel.pdf
python google_adk/main.py matricula_imovel.pdf
python langchain/main.py matricula_imovel.pdf
python llamaindex/main.py matricula_imovel.pdf
python openai_sdk/main.py matricula_imovel.pdf
python pydantic_ai/main.py matricula_imovel.pdf
python strands/main.py matricula_imovel.pdf
```

## Key Differences

### Comparison of Structured Output Methods

| Framework | When to Define Structure | Pros | Cons |
| :--- | :--- | :--- | :--- |
| **Agno** | At Agent Creation **or** At Inference | **Highly Flexible:** You can set a default structure for the agent or override it for specific calls. | The two different methods might require more context to know which to use. |
| **LangChain** | At Agent Creation **or** At Inference | **Highly Flexible & Composable:** Integrates well with the library's chaining patterns. | Similar to Agno, having two options can add a slight learning curve. |
| **Strands** | At Inference Only | **Simple & Clear:** The agent's core logic is separate from the final output format. | The structure is not inherently tied to the agent's definition. |
| **Gemini API** | At API Call | **Very Simple & Direct:** Easy for single, straightforward requests without complex agent setups. | **Less Flexible:** Not integrated into a larger agent framework with memory or state. |
| **Google ADK** | At Agent Creation Only | **Consistent & Integrated:** Enforces a specific output structure and saves it directly to the agent's state. | **Less Flexible:** The output format is fixed when the agent is created and cannot be easily changed per call. |
| **Llama Index** | At Agent Creation **or** At Inference | **Flexible:** Enforces specific outputs at agent creation or at text-completion. | **Increased Complexity:** Although seems highly customizable, that adds complexity to the learning curve. |
| **Pydantic AI** | At Agent Creation or at Inference time | **Flexible:** specific outputs can be based on Schema, Tools or Prompts. | **Complaints about ecosystem:** Designed to be stateless, can add complexity in conversation management (memory). |
| **Open AI SDK** | At Inference time | **Additional Feature:** has a refusal feature, still unsure when to use it . | **OpenAI Native Only:** Designed to be open ai models, might have poor support over other providers. |

### Agno Structured Output
  - [Method 1 - output_schema param (in our code)](https://docs.agno.com/faq/structured-outputs): Bind the structured output to the agent creation itself using `output_schema` param.
    ```python
    agent = Agent(..., output_schema=custom_schema)
    response = agent.run(user_prompt)
    ```

  - [Method 2 - with agent.run()](https://docs.agno.com/agents/running-agents#running-agents): Bind the structured output using along inference `agent.run()`.
    ```python
    agent = Agent(...)
    # May have intermediate steps in between
    response = agent.run(user_prompt, content_type=custom_schema)
    ```

---

### LangChain Structured Output
  - [Method 1 - during agent creation](https://docs.langchain.com/oss/python/langchain/structured-output): Bind the structured output to the agent creation itself using `response_format` param.
    ```python
    agent = Agent(..., response_format=custom_schema)
    response = agent.run(user_prompt)
    ```

  - [Method 2 - with_structured_output (in our code)](https://reference.langchain.com/python/langchain-core/language_models/chat_models/BaseChatModel/with_structured_output): Bind the structured output along inference using `agent.with_structured_output(custom_schema)`.
    ```python
    agent = Agent(...)
    # May have intermediate steps in between
    agent = agent.with_structured_output(custom_schema)
    response = agent.run(user_prompt)
    ```

---

### [Strands Structured Output](https://strandsagents.com/docs/user-guide/concepts/agents/structured-output/)
  - Binds the structured output to the inference part not to the agent creation.
    ```python
    agent = Agent(...)
    # May have intermediate steps in between
    response = agent(user_prompt, structured_output_model=custom_schema)
    ```

---

### [Gemini API](https://ai.google.dev/gemini-api/docs/structured-output?hl=pt-br&example=recipe)
  - Binds the structured output to the api call. Simplest but seems to be less flexible.
    ```python
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=user_prompt,
        config={
            "response_mime_type": "application/json",
            "response_json_schema": custom_schema.model_json_schema(),
        },
    )

    structured_response = custom_schema.model_validate_json(response.text)
    ```

---

### [Google Agent Development Toolkit](https://adk.dev/agents/llm-agents/#structuring-data-input_schema-output_schema-output_key)
  - Structured output is enforced at the agent level via:
      - `output_schema=custom_schema` (forces JSON response matching the schema):  The `output_schema` parameter, provided during the agent's creation, specifies the expected structure of the output.

      - `output_key="custom_schema"` (stores result in session state): The `output_key` parameter tells the ADK where to store the extracted JSON in the session state.  This allows us to retrieve and validate the structured data after the agent's execution.
    ```python
    agent = LlmAgent(..., output_schema=custom_schema, output_key="custom_schema")
    response = agent.run(user_id="user_XYZ", session_id="session_XYZ", new_message=user_prompt)
    structured_response_in_agent_msg = response.content.parts[0].text
    structured_response_in_agent_state = session.state.get(custom_schema) 
    ```

---

### llamaindex structured outputs
  - Structured output is enforced at the agent level via:
      - [Method 1 - Used in our code](https://developers.llamaindex.ai/python/framework/understanding/agent/structured_output/): `output_cls=custom_schema` parameter provided during the agent's creation, specifies the expected structure of the output. 

      - [Method 2](https://developers.llamaindex.ai/python/framework/understanding/agent/structured_output/#use-structured_output_fn): `structured_output_fn="custom_schema"` is a more complex method to custom parsing outputs (Increased complexity).

      - [Notes on Inference](https://developers.llamaindex.ai/python/framework/understanding/extraction/structured_prediction/#calling-prediction-classes-directly): Although docs use `FunctionAgent()`, same parameters get accepted using `textCompletion = LLMTextCompletionProgram.from_defaults(..., output_cls=custom_schema)`
    ```python
    agent = FunctionAgent(..., output_cls=custom_schema)
    response = agent.run(user_prompt)
    structured_response = response.structured_response
    ```

---

### [Pydantic AI](https://pydantic.dev/docs/ai/core-concepts/output/#structured-output)
  - Structured output is enforced at the agent level or inference level via param `output_type`, but interestingly it implements three different methods to get a model to output structured data:

      - `Tool Output`, where tool calls are used to produce the output.
      - `Native Output`, where the model is required to produce text content compliant with a provided JSON schema.
      - `Prompted Output`, where a prompt is injected into the model instructions including the desired JSON schema, and we attempt to parse the model’s plain-text response as appropriate.
    
    Method 1 - Agent:
    ```python
    agent = Agent(..., output_type=custom_schema)
    response = agent.run_sync(user_prompt)
    structured_response = response.output
    ```

    Method 2 - Inference:
    ```python
    agent = Agent(...)
    response = agent.run_sync(user_prompt, output_type=custom_schema)
    structured_response = response.output
    ```

---

### [Open AI SDK](https://developers.openai.com/api/docs/guides/structured-outputs)
  - Structured output is enforced at theinference level via param `text_format`
    ```python
    client = OpenAI(...)
    response = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=custom_schema,
    )
    structured_response = response.output_parsed
    ```

---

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
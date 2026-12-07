# Processamento de Linguagem Natural — PGCOMP/UFBA

Repositório com as práticas (notebooks do Google Colab) desenvolvidas na disciplina de **Processamento de Linguagem Natural (PLN)** do Programa de Pós-Graduação da **Universidade Federal da Bahia (UFBA)**.

O fio condutor das atividades é um corpus formado por artigos do **STIL** (*Symposium in Information and Human Language Technology*), publicados na [SBC OpenLib (SOL)](https://sol.sbc.org.br/index.php/stil/issue/view/1383). A primeira prática constrói e analisa esse corpus; as seguintes o reutilizam.

## Grupo

- Carlos Henrique Oliveira Freitas
- Elen Greice Melo Amorim Fernandes
- Gabriel Benjamin Lemos
- Gabriel Batista Barreto

## Práticas

| # | Notebook | Tema | Resumo |
|---|----------|------|--------|
| 1 | [pratica1_corpus_stil.ipynb](pratica1_corpus_stil.ipynb) | Construção e análise de corpus | Coleta dos artigos do STIL, extração de texto e metadados, montagem do corpus em JSON, processamento com spaCy e estatísticas do corpus. |
| 2 | [pratica2_ngramas.ipynb](pratica2_ngramas.ipynb) | Geração probabilística de textos | Modelos de unigramas, bigramas e trigramas, matrizes termo × termo, geração de textos de até 150 palavras e controle de n-gramas repetitivos. |
| 3 | [pratica3_word2vec.ipynb](pratica3_word2vec.ipynb) | Word2vec | Treino de Word2vec (skip-gram) por idioma, vetores e termos mais similares, e soma/subtração de vetores comparando com modelos pré-treinados. |
| 4 | [pratica4_bert.ipynb](pratica4_bert.ipynb) | Encoder: BERT (BERTimbau) | *Fine-tuning* do BERTimbau nos artigos em português, vetores contextuais e termos mais similares, e classificação de estilo de escrita (Acadêmico, Narrativo, Descritivo). |
| 5 | [pratica5_qwen.ipynb](pratica5_qwen.ipynb) | Decoder: Qwen com Ollama | *Fine-tuning* do Qwen1.5-1.8B-Chat com LoRA para a mesma classificação de estilo da Prática 4, execução no Ollama e comparação com o BERTimbau. |

### Prática 1 — Análise de Corpus dos Artigos do STIL

1. **Coleta dos dados:** *web scraping* da página do STIL com `requests` e `BeautifulSoup`, obtenção dos links dos PDFs e download para o Google Drive.
2. **Construção do corpus:**
   - extração do texto dos PDFs com `PyMuPDF`, incluindo correção dos acentos separados gerados pelo LaTeX (ex.: `Avaliac¸˜ao` → `Avaliação`);
   - separação entre corpo do texto e referências;
   - metadados do HTML (título, data, resumo, autores, afiliações, ORCID);
   - detecção de idioma com `langdetect`, a partir do texto do PDF;
   - extração de palavras-chave e da lista de referências;
   - resultado salvo como `corpus_base.json`.
3. **Processamento linguístico:** tokenização, POS tagging e lematização com spaCy (`pt_core_news_lg` e `en_core_web_lg`), escolhendo o modelo pelo idioma de cada artigo. O resultado é salvo como `corpus_processado.json`.
4. **Estatísticas**, calculadas separadamente para português e inglês: tokens, types, sentenças, classes gramaticais, lemas, top 10 palavras, substantivos e verbos, e nuvens de palavras.

### Prática 2 — Geração Probabilística de Textos

Usa o `corpus_processado.json` da Prática 1.

1. **Modelos de n-gramas**, construídos para cada idioma:
   - unigramas: $P(w) = C(w)/N$;
   - bigramas: $P(w_i \mid w_{i-1})$;
   - trigramas: $P(w_i \mid w_{i-2}, w_{i-1})$;
   - matrizes termo × termo com recortes dos termos mais frequentes.
2. **Geração de textos** de até 150 palavras, sorteando cada token pela sua probabilidade.
3. **Controle de repetição:**
   - n-gramas já gerados são bloqueados durante o sorteio;
   - nos unigramas, só a repetição consecutiva é bloqueada;
   - o bloqueio é relaxado quando não resta nenhuma continuação possível.

### Prática 3 — Word2vec

Usa o `corpus_processado.json` da Prática 1. Português e inglês são tratados separadamente, com um modelo por idioma.

1. **Pré-processamento:** tokens originais (não lemas, para manter "modelos"/"models"), em minúsculas, sem pontuação e números, divididos em sentenças.
2. **Treino** com `gensim` (`sg=1`, skip-gram; 100 dimensões; janela 5; 50 épocas).
3. **Substantivo e verbo mais frequentes**, contados a partir das tags POS do spaCy.
4. **Questão 1:** vetores de *modelos*, *linguagem* e do substantivo e verbo mais frequentes (*models*, *language* etc. no inglês).
5. **Questão 2:** termos mais similares a cada um (similaridade de cosseno).
6. **Questão 3:** soma e subtração de vetores (*modelos ± linguagem*), comparando o modelo treinado com os artigos e um Word2vec pré-treinado:
   - português: [NILC Word2vec skip-gram 100d](https://huggingface.co/nilc-nlp/word2vec-skip-gram-100d) (Hartmann et al., STIL 2017);
   - inglês: Google News Word2vec 300d (`gensim.downloader`).

### Prática 4 — Encoder: BERT (BERTimbau)

Usa o `corpus_processado.json` da Prática 1, apenas os artigos em português. Feita para o Colab com **GPU T4** (na CPU também roda, mas os treinos ficam bem mais lentos).

1. **Fine-tuning** do [BERTimbau Base](https://huggingface.co/neuralmind/bert-base-portuguese-cased) com *Masked Language Modeling* nos textos dos artigos, comparando a perplexidade antes e depois do ajuste.
2. **Questão 1:** vetores contextuais de *modelos*, *linguagem* e do substantivo e verbo mais frequentes, obtidos pela média das ocorrências no corpus (4 últimas camadas, 768 dimensões).
3. **Questão 2:** termos mais similares por similaridade de cosseno, com os vetores centralizados para reduzir a anisotropia do BERT.
4. **Questão 3:** classificação de **estilo de escrita** por sentença (Acadêmico, Narrativo, Descritivo):
   - rótulos gerados automaticamente por regras e avaliados contra 120 sentenças rotuladas manualmente;
   - classificador treinado a partir do BERTimbau ajustado e comparado com as regras;
   - classificação de frases novas e das sentenças que as regras não rotularam.

### Prática 5 — Decoder: fine-tuning do Qwen com Ollama

Mesma tarefa de classificação de estilo da Prática 4 (Acadêmico, Narrativo, Descritivo), agora com um modelo generativo. Feita para o Colab com **GPU T4**.

1. **Modelo:** [Qwen1.5-1.8B-Chat](https://huggingface.co/Qwen/Qwen1.5-1.8B-Chat) (`qwen:1.8b` no Ollama), seguindo o link do enunciado.
2. **Linha de base (zero-shot):** o modelo original roda no Ollama e classifica as frases só com as definições dos estilos no prompt.
3. **Fine-tuning com LoRA** (`transformers` + `peft`): a perda é calculada só sobre a resposta, para o modelo aprender a responder o estilo.
4. **Importação no Ollama:** o modelo ajustado é importado com `ollama create`, quantizado em 8 bits (direto dos safetensors ou convertido para GGUF).
5. **Avaliação e comparação** com o BERTimbau e as regras da Prática 4, nos mesmos conjuntos de teste e de referência, e classificação de frases novas.

## Como executar

Os notebooks foram feitos para o **Google Colab** e usam o Google Drive para guardar os dados entre as práticas.

1. Abra o notebook no Colab (*File → Upload notebook* ou pelo GitHub).
2. Rode as células em ordem. A primeira monta o Google Drive em `/content/drive`.
3. Os arquivos ficam em `MyDrive/STIL_artigos/`:

```
MyDrive/STIL_artigos/
├── *.pdf                     # artigos baixados (Prática 1)
├── corpus_base.json          # corpus com texto e metadados (Prática 1)
└── corpus_processado.json    # corpus com tokens, POS e lemas (Práticas 1 e 2)
```

> A Prática 2 depende do `corpus_processado.json`. Rode a Prática 1 antes, ou coloque o arquivo nesse caminho do Drive.

### Execução local (Prática 3)

A Prática 3 roda localmente (VS Code / Jupyter), lendo o corpus de `dados/STIL_artigos/corpus_processado.json`. A pasta `dados/` não é versionada.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Na primeira execução, os Word2vec pré-treinados são baixados (~370 MB do NILC e ~1,6 GB do Google News) e ficam em cache.

> No macOS, com o Python instalado pelo python.org, rode `Install Certificates.command` (na pasta do Python em `/Applications`) se os downloads falharem com `CERTIFICATE_VERIFY_FAILED`.

### Principais dependências

As células do próprio notebook instalam o que for necessário (`!pip install`):

- `requests`, `beautifulsoup4`: coleta dos artigos
- `pymupdf`: extração de texto dos PDFs
- `langdetect`: detecção de idioma
- `spacy` + `pt_core_news_lg`, `en_core_web_lg`: processamento linguístico
- `pandas`, `matplotlib`, `wordcloud`: tabelas e visualizações
- `gensim`, `huggingface_hub`, `safetensors`: Word2vec e modelos pré-treinados (Prática 3)
- `transformers`, `torch`: BERTimbau e Qwen (Práticas 4 e 5)
- `peft` + Ollama: fine-tuning com LoRA e execução do modelo ajustado (Prática 5)

A lista completa para execução local está em [requirements.txt](requirements.txt).

## Estrutura do repositório

```
.
├── README.md                  # este arquivo
├── .gitignore
├── pratica1_corpus_stil.ipynb # Prática 1 — Análise de corpus do STIL
├── pratica2_ngramas.ipynb     # Prática 2 — Geração probabilística de textos
├── pratica3_word2vec.ipynb    # Prática 3 — Word2vec
├── pratica4_bert.ipynb        # Prática 4 — Encoder: BERT (BERTimbau)
├── pratica5_qwen.ipynb        # Prática 5 — Decoder: Qwen com Ollama
└── requirements.txt           # dependências para execução local
```

Novas práticas entram como novos notebooks, com uma linha a mais na tabela da seção [Práticas](#práticas).

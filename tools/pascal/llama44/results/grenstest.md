# GTX 1070 · grensproef

Qwen3.5-4B Q4_0 op één GTX 1070 van 8 GiB. Eerst de herhaling van de bestaande API-proef, daarna de afzonderlijke vergelijking met andere modellen. Snelheden zijn tokens per seconde.

## Advies voor deze kaart

- Houd fase 44 met Qwen3.5-4B Q4_0 aan voor dagelijks gebruik. De referentiecontrole is geslaagd. Bij korte antwoorden haalt de API geen stabiele 50 tokens/s.
- Qwen3.5-9B Q4_0 hield alle lagen op de kaart tot en met 32K. Voor 64K lukte dat met Qwen3.5-4B Q4_0. Beide lange proeven gebruikten standaard llama.cpp.
- De grootste proef was Flint v1.1 met 39,8 miljard parameters. Het model gebruikte ook de CPU. De uitvoer varieerde bij herhaling en de sterk gequantiseerde gewichten zijn niet getoetst aan de oorspronkelijke modelprecisie.
- Bij de zes nieuwe modellen kan de eerste antwoordtijd sterk oplopen. Voorbereidende invoer en het laden van de gewichten vallen buiten de generatiesnelheden. Vooral bij hybride modellen wisselt de snelheid door geheugengebruik, schijfactiviteit en welke experts worden geraadpleegd. Eén ronde bewijst geen snelheidswinst door een langere context.

## Herhaling van fase 44

Vier antwoorden per context met 32 of 64 tokens, warme prefix. Generatie start bij het tweede token. API omvat ook de wachttijd en het afronden van de stream.

| Profiel | 8K generatie | 16K generatie | 8K API | 16K API | Server MiB |
|---|---|---|---|---|---|
| llama.cpp | 44,16 | 43,79 | 33,08 | 31,08 | 3176 |
| Fase 41 | 53,82 | 50,71 | 48,48 | 45,11 | 3382 |
| Fase 43 | 54,82 | 50,64 | 49,56 | 44,98 | 3880 |
| Fase 44 | 53,49 | 50,80 | 48,76 | 44,65 | 3382 |

Fase 44 leverde bij 8K en 16K respectievelijk 21,12% en 16,00% meer generatiesnelheid dan standaard llama.cpp. Bij 0 van de acht verzoeken haalde de generatie 60 tokens/s. De API haalde bij 2 van de acht verzoeken minstens 50 tokens/s.

Per profiel waren alle 14 antwoorden en alle 50.160.640 gecontroleerde FP32-scores gelijk aan de referentie. Bij gezamenlijke verificatie bleven op 8K en 16K de tussenmetingen, de logits en de geserialiseerde eindtoestand bitgelijk aan de seriële berekening, bij zowel twee als vier bekende kandidaten. Deze proef telt niet mee als snelheid bij vrije tekstgeneratie.

## Verschillende modellen · llama.cpp b13525

Snelheid na het eerste token. Elk punt combineert twee Nederlandse schrijfproeven met dezelfde invoer en één Engelstalige proef, tot 48 tokens per antwoord. Alle modellen gebruiken hun eigen tokenizer. Verschillende kwantisaties hebben elk hun eigen uitgangskwaliteit.

| Model | GGUF | 512 | 8K | 16K | GPU-lagen | Plaatsing | Piek MiB | °C |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5 0,8B | Q4_K_M | 109,61 | 116,23 | 112,27 | 25/25 | GPU-lagen | 834 | 69 |
| Llama 3.2 1B | Q4_0 | 150,25 | 130,82 | 109,78 | 17/17 | GPU-lagen | 1374 | 74 |
| LFM2.5 1,2B | Q4_K_M | 155,87 | 148,50 | 134,94 | 17/17 | GPU-lagen | 1012 | 72 |
| LFM3 1,7B | Q4_K_M | 72,65 | 71,23 | 68,27 | 25/25 | GPU-lagen | 1366 | 76 |
| Qwen3.5 2B | Q4_0 | 92,27 | 86,78 | 84,33 | 25/25 | GPU-lagen | 1488 | 72 |
| Qwen3.5 2B | Q5_K_M | 81,63 | 79,64 | 74,35 | 25/25 | GPU-lagen | 1698 | 72 |
| Gemma 4 E2B | Q4_0 | 61,39 | 56,61 | 56,38 | 36/36 | GPU-lagen | 1686 | 69 |
| Ministral 3 3B | Q4_0 | 61,42 | 49,59 | 41,46 | 27/27 | GPU-lagen | 3786 | 78 |
| SmolLM3 3B | Q4_0 | 72,81 | 61,56 | 52,38 | 37/37 | GPU-lagen | 3032 | 77 |
| Qwen3.5 4B | Q4_0 | 49,60 | 46,35 | 44,93 | 33/33 | GPU-lagen | 3160 | 75 |
| Qwen3.5 4B | Q4_K_M | 45,50 | 42,20 | 40,55 | 33/33 | GPU-lagen | 3310 | 75 |
| Qwen3.5 4B | Q5_K_M | 41,91 | 39,56 | 37,47 | 33/33 | GPU-lagen | 3694 | 75 |
| Qwen3.5 4B | Q8_0 | 35,90 | 34,43 | 32,99 | 33/33 | GPU-lagen | 4972 | 75 |
| Nemotron 3.5 Bolt E4B | UD-Q4_K_XL | 36,41 | 32,13 | 31,63 | 43/43 | GPU-lagen | 3742 | 74 |
| Qwen2.5 7B | Q4_0 | 37,61 | 27,48 | 21,36 | 29/29 | GPU-lagen | 4992 | 78 |
| Qwen3.5 9B | Q4_0 | 30,28 | 28,91 | 28,18 | 33/33 | GPU-lagen | 5290 | 77 |
| Gemma 4 12B QAT | UD-Q4_K_XL | 7,86 | 7,34 | 7,06 | 40/49 | hybride | 6038 | 75 |
| LFM2.5 24B A2B | UD-IQ3_XXS | 8,95 | 10,38 | 14,09 | 41/41 | hybride · 16 deels CPU | 6116 | 66 |
| Inkling 2 Mini | UD-IQ2_XXS | 8,64 | 8,50 | 8,80 | 49/49 | hybride · 34 deels CPU | 6074 | 73 |
| Qwen3.8 27B (zonder CUDA-fusie) | UD-IQ2_S | 1,70 | 1,47 | 1,19 | 39/65 | hybride | 6524 | 75 |
| Flint v1.1 | UD-IQ2_XXS | 3,91 | 15,79 | 14,48 | 50/50 | hybride · 28 deels CPU | 6196 | 67 |

Qwen3.8-27B vereiste de ingebouwde optie `GGML_CUDA_DISABLE_FUSION=1` van llama.cpp. De standaardinstelling stopte bij het starten van een gecombineerde RMSNorm-berekening. De tweede meting gebruikt dezelfde gewichten. Er is geen werkende standaardrun voor een bitvergelijking.

GPU-lagen geeft het aantal lagen dat llama.cpp als overgezet meldt. Bij een mix van experts kunnen gewichten van een deel van die lagen alsnog op de CPU staan. Ook als alle lagen op de GPU staan, gebruikt de server RAM voor onder meer invoer en administratie. Geheugen en temperatuur zijn waargenomen pieken per run.

## Herhaalbaarheid en opzoeken

De code 6714 stond na 184 tokens achtergrondtekst. De zoekopdracht had 16 uitvoertokens. **Ja** betekent uitsluitend de code, **deels** betekent code plus andere tekst en **nee** betekent dat de code binnen deze limiet ontbrak. Modellen die eerst redeneren kunnen daardoor buiten de limiet vallen. Het is één zoekvraag. Herhaling vergelijkt de token-ID’s, tekst en stopreden van de Nederlandse proef.

| Model | GGUF | Code bij 512 / 8K / 16K | Gelijke herhalingen | 8K API | 16K API | Min. vrij MiB |
|---|---|---|---|---|---|---|
| Qwen3.5 0,8B | Q4_K_M | ja / ja / ja | 3/3 | 95,06 | 84,16 | 6007 |
| Llama 3.2 1B | Q4_0 | ja / ja / ja | 3/3 | 101,63 | 75,60 | 5489 |
| LFM2.5 1,2B | Q4_K_M | ja / nee / nee | 3/3 | 118,38 | 98,27 | 5847 |
| LFM3 1,7B | Q4_K_M | deels / nee / nee | 3/3 | 61,65 | 56,52 | 5439 |
| Qwen3.5 2B | Q4_0 | ja / ja / ja | 3/3 | 71,21 | 66,56 | 5371 |
| Qwen3.5 2B | Q5_K_M | ja / ja / ja | 3/3 | 64,82 | 59,32 | 5161 |
| Gemma 4 E2B | Q4_0 | ja / ja / ja | 3/3 | 51,68 | 48,82 | 5179 |
| Ministral 3 3B | Q4_0 | ja / ja / ja | 3/3 | 41,53 | 32,27 | 3073 |
| SmolLM3 3B | Q4_0 | ja / ja / deels | 3/3 | 50,55 | 39,73 | 3833 |
| Qwen3.5 4B | Q4_0 | ja / ja / ja | 3/3 | 35,52 | 33,08 | 3544 |
| Qwen3.5 4B | Q4_K_M | ja / ja / ja | 3/3 | 32,36 | 29,86 | 3538 |
| Qwen3.5 4B | Q5_K_M | ja / ja / ja | 3/3 | 30,80 | 28,06 | 3165 |
| Qwen3.5 4B | Q8_0 | ja / ja / ja | 3/3 | 28,13 | 26,11 | 1857 |
| Nemotron 3.5 Bolt E4B | UD-Q4_K_XL | ja / ja / ja | 2/3 | 29,24 | 28,79 | 3117 |
| Qwen2.5 7B | Q4_0 | ja / ja / ja | 3/3 | 24,56 | 18,65 | 1926 |
| Qwen3.5 9B | Q4_0 | ja / ja / ja | 3/3 | 23,03 | 21,99 | 1496 |
| Gemma 4 12B QAT | UD-Q4_K_XL | ja / ja / ja | 3/3 | 5,91 | 5,71 | 696 |
| LFM2.5 24B A2B | UD-IQ3_XXS | nee / nee / nee | 3/3 | 7,48 | 10,16 | 644 |
| Inkling 2 Mini | UD-IQ2_XXS | nee / nee / nee | 3/3 | 4,90 | 6,13 | 762 |
| Qwen3.8 27B (zonder CUDA-fusie) | UD-IQ2_S | ja / ja / ja | 3/3 | 1,31 | 1,08 | 257 |
| Flint v1.1 | UD-IQ2_XXS | nee / nee / nee | 1/3 | 11,33 | 10,29 | 546 |

Bij 60 van de 63 combinaties van GGUF en context leverde de Nederlandse herhaling dezelfde tokens, tekst en stopreden op.

- Verschil bij Nemotron 3.5 Bolt E4B UD-Q4_K_XL met 16384 invoertokens.
- Verschil bij Flint v1.1 UD-IQ2_XXS met 8192 invoertokens.
- Verschil bij Flint v1.1 UD-IQ2_XXS met 16384 invoertokens.

De API-kolommen hier gebruiken de totale tijd van de niet-gestreamde tekstverzoeken via /completion met een opgewarmde gemeenschappelijke prefix. De eerste API-tabel gebruikt het bestaande protocol via /v1/chat/completions. De twee proeven hebben andere prompts en instellingen.

## Langere context · standaard llama.cpp

| Model | Invoertokens | Generatie | API | Code | Herhaling | Server MiB |
|---|---|---|---|---|---|---|
| Qwen3.5 4B | 32768 | 40,10 | 27,65 | exact | gelijk | 4708 |
| Qwen3.5 4B | 65536 | 33,34 | 20,68 | exact | gelijk | 4708 |
| Qwen3.5 9B | 32768 | 26,88 | 19,82 | exact | gelijk | 5806 |

## Extra ruimte voor de zoekvraag

Bij sommige modellen waren de 16 tokens op voordat er een antwoord stond. Daarom is voor deze gevallen dezelfde vraag nogmaals gesteld met maximaal 320 tokens. Bij eos stopte het model zelf. Bij limit is de tekst afgebroken. Voor ‘alleen code’ telt de tekst na een eventuele afsluitende `</think>`-markering. Een vermelding ergens in de tekst is geen bewijs voor een correct eindantwoord. Deze proef telt niet mee voor de snelheid.

| Model | GGUF | Context | Tokens | Stop | Resultaat |
|---|---|---|---|---|---|
| Flint v1.1 | UD-IQ2_XXS | 16384 | 93 | eos | alleen code |
| Inkling 2 Mini | UD-IQ2_XXS | 16384 | 95 | eos | eindigt op code |
| LFM2.5 24B A2B | UD-IQ3_XXS | 16384 | 299 | eos | alleen code |
| LFM3 1,7B | Q4_K_M | 16384 | 68 | eos | eindigt op code |
| SmolLM3 3B | Q4_0 | 16384 | 18 | eos | eindigt op code |

## Hergebruik van de invoer bij Nemotron Bolt

Dezelfde Nederlandse vraag is afwisselend na de zoekvraag en na de Engelse schrijfopdracht gesteld. De zes invoerreeksen zijn identiek. De letters geven de verschillende uitvoerreeksen binnen deze extra proef aan. Het wisselen van de voorafgaande vraag verandert tegelijk de cache en het aantal nieuw verwerkte tokens. De proef kan die effecten niet los van elkaar verklaren.

| Model | Context | Volgorde | Hergebruikt | Nieuw | Uitvoer |
|---|---|---|---|---|---|
| Nemotron 3.5 Bolt E4B | 16384 | nl | 16335 | 49 | A |
| Nemotron 3.5 Bolt E4B | 16384 | nl2 | 16338 | 46 | B |
| Nemotron 3.5 Bolt E4B | 16384 | control-1-recall-nl | 16335 | 49 | A |
| Nemotron 3.5 Bolt E4B | 16384 | control-1-en-nl | 16338 | 46 | B |
| Nemotron 3.5 Bolt E4B | 16384 | control-2-recall-nl | 16335 | 49 | A |
| Nemotron 3.5 Bolt E4B | 16384 | control-2-en-nl | 16338 | 46 | B |

In de eerste 16K-proef verschilden de twee Nederlandse antwoorden vanaf token 25. In de extra proef keerden twee varianten afwisselend terug. Ook bij dezelfde aantallen hergebruikte tokens verschilden de antwoorden tussen beide runs. De voorgeschiedenis verschilde eveneens, want de extra proef begon direct met de opbouw naar 16K.

## Bewaking en onderbroken runs

De hoogste temperatuur in voltooide modelruns was 79 °C. De kleinste hoeveelheid vrij videogeheugen was 257 MiB. Over alle vastgelegde modelruns meldde de driver in totaal 0 µs thermische hardwarevertraging en 0,63 s softwarematige vermogensbegrenzing.

- q27.failed · CUDA-startfout bij gecombineerde RMSNorm, 64 °C, minimaal 684 MiB VRAM vrij. Alleen geslaagde runs staan in de vergelijking.
- q9.failed · temperatuurgrens, 81 °C, minimaal 1491 MiB VRAM vrij. Alleen geslaagde runs staan in de vergelijking.
- Ministral 3 · bij 512 tokens liet het standaardsjabloon te weinig ruimte voor de code. De volledige sessie is herhaald met een kort systeembericht.

## Nieuwe gewichten op disk1

- [Nemotron 3.5 Bolt E4B · UD-Q4_K_XL](https://huggingface.co/unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF/tree/b738967d6da3441a7d1c71fcec15e49e32e16ecd) · 5,06 GB
- [Gemma 4 12B QAT · UD-Q4_K_XL](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF/tree/980b060c40a8539ac159e0501a3e0f66a6365af3) · 6,72 GB
- [LFM2.5 24B A2B · UD-IQ3_XXS](https://huggingface.co/unsloth/LFM2.5-24B-A2B-GGUF/tree/aacc77834f6aa568c93b4dbd6d295059736be98c) · 8,96 GB
- [Inkling 2 Mini · UD-IQ2_XXS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) · 8,49 GB
- [Qwen3.8 27B · UD-IQ2_S](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9) · 8,42 GB
- [Flint v1.1 · UD-IQ2_XXS](https://huggingface.co/unsloth/flint-v1.1-GGUF/tree/3a53d35c54c9cc25c24d535df4d262e10ab04b33) · 11,90 GB

De zes extra bestanden beslaan samen 49,55 GB. Ze zijn gecontroleerd op SHA-256 en blijven op disk1 bewaard.


Bestandsnamen, revisies en controlesommen staan in extra.json. De aanvullende prestatietests wijzigen het fase 44-profiel niet. De volledige testopzet en beperkingen staan in Methode.txt.

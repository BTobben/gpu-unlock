# Afsluiting fase 44 op de GTX 1070

[Overzicht](../README.md) · [Testopzet](reproduceren.md)

De afsluitende API-meting op Qwen3.5-4B Q4_0 gebruikte de CUDA-server van
llama.cpp b13525. Pure generatie wordt gemeten vanaf het tweede token.
De volledige API-tijd omvat ook de wachttijd en het sluiten van de stream.

| Profiel | 8K generatie | 16K generatie | 8K API | 16K API |
|---|---:|---:|---:|---:|
| Standaard llama.cpp | 46,40 | 43,66 | 34,72 | 31,01 |
| Fase 41 | 54,43 | 49,48 | 49,36 | 44,57 |
| Fase 43 | 54,21 | 50,40 | 49,22 | 44,67 |
| **Fase 44** | **54,24** | **50,72** | **49,10** | **45,20** |

Fase 44 verhoogde de generatiesnelheid tegenover standaard llama.cpp met
16,88% op 8K en 16,19% op 16K. Geen van de acht getimede antwoorden
haalde 60 tokens/s pure generatie. De gemiddelde API-snelheid bleef onder
50 tokens/s. De vier profielen gaven elk 14 gelijke antwoorden en per
profiel waren 50.160.640 gecontroleerde FP32-scores exact gelijk.
Verificatie in groepen van twee en vier tokens gaf dezelfde logits en
opgeslagen eindtoestand als seriële uitvoering. De tests weigerden 38
bewust beschadigde meetkopieën. De vijf opstartcontroles voor de API en
de drie tests voor begrensde uitvoer zijn geslaagd.

## Compatibiliteit

- **Qwen3.5-9B** haalde eerder 8K en 16K met blokken van 512 tokens en
  maximaal 76 °C. De korte controle na de aanpassing gaf opnieuw de juiste
  code. De stopgrens blijft 81 °C.
- **Qwen3.8-27B** stopte met standaard CUDA-fusie bij de gefuseerde
  RMSNorm. De oplossing gebruikt de bestaande optie
  `GGML_CUDA_DISABLE_FUSION=1` uitsluitend voor de betrokken testserver.
  De korte controle slaagde. De eerdere 16K-meting in deze modus
  haalde 1,30 tokens/s en gaf de juiste zoekcode.
- **Ministral 3B** paste met het korte systeembericht weer binnen de
  512 invoertokens. **SmolLM3** herhaalde de eerdere prompt na het
  vastzetten van de datum in de gerenderde tekst vóór tokenisatie.
  Beide korte controles slaagden. SmolLM3 kon op 16K nog steeds extra
  tekst rond de juiste code geven.
- **LFM2.5 1,2B, LFM3, Inkling en LFM2.5 24B** vertoonden inhouds- of
  formaatfouten bij vrije uitvoer. De validatie biedt een expliciete
  manier om zulke antwoorden af te wijzen. Voor de overdracht geeft het
  voorbeeld de uitgesloten code vooraf niet mee. De oorspronkelijke
  modelcapaciteit en instructieopvolging blijven grenzen van de keuze
  van model en kwantisatie.

De voorgaande grensproef en hertest, inclusief resultaten per model en
context, staan naast dit bestand. De generatiesnelheden gelden voor de
gemeten invoer, versies en instellingen. Achtergrondbelasting en schijfcache
kunnen metingen beïnvloeden. Zie reproduceren.md voor de lokale testopzet.

## Laatste gerichte controles op Bolt en Flint

| Model | Context | Schrijfopdracht met gelijke cache-opbouw | Begrensde JSON | Overdracht met openbaar record |
|---|---:|---|---|---|
| Bolt | 16K | identieke tokens | juiste velden en waarden | geslaagd |
| Flint | 8K | identieke tokens | juiste velden en waarden | geweigerd na 192 tokens |

Bij beide schrijfproeven kwam de prompt-hash overeen met de hertest waarin
een tokenverschil optrad. De twee nieuwe herhalingen begonnen met een koud
eerste blok en bouwden de prefix in dezelfde volgorde op. Een JSON-opdracht
stond tussen beide herhalingen. Beide schrijfproeven gebruikten standaard
llama.cpp. Dit is bewijs voor de gemeten route met vaste cache-opbouw.
De winst aan reproduceerbaarheid kost extra promptverwerking.

De JSON-opdracht gebruikte een schema voor de twee vereiste velden.
De client vergeleek daarna de waarden met de testgegevens en controleerde
de stopreden. De openbare overdracht gebruikte een prompt zonder het
afzonderlijke record met de toegangscode. Flint had bij de limiet nog geen
afgeronde overdracht. De validator gaf daarom geen antwoord vrij.

De laatste tests staan in laatste-proeven.json met checksums van prompts
en uitgegeven tokenreeksen. De meting werd uitgevoerd op 24 december 2026.

## Flint: vaste plaatsing tegenover standaard llama.cpp

De aanvullende Flint v1.1 UD-IQ2_XXS-proef gebruikte de **ongewijzigde**
llama.cpp CUDA-server b13525. De standaardserver koos de CPU/GPU-verdeling
automatisch; voor de drie nieuwe serverstarts werd precies de resulterende
verdeling vastgezet. Dit is een reproduceerbaarheidscontrole van het
hybride model, geen meting van de fase 44-kernels. De 83 CPU-tensoren, 49
GPU-contextlagen, 50/50 logisch geplaatste GPU-lagen en 5466,19 MiB aan
GPU-modelgewichten bleven in de gecontroleerde runs gelijk. De K/V-cache
bleef F16 en Flash Attention stond aan.

| Invoertokens | Referentie | Afzonderlijke starts met vaste plaatsing | Exact gelijke eindantwoorden | Extra gecontroleerde cache-opbouw | Minimaal vrij VRAM, vaste starts |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8192 | standaard llama.cpp | 3 | 9/9 | — | 679 MiB |
| 16384 | standaard llama.cpp | 3 | 9/9 | — | 597 MiB |
| 32768 | standaard llama.cpp | 3 | 9/9 | 189/189 een-tokenverzoeken | 215 MiB |

Elk van de drie eindvragen betrof Nederlandse of Engelse vrije tekst of het
terugzoeken van een code. De vergelijking eiste dezelfde prompt-hash,
tekst, token-ID's, stopreden, cache-route en effectieve tensorplaatsing.
Bij 32K werden bovendien 63 cache-opbouwverzoeken per herstart woordelijk
met de referentie vergeleken. De volledige servercontext was daar 33.280
tokens. De hoogste gemeten temperatuur was 69 °C. De resultaten staan in
[8K](flint-placement.json), [16K](flint-placement-16k.json) en
[32K](flint-placement-32k.json); de validator staat in
[verify_flint_placement.py](../validation/verify_flint_placement.py).

De laatste 32K-generatiesnelheden in tokens/s tonen de spreiding tussen
serverstarts. Dit zijn afzonderlijke antwoorden, geen gecontroleerde
snelheidswinst door het vastzetten van de plaatsing.

| Antwoord op 32K | Standaard llama.cpp | Vaste plaatsing, bereik van drie starts |
| --- | ---: | ---: |
| Nederlands schrijven | 12,48 | 12,39–15,03 |
| Engels schrijven | 14,32 | 12,87–15,11 |
| Code terugzoeken | 15,10 | 14,79–15,88 |

Een vroege vaste 32K-run werd tijdens de cache-opbouw afgebroken toen door
andere GPU-activiteit nog 142 MiB vrij was. Die run telt niet mee; de drie
volledige starts voldoen aan de ingestelde grens van 170 MiB.

Bij 64K invoertokens zou dezelfde plaatsing een servercontext van 66.048
tokens vereisen. `llama-fit-params --fit-print on` berekende daarvoor 7435
MiB CUDA-geheugen, tegenover 6531 MiB bij 32K. In de lokale controle was
7029 MiB vrij; de gemeten serverresidentie op 32K plus de berekende 904
MiB extra komt op circa 7552 MiB. Er is dus geen 64K-server gestart en
geen uitvoer op 64K vergeleken. Standaard auto-fit zou een andere
CPU/GPU-verdeling kiezen. Deze geheugengrens geldt voor de bestaande
plaatsing en de toenmalige desktopbelasting, niet voor iedere mogelijke
64K-configuratie. De [geheugencontrole](flint-placement-64k-feasibility.json)
legt de gebruikte getallen vast.

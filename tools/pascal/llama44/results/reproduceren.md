# Pascal-baseline reproduceren

[Overzicht](../README.md) · [Meetresultaten](afsluiting.md)

De release bevat de broncode, testfixtures, modelcontrolesommen en
samengevatte meetgegevens. GGUF-modellen en de llama.cpp-runtime worden apart
bewaard. De Linux-binaries in het releasepakket kunnen worden gecontroleerd
met `(cd linux-x64 && sha256sum -c SHA256SUMS)` vanuit de pakketmap.

## Benodigdheden

- Linux met één NVIDIA GeForce GTX 1070. Deze configuratie is daarop getest.
- De vastgelegde llama.cpp-versie **b13525** en de bijbehorende CUDA-runtime.
  Zet `PASCAL_DIR` op de absolute map van die runtime. De launcher controleert
  de bestanden op SHA-256.
- Het Qwen3.5-4B Q4_0-model uit `src/modern.json`. De launcher controleert
  naam, omvang en SHA-256 en haalt het model op als het nog ontbreekt. Zet
  `PASCAL_MODEL_DIR` als de modellen buiten de runtimemap staan.
- Een lokaal bestand met een API-sleutel. Geef het absolute pad door met
  `PASCAL_KEY_FILE`.

Bouw je de binaries zelf, gebruik dan `src/build-all.sh` in een aparte
bouwmap en zet de resulterende map `linux-x64` naast `serve.sh`. De build en
de releasebinaries worden op dezelfde manier door de launcher gecontroleerd.

## Server en fase 44

Voer de opdrachten uit vanuit `tools/pascal/llama44`, met de bovenstaande
variabelen ingesteld:

```sh
bash serve.sh q4 stock   # standaard llama.cpp
bash serve.sh q4 p44     # gevalideerd fase 44-profiel
```

Start de profielen na elkaar. De server bindt aan `127.0.0.1`; de poort is
standaard 8080 en kan met `PASCAL_PORT` worden ingesteld. De runtime wordt
vergrendeld zodat twee van deze servers hem niet tegelijk gebruiken.

`bash meet.sh` voert de afsluitende vergelijking uit en schrijft naar een eigen
meetmap. Voor een lokale kopie van het testcorpus kan `PASCAL_CORPUS_FILE`
worden gezet. Ook daarvan wordt de SHA-256 gecontroleerd. De volledige
methode en de uitkomsten staan in [afsluiting.md](afsluiting.md) en
[fase44.json](fase44.json).

## Flint met vaste plaatsing

De extra Flint-controles draaien met de **standaard** llama.cpp-server. Ze
wijzigen het fase 44-profiel niet. Zet `PASCAL_EXTRA_MODELS` op de map met het
Flint-GGUF-bestand uit `validation/models.json`; de test controleert eerst de
omvang en SHA-256. Start daarna de referentie en de drie vaste starts:

```sh
bash validation/measure.sh --flint-placement native 32768 --fit-target 270
bash validation/measure.sh --flint-placement pinned 32768
```

Elke opdracht meldt haar eigen meetmap. Geef de vier volledige JSON-runs daaruit
in volgorde aan `validation/verify_flint_placement.py --depth 32768`. De
validator controleert de effectieve tensor- en cacheplaatsing, prompt,
uitvoertokens, tekst, stopreden, cachegebruik en GPU-telemetrie. Voor 8K of
16K kan de overeenkomstige diepte worden gebruikt.

De 32K-fitwaarde van 270 MiB bracht standaard auto-fit op de gemeten machine
naar dezelfde plaatsing als de vaste runs. Bij een andere hoeveelheid vrij
VRAM kan auto-fit een andere verdeling kiezen; de validator wijst zo'n
vergelijking af. De 64K-[geheugencontrole](flint-placement-64k-feasibility.json)
is alleen een berekening met `llama-fit-params --fit-print on`. Er is geen
64K-serverrun of uitvoervergelijking gedaan.

## Uitvoer voor automatische verwerking

Gebruik een uitvoerlimiet en controleer structuur, verplichte velden, inhoud
en stopreden voordat een modelantwoord wordt doorgegeven. De voorbeeldcontrole
in `validation/output_checks.py` is specifiek voor de synthetische
incidentopdracht. Zij wijst ongeldige JSON en afgebroken uitvoer af. De
openbare overdracht krijgt de uitgesloten toegangscode niet in de prompt;
de controle weigert een antwoord waarin die toch voorkomt.

De bredere modelmetingen en hun beperkingen staan in [grenstest.md](grenstest.md)
en [hertest.md](hertest.md).

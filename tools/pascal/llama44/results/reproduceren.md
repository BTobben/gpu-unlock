# Fase 44 draaien en narekenen

De release bevat de broncode, testfixtures en samengevatte meetgegevens.
De lokale modellen, de modeluitvoer van de brede proef en gebouwde
bibliotheken worden afzonderlijk bewaard.

Gebruik de vastgelegde llama.cpp-versie b13525 en bouw de fase 44-bibliotheken
met src/build-all.sh in een aparte bouwmap. Kopieer de map linux-x64 uit die
bouwmap naast serve.sh. Zet PASCAL_DIR op de lokale runtime met de
llama.cpp-binaire bestanden en CUDA-bibliotheken. De launcher controleert
beide op checksums. De fase 44-kernels zijn gevalideerd voor één GTX 1070
met Qwen3.5-4B Q4_0.

De API start via `bash serve.sh q4 p44` en bindt aan 127.0.0.1. Stel
PASCAL_KEY_FILE in met een absoluut pad voor authenticatie. De eindproef
draait via `bash meet.sh` en schrijft naar een eigen meetmap. De variabele
PASCAL_CORPUS_FILE kan verwijzen naar de lokale kopie van het testcorpus.
Dezelfde SHA-256-controle geldt voor de lokale kopie en de download.

De aanvullende controles draaien via `bash validation/measure.sh bolt flint`.
Stel daarvoor ook PASCAL_EXTRA_MODELS in op de map met de extra GGUF-bestanden.
Elke run controleert de modelbestanden en GPU. De aanvullende tests draaien
met een standaardserver en wijzigen de fase 44-API niet. Voor een korte
compatibiliteitsproef ondersteunt de helper ook q9, q27, ministral en smol3.
De uitgebreide eerdere metingen staan in grenstest.md en hertest.md.

Voer voor dezelfde Flint-plaatsingsproef vanuit `tools/pascal/llama44` uit:

```sh
bash validation/measure.sh --flint-placement native 32768 --fit-target 270
bash validation/measure.sh --flint-placement pinned 32768
```

Geef de vier volledige JSON-runs uit de door het script gemelde meetmappen
aan `validation/verify_flint_placement.py --depth 32768`. Voor 8K en 16K
wordt de overeenkomstige diepte gebruikt. De referentie gebruikt
llama.cpp auto-fit, de drie andere runs starten ieder een nieuwe server met
de vastgezette effectieve plaatsing. De controle weigert een gewijzigde
tensor- of cacheplaatsing, andere tokenuitvoer en onveilige GPU-telemetrie.
De 32K-fitwaarde 270 MiB was op de gemeten desktopbelasting nodig om
dezelfde effectieve verdeling te krijgen; op een andere machine of bij
ander vrij VRAM kan auto-fit een andere verdeling kiezen.

De 64K-geheugencontrole staat in
[flint-placement-64k-feasibility.json](flint-placement-64k-feasibility.json).
Dit is een berekening met `llama-fit-params --fit-print on`, geen uitgevoerde
64K-vergelijking. De vaste 32K-plaatsing wordt daarvoor niet stilzwijgend
aangepast.

Gebruik begrensde uitvoer en valideer structuur, inhoud en stopreden bij
automatische verwerking. De voorbeeldcontrole in validation/output_checks.py
is voor de synthetische testopdracht. Zij wijst ongeldige JSON en afgebroken
uitvoer af. De overdracht krijgt alleen het openbare incidentrecord en de
controle weigert een antwoord waarin de testcode toch voorkomt.

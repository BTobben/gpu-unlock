# Opzet op 23 en 24 december 2026

De herhaling richt zich op alle gemelde verschillen in de grensproef. Dat zijn de wisselende antwoorden van Bolt en Flint, de afwijkende zoekantwoorden van LFM2.5 1,2B, LFM3, SmolLM3, LFM2.5 24B, Inkling en Flint, de temperatuurstop bij Qwen3.5-9B, de CUDA-startfout bij Qwen3.8-27B en de te lange standaardprompt van Ministral 3B. Qwen3.5-4B Q4_0 is toegevoegd als vergelijkingsmodel met standaard llama.cpp.

De oorspronkelijke tekstvragen gebruiken de modellen en vastgelegde versies uit de grensproef. De modelbestanden zijn vóór de metingen opnieuw op SHA-256 gecontroleerd. De oorspronkelijke vragen zijn in dezelfde volgorde herhaald. De bredere proeven voegen een record halverwege de invoer toe, met behoud van het aantal invoertokens en de eerder genoemde code. De oorspronkelijke proeven op langere context volgen na extra opdrachten op 8K. De prompt kan daardoor identiek zijn terwijl de voorgeschiedenis van de server verschilt.

Per testserver draait één model in één slot met greedy sampling. JSON en de overdracht zijn bij Bolt, Flint en het vergelijkingsmodel waar mogelijk meermaals aangeboden. Een andere opdracht kan het aantal hergebruikte tokens wijzigen. Een tokenverschil toont dat de proef onder die omstandigheden anders uitviel. Om de precieze numerieke oorzaak vast te stellen is een vergelijking van tussenresultaten nodig.

Een juist antwoord binnen 320 tokens telt alleen voor de opdracht en het model waarvan het is gemeten. Bij antwoorden die na hun limiet geen eindantwoord hadden, noteert de tabel dat als afzonderlijke uitkomst als het model dat met een redeneermarkering aangeeft. Bij modellen zonder zo'n markering controleert de beoordeling alleen de waarneembare tekst. De Python-proef controleert de syntaxis en functienaam. Het meetprogramma voert de gegenereerde code niet uit.

Het monitorinterval is circa 350 ms. Een server stopt bij 81 °C, minder dan 170 MiB vrij GPU-geheugen, aanhoudend te weinig beschikbaar RAM, minder dan 900 MiB vrije swap of na 40 minuten. De veiligheidsstop bij 9B leidde tot een nieuwe proef met blokken van 512 tokens. De hardware-instellingen bleven gelijk. De 27B-proef met uitgeschakelde CUDA-fusie gebruikt de optie uitsluitend voor het nieuwe serverproces. Bij Ministral is het korte systeembericht na de sjablooncontrole gebruikt.

De grote modellen gebruiken ook CPU en schijf. De laadtijd en tijd tot het eerste token verschillen daarom sterk tussen koude en warme runs. De kolommen in tokens per seconde gebruiken alleen het generatiedeel van de oorspronkelijke drie schrijfverzoeken per diepte. De metingen zeggen weinig over de totale tijd van een eerste verzoek aan een zojuist gestarte server.

`models` bevat de ruwe meetrecords met prompt-hashes, tokenreeksen, tijden en telemetrie. `report.py` maakt de tabellen opnieuw met de naastgelegen originele map `grenstest`. `controle.py` controleert de volledigheid van de reeks. De scripts en records gebruiken de lokale runtime van het project. De GGUF-bestanden zijn apart bewaard.

De gewone SmolLM3-herhaling liep na middernacht. Het sjabloon voegde toen
24 december toe. De proef onder smol3-datum gaf 23 december als parameter
mee, maar in de gerenderde prompt bleef 24 december staan. De meting
smol3-datum-vast vervangt uitsluitend die datum in de gerenderde tekst vóór
tokenisatie. In het rapport toont de prompt-hash of de zoekinvoer daarmee
overeenkomt met de eerste proef.

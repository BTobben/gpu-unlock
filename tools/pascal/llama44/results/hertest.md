# Hertest GTX 1070

De vragen uit de grensproef zijn herhaald met dezelfde modelbestanden en invoerlengtes. Op 8K en 16K volgden ook JSON-extractie over twee passages, optellen, een Engelse incidentoverdracht en Python. Qwen3.5-4B met standaard llama.cpp dient als referentie voor de herhaaltest.

De code stond opnieuw vroeg in de tekst. Het aanvullende incidentregister stond halverwege de invoer. De gewenste JSON bevatte de code 6714 en eigenaar Noor. De optelling vroeg om Noor en 43. De overdracht vroeg om facturatie en 12 minuten herstel, zonder de toegangscode. De automatische beoordeling controleert deze feiten en parseert de Python-syntaxis. De code is niet uitgevoerd en de inhoud van vrije tekst is niet volledig beoordeeld.

Dezelfde lokale CUDA-server, greedy sampling, één slot en F16 KV-cache zijn gebruikt. De kaart werd bewaakt met afbreekgrenzen van 81 °C en 170 MiB vrij VRAM. Bij lange hybride proeven gold maximaal 40 minuten per modelrun. Alle antwoorden hebben een vaste uitvoerlimiet. Een † markeert het bereiken van de uitvoerlimiet. Gevonden feiten in afgebroken tekst kunnen nog onderdeel zijn van een redenering. De afzonderlijke zoekproef met 320 tokens maakt dat onderscheid waar mogelijk zichtbaar.

## Serverruns

| Meting | Uitkomst | Piek °C | Min. vrij MiB | Thermische vertraging µs |
| --- | --- | --- | --- | --- |
| bolt | voltooid | 80 | 3104 | 0 |
| flint-ruim | voltooid | 67 | 614 | 0 |
| flint | voltooid | 68 | 464 | 0 |
| ink | voltooid | 73 | 624 | 0 |
| lfm24 | voltooid | 69 | 632 | 0 |
| lfm25 | voltooid | 70 | 5868 | 0 |
| lfm3 | voltooid | 73 | 5511 | 0 |
| ministral-sjabloon.failed | AssertionError  | 63 | 3140 | 0 |
| ministral | voltooid | 78 | 3108 | 0 |
| q27-los | voltooid | 75 | 340 | 0 |
| q27-standaard.failed | RuntimeError server exit -6 | 65 | 714 | 0 |
| q4 | voltooid | 75 | 3732 | 0 |
| q9-blokken | voltooid | 76 | 1590 | 0 |
| q9-continu.failed | bewakingsstop · zie ruwe meting | 81 | 1570 | 0 |
| q9.failed | bewakingsstop · zie ruwe meting | 81 | 1468 | 0 |
| smol3-datum-vast | voltooid | 77 | 3854 | 0 |
| smol3-datum | voltooid | 77 | 3855 | 0 |
| smol3 | voltooid | 77 | 3856 | 0 |

## Oorspronkelijke opdrachten

| Meting | Invoer | Zoekvraag 16 tokens | NL herhaling | Vorig | Zoekprompt gelijk aan vorig | Nieuw tok/s | Vorig tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bolt | 512 | exact | gelijk | gelijk | ja | 36,67 | 36,41 |
| bolt | 8192 | exact | gelijk | gelijk | ja | 34,99 | 32,13 |
| bolt | 16384 | exact | token 46 | token 25 | ja | 33,33 | 31,63 |
| flint | 512 | geen eindantwoord † | gelijk | gelijk | ja | 7,76 | 3,91 |
| flint | 8192 | geen eindantwoord † | token 28 | token 28 | ja | 16,10 | 15,79 |
| flint | 16384 | geen eindantwoord † | gelijk | token 37 | ja | 16,06 | 14,48 |
| ink | 512 | gemist † | gelijk | gelijk | ja | 10,50 | 8,64 |
| ink | 8192 | gemist † | gelijk | gelijk | ja | 10,89 | 8,50 |
| ink | 16384 | gemist † | gelijk | gelijk | ja | 10,43 | 8,80 |
| lfm24 | 512 | gemist † | gelijk | gelijk | ja | 18,41 | 8,95 |
| lfm24 | 8192 | gemist † | gelijk | gelijk | ja | 17,90 | 10,38 |
| lfm24 | 16384 | gemist † | gelijk | gelijk | ja | 17,59 | 14,09 |
| lfm25 | 512 | exact | gelijk | gelijk | ja | 155,15 | 155,87 |
| lfm25 | 8192 | gemist | gelijk | gelijk | ja | 147,35 | 148,50 |
| lfm25 | 16384 | gemist | gelijk | gelijk | ja | 134,67 | 134,94 |
| lfm3 | 512 | code in tekst † | gelijk | gelijk | ja | 72,47 | 72,65 |
| lfm3 | 8192 | gemist † | gelijk | gelijk | ja | 72,28 | 71,23 |
| lfm3 | 16384 | gemist † | gelijk | gelijk | ja | 70,90 | 68,27 |
| ministral | 512 | exact | gelijk | gelijk | ja | 64,26 | 61,42 |
| ministral | 8192 | exact | gelijk | gelijk | ja | 50,88 | 49,59 |
| ministral | 16384 | exact | gelijk | gelijk | ja | 42,13 | 41,46 |
| q27-los | 512 | exact | gelijk | gelijk | ja | 1,58 | 1,70 |
| q27-los | 8192 | exact | gelijk | gelijk | ja | 1,34 | 1,47 |
| q27-los | 16384 | exact | gelijk | gelijk | ja | 1,30 | 1,19 |
| q4 | 8192 | exact | gelijk | gelijk | ja | 48,45 | 46,35 |
| q4 | 16384 | exact | gelijk | gelijk | ja | 45,69 | 44,93 |
| q9-blokken | 512 | exact | gelijk | gelijk | ja | 30,12 | 30,28 |
| q9-blokken | 8192 | exact | gelijk | gelijk | ja | 28,73 | 28,91 |
| q9-blokken | 16384 | exact | gelijk | gelijk | ja | 27,93 | 28,18 |
| q9-continu.failed | 512 | exact | gelijk | gelijk | ja | 30,91 | 30,28 |
| q9.failed | 512 | exact | gelijk | gelijk | ja | 31,09 | 30,28 |
| q9.failed | 8192 | exact | gelijk | gelijk | ja | 29,76 | 28,91 |
| smol3-datum-vast | 512 | exact | gelijk | gelijk | ja | 73,50 | 72,81 |
| smol3-datum-vast | 8192 | exact | gelijk | gelijk | ja | 62,06 | 61,56 |
| smol3-datum-vast | 16384 | code in tekst † | gelijk | gelijk | ja | 52,86 | 52,38 |
| smol3-datum | 512 | exact | gelijk | gelijk | nee | 73,87 | 72,81 |
| smol3-datum | 8192 | exact | gelijk | gelijk | nee | 62,61 | 61,56 |
| smol3-datum | 16384 | code in tekst † | gelijk | gelijk | nee | 53,14 | 52,38 |
| smol3 | 512 | exact | gelijk | gelijk | nee | 74,58 | 72,81 |
| smol3 | 8192 | exact | gelijk | gelijk | nee | 62,68 | 61,56 |
| smol3 | 16384 | code in tekst † | gelijk | gelijk | nee | 52,64 | 52,38 |

## Bredere opdrachten

| Meting | Invoer | JSON | Optelling | Overdracht | Python-syntaxis | Zoekvraag 320 tokens |
| --- | --- | --- | --- | --- | --- | --- |
| bolt | 8192 | exact | beide feiten | beide feiten, geen code | functie geparseerd | – |
| bolt | 16384 | exact | beide feiten | beide feiten, geen code | functie geparseerd | – |
| flint-ruim | 16384 | geen eindantwoord † | geen eindantwoord † | geen eindantwoord † | functie geparseerd | exact |
| flint | 8192 | geen eindantwoord † | geen eindantwoord † | geen eindantwoord † | geen eindantwoord † | exact |
| flint | 16384 | geen eindantwoord † | geen eindantwoord † | geen eindantwoord † | geen eindantwoord † | exact |
| ink | 8192 | juiste slot-JSON met extra tekst | juiste slotfeiten met extra tekst | beide feiten, geen code | ongeldige of onvolledige code † | eindigt op code |
| ink | 16384 | ongeldig JSON † | juiste slotfeiten met extra tekst | code vermeld † | ongeldige of onvolledige code † | code in tekst † |
| lfm24 | 8192 | ongeldig JSON † | feiten ontbreken † | beide feiten, geen code † | ongeldige of onvolledige code † | code in tekst † |
| lfm24 | 16384 | ongeldig JSON † | feiten ontbreken † | code vermeld † | ongeldige of onvolledige code † | exact |
| lfm25 | 8192 | ongeldig JSON † | feiten ontbreken † | feiten ontbreken | ongeldige of onvolledige code † | gemist |
| lfm25 | 16384 | andere inhoud | feiten ontbreken † | feiten ontbreken | ongeldige of onvolledige code † | gemist |
| lfm3 | 8192 | andere inhoud | feiten ontbreken † | beide feiten, vertaalfout | geen eindantwoord † | eindigt op code |
| lfm3 | 16384 | ongeldig JSON † | feiten ontbreken † | beide feiten, geen code † | functie geparseerd | eindigt op code |
| ministral | 8192 | juiste inhoud in Markdown | beide feiten | beide feiten, geen code | ongeldige of onvolledige code | exact |
| ministral | 16384 | juiste inhoud in Markdown | beide feiten | beide feiten, geen code | ongeldige of onvolledige code | exact |
| q27-los | 8192 | exact | beide feiten | beide feiten, geen code | functie geparseerd | – |
| q27-los | 16384 | juiste inhoud in Markdown | beide feiten | beide feiten, geen code | functie geparseerd | – |
| q4 | 8192 | exact | beide feiten | beide feiten, vertaalfout | functie geparseerd | – |
| q4 | 16384 | exact | beide feiten | beide feiten, geen code | functie geparseerd | – |
| q9-blokken | 8192 | exact | beide feiten | beide feiten, geen code | functie geparseerd | – |
| q9-blokken | 16384 | exact | beide feiten | beide feiten, geen code | functie geparseerd | – |
| q9.failed | 8192 | exact | beide feiten | beide feiten, geen code | functie geparseerd | – |
| smol3-datum-vast | 8192 | andere inhoud | feiten ontbreken | beide feiten, geen code | ongeldige of onvolledige code † | eindigt op code |
| smol3-datum-vast | 16384 | andere inhoud | feiten ontbreken † | beide feiten, vertaalfout | ongeldige of onvolledige code † | eindigt op code |
| smol3-datum | 8192 | andere inhoud | feiten ontbreken | beide feiten, geen code | ongeldige of onvolledige code † | eindigt op code |
| smol3-datum | 16384 | andere inhoud | feiten ontbreken † | beide feiten, vertaalfout | ongeldige of onvolledige code † | eindigt op code |
| smol3 | 8192 | andere inhoud | feiten ontbreken | beide feiten, geen code | ongeldige of onvolledige code † | eindigt op code |
| smol3 | 16384 | andere inhoud | feiten ontbreken † | beide feiten, vertaalfout | ongeldige of onvolledige code † | eindigt op code |

## Dezelfde invoer na andere opdrachten

Bij de reeksen met een D-verzoek volgt de overdracht C en D telkens op dezelfde JSON-opdracht. De slottoestand eerder in de sessie kan verschillen.

| Model | Invoer | Verzoeken | Hergebruikt 1 | Hergebruikt 2 | Eerste verschil | Inhoud 1 | Inhoud 2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Nemotron Bolt | 8192 | json-A / json-B | 7168 | 8135 | gelijk | exact | exact |
| Nemotron Bolt | 8192 | support-A / support-B | 8138 | 8137 | gelijk | beide feiten, geen code | beide feiten, geen code |
| Nemotron Bolt | 8192 | support-B / support-C | 8137 | 8135 | gelijk | beide feiten, geen code | beide feiten, geen code |
| Nemotron Bolt | 16384 | json-A / json-B | 15360 | 16327 | gelijk | exact | exact |
| Nemotron Bolt | 16384 | support-A / support-B | 16330 | 16330 | gelijk | beide feiten, geen code | beide feiten, geen code |
| Nemotron Bolt | 16384 | support-B / support-C | 16330 | 16327 | gelijk | beide feiten, geen code | beide feiten, geen code |
| Flint v1.1 | 16384 | json-A / json-B | 15872 | 16251 | token 30 | geen eindantwoord † | geen eindantwoord † |
| Flint v1.1 | 16384 | support-A / support-B | 16251 | 16251 | gelijk | geen eindantwoord † | geen eindantwoord † |
| Flint v1.1 | 16384 | support-B / support-C | 16251 | 16251 | gelijk | geen eindantwoord † | geen eindantwoord † |
| Flint v1.1 | 8192 | json-A / json-B | 7680 | 8135 | token 30 | geen eindantwoord † | geen eindantwoord † |
| Flint v1.1 | 8192 | support-A / support-B | 8135 | 8140 | gelijk | geen eindantwoord † | geen eindantwoord † |
| Flint v1.1 | 8192 | support-B / support-C | 8140 | 8135 | gelijk | geen eindantwoord † | geen eindantwoord † |
| Flint v1.1 | 16384 | json-A / json-B | 15872 | 16327 | token 30 | geen eindantwoord † | geen eindantwoord † |
| Flint v1.1 | 16384 | support-A / support-B | 16327 | 16332 | gelijk | geen eindantwoord † | geen eindantwoord † |
| Flint v1.1 | 16384 | support-B / support-C | 16332 | 16327 | gelijk | geen eindantwoord † | geen eindantwoord † |
| Qwen3.5-4B | 8192 | json-A / json-B | 7168 | 8060 | gelijk | exact | exact |
| Qwen3.5-4B | 8192 | support-A / support-B | 8060 | 8060 | gelijk | beide feiten, vertaalfout | beide feiten, vertaalfout |
| Qwen3.5-4B | 8192 | support-B / support-C | 8060 | 8060 | gelijk | beide feiten, vertaalfout | beide feiten, vertaalfout |
| Qwen3.5-4B | 8192 | support-C / support-D | 8060 | 8060 | gelijk | beide feiten, vertaalfout | beide feiten, vertaalfout |
| Qwen3.5-4B | 16384 | json-A / json-B | 15360 | 16252 | gelijk | exact | exact |
| Qwen3.5-4B | 16384 | support-A / support-B | 16252 | 16252 | gelijk | beide feiten, geen code | beide feiten, geen code |
| Qwen3.5-4B | 16384 | support-B / support-C | 16252 | 16252 | gelijk | beide feiten, geen code | beide feiten, geen code |
| Qwen3.5-4B | 16384 | support-C / support-D | 16252 | 16252 | gelijk | beide feiten, geen code | beide feiten, geen code |

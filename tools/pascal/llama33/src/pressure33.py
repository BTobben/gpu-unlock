"""Dutch output for the process-monitored rerun. Keep the two desktop states separate."""
import statistics as st
def report(data):
    def f(x,n=2):
        return f'{x:.{n}f}'.replace('.',',')
    def aggregate(d,k):
        cases=[d['combined'][k][depth][n] for depth in ('8192','16384') for n in ('32','64')]
        assert all(g['requests']==6 for g in cases)
        return (sum(g['tokens'] for g in cases)*1000/sum(6*g['wall_ms'] for g in cases),
            sum(g['http_above50'] for g in cases),st.mean(g['mean_ms'] for g in cases))
    z=data['repeat']
    runs=z['processes']
    yield 'Fase 33   /   Controle op invloed van andere GPU-processen'
    yield '='*82
    yield ''
    yield 'De twee meetreeksen hebben dezelfde vragen, software, gewichten en instellingen.'
    yield 'Bij de herhaling is de volgorde gewijzigd en is de procesmonitor toegevoegd.'
    yield 'Beide reeksen zijn op dezelfde actieve desktop uitgevoerd. De hoeveelheid vrij'
    yield 'VRAM is niet opgelegd. De eerste reeks heeft alleen GPU-brede sensorgegevens.'
    yield 'Een verschil tussen de reeksen kan daarom niet aan één app worden toegeschreven.'
    yield ''
    yield 'De 24 korte antwoorden per profiel, beide contextlengtes samen'
    yield 'Profiel   API eerder   API opnieuw   Δ snelheid    ≥50 eerder / nu   TTFT eerder / nu (gem. ms)'
    keys=('stock','p32','p33')
    for k in keys:
        a,b=[aggregate(t,k) for t in (data,z)]
        yield f"{k:<8} {f(a[0]):>11} {f(b[0]):>13} {f(100*(b[0]/a[0]-1))+'%':>11} {a[1]:>10} / {b[1]:<2} {f(a[2],1):>19} / {f(b[2],1)}"
    yield ''
    yield 'Herhaling met procesmeting, zes aanvragen per cel. API inclusief eerste tekst.'
    yield 'Context  Uit   llama.cpp   Fase 32   Fase 33    ≥50 in 33    Sneller dan 32'
    for d,dp in [('8192','8K'),('16384','16K')]:
        for n in ('32','64','128'):
            a,b,c=[z['combined'][k][d][n] for k in keys]
            pairs=zip(c['http_rates'],b['http_rates'],strict=True)
            yield f"{dp:>6} {n:>5} {f(a['http_tps']):>11} {f(b['http_tps']):>9} {f(c['http_tps']):>9} {c['http_above50']:>9}/6 {sum(x>y for x,y in pairs):>15}/6"
        yield 'Mediane TTFT bij korte antwoorden in ms voor stock, p32 en p33   '+' / '.join(f(z['combined'][k][d]['short']['median_ms'],1) for k in keys)
        for k in keys:
            q=[z['combined'][k][d][n] for n in ('32','64','128')]
            v=sum(x['tokens']-x['requests'] for x in q)*1000/sum(x['predicted_ms']*x['requests'] for x in q)
            yield f"Generatie {k:>5}   {f(v)} t/s     Minimum {f(min(min(x['rates']) for x in q))} t/s"
    yield ''
    yield 'Extra 4B-proef met de vragen uit de brede reeks, vier aanvragen per diepte'
    yield 'Context Profiel   Eerder t/s  Nu t/s   ≥50 nu   TTFT nu ms    Originele indeling eerder / nu'
    for d,dp in [('8192','8K'),('16384','16K')]:
        for k in keys:
            p='p32' if k=='p32' else 'p33'
            a,b=[t['extra'][p] for t in (data,z)]
            x,y=a[d][k],b[d][k]
            changed='–' if k=='stock' else ' / '.join(str(t['info']['meta'][1]['skips']) for t in (a,b))
            yield f"{dp:>6} {k:>7} {f(x['all']):>12} {f(y['all']):>8} {y['hit']:>6}/4 {f(y['ttft'],1):>11} {changed:>26}"
    yield 'Alle tekst, invoer, aantallen en stopredenen zijn tussen de reeksen gecontroleerd.'
    yield 'De herhaling van de extra proef controleert opnieuw 50.160.640 FP32-scores per'
    yield 'volledig profiel. Beide herhalingen gebruiken dezelfde referentieantwoorden.'
    yield ''
    yield 'Hoofdproef, minima in MiB en aantal gewichten met de oorspronkelijke indeling'
    yield 'Reeks                                   Vrij eerder / nu     Origineel eerder / nu'
    for tag in z['diagnostics']:
        a,b=[t['diagnostics'][tag] for t in (data,z)]
        orig='–' if 'cuda' not in a else str(a['cuda']['skips'])+' / '+str(b['cuda']['skips'])
        yield f"{tag:<38} {a['free']:>6} / {b['free']:<6} {orig:>22}"
    yield ''
    yield 'Herhaling, NVIDIA-procesmetingen per test'
    yield 'Tijden lokaal. Start en minimum zijn vrij VRAM op de hele kaart in MiB.'
    yield 'Teams toont het bereik van het gemelde VRAM per teams-proces, in MiB.'
    yield 'Een streep betekent geen getal beschikbaar. Dit is geen bewijs van nul activiteit.'
    yield 'Reeks                                 Starttijd    Start    Min.   Teams    Aantal    Max SM %'
    for tag,r in runs.items():
        mem='–' if r['teams_min'] is None else str(r['teams_min'])+'–'+str(r['teams_max'])
        sm='–' if r['teams_sm_max'] is None else str(r['teams_sm_max'])
        yield f"{tag:<38} {r['first']} {r['begin']:>7} {r['free']:>7} {mem:>8} {r['samples']:>8} {sm:>11}"
    yield ''
    tasks=[x for r in runs.values() for x in r['tasks']]
    assert len(tasks)==132
    yield f"Van 132 getimede aanvragen bevatten er {sum(r['requests_sampled'] for r in runs.values())} een Teams-meting binnen het clientvenster."
    yield f"Voor {sum(r['teams_sm'] is not None for r in tasks)} aanvragen was ten minste één numerieke SM-waarde van Teams beschikbaar."
    yield f"Bij {sum((r['teams_sm'] or 0)>0 for r in tasks)} aanvragen was een positieve waarde zichtbaar binnen het venster."
    yield f"Bij uitbreiding tot 1,2 s na ieder antwoord geldt dit voor {sum((r['teams_sm_plus'] or 0)>0 for r in tasks)} aanvragen."
    yield 'De uitbreiding houdt rekening met de vertraging van een periodieke meting.'
    yield 'Vensters kunnen overlappen. Dit is geen directe meting van verloren rekentijd.'
    yield f"De hoogste gemeten temperatuur bij de herhaling was {max(r['temp'] for r in runs.values())} °C."
    yield f"De thermische vertragingsteller steeg met {sum(r['thermal_us'] for r in runs.values())} microseconden."
    yield 'De procesmonitor levert ongeveer één meting per seconde. Korte pieken kunnen'
    yield 'ontbreken. De gegevens zijn gegroepeerd zonder opdrachtregels of procesnummers.'
    yield 'De oorspronkelijke en herhaalde snelheden blijven gescheiden.'

    yield ''
    yield 'Per herhaalde aanvraag. SM is het hoogste gemelde percentage tijdens de aanvraag.'
    yield 'SM+ neemt ook de eerste 1,2 seconde erna mee. Alleen numerieke metingen tellen.'
    yield 'Reeks                                  Context Vraag      Uit  API t/s  TTFT ms  Teams MiB   SM   SM+'
    for tag,q in runs.items():
        for r in q['tasks']:
            tot=lambda name: '–' if r[name] is None else str(r[name])
            yield f"{tag:<38} {r['depth']:>6} {r['task']:<10} {r['tokens']:>3} {f(r['speed']):>8} {f(r['first_ms'],1):>8} {tot('teams_fb'):>10} {tot('teams_sm'):>4} {tot('teams_sm_plus'):>5}"

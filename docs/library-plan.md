# Piano: Aleph come libreria Python

Data: 24 dicembre 2026. Stato: promessa, regole e conversazioni approvate (decisioni 1, 3 e 4), il resto è proposta; L0 è in corso. [roadmap.md](roadmap.md) resta il piano autorevole: questo documento propone come portarne avanti le Fasi 4-6, e il §8 indica dove se ne discosta.

## In breve

**Raccomandazione.** Non pubblicare tutto Aleph come "knowledge base per LLM". Pubblicare prima una libreria piccola che fa un solo lavoro:

> Le tue risposte citano delle fonti. Quando una fonte cambia o viene ritirata, Aleph ti dice quali risposte non reggono più, e lascia stare le altre.

Lo sviluppatore tiene il suo RAG e il suo LLM. Aleph registra fonti, citazioni esatte e risposte, e calcola l'impatto dei cambiamenti. `ask`, concetti, contraddizioni e il resto esistono ancora, ma non fanno parte della promessa iniziale.

Tre fatti emersi preparando il piano spiegano questa scelta:

1. **La cancellazione pulita non è più un'esclusiva.** Cognee elimina le risposte in sessione costruite sul documento rimosso; Graphiti ricostruisce i riassunti delle entità. Aleph deve distinguersi per precisione e verificabilità.
2. **Oggi Aleph è preciso sul ritiro, non sull'aggiornamento.** In una policy con tre frasi, cambiarne una sola ha fatto cadere tutti e tre i claim e tutte e tre le risposte, anche se due citazioni erano ancora identiche. L'aggiornamento è probabilmente il caso più comune, ed è lì che la libreria può valere più di una tabella SQL.
3. **La garanzia principale vive nella CLI, non nella libreria.** Da Python si può salvare un claim con una citazione che non esiste nella fonte. Va corretto prima di pubblicare qualsiasi cosa.

## Cosa è verificato e cosa no

**Verificato** il 24 dicembre 2026, su Windows con Python 3.13, con script temporanei fuori dal repository:

| Fatto | Esito |
|---|---|
| `Store.add_claim` con una citazione assente dalla fonte | Accettata. La citazione salvata è vuota e `check_invariants()` non segnala nulla |
| `Store.cache_view` con ID dichiarati diversi da quelli citati nel testo | Accettata. La risposta sopravvive al ritiro della fonte che cita |
| `Store.add_claim` e risposte già in cache | Restano valide. Solo i comandi CLI e `ingest` svuotano la cache. In L0 `Store` resta così: un nuovo claim non toglie sostegno a una risposta |
| Ritiro di una fonte (100 claim) da un archivio con 10.000 claim e 1.000 risposte | 12 ms, 40 risposte rimosse. Una sola misura |
| Inserimento di 10.000 claim uno alla volta | 21 s: serve un'operazione a blocchi |
| Uso senza il pacchetto `anthropic` | Funziona. `import citefall` scende da 1,6 s a 0,05 s e spariscono tutte le 16 dipendenze |
| `source-get` con il carattere `→` | `UnicodeEncodeError`; con `PYTHONUTF8=1` funziona |
| Test su Windows | `e2e_fake_llm.py` fallisce per un file SQLite ancora aperto; `e2e_agent_mode.py` non ha finito entro il mio limite di 100 s, quindi non ne confermo l'esito |
| Prototipo usa e getta dell'API proposta | 49 righe sopra lo `Store` attuale: il percorso base funziona. `update_source` non era incluso |

**Ipotesi, non fatti:**

- che ci siano sviluppatori con questo problema, e che lo sentano abbastanza da aggiungere una dipendenza;
- che l'aggiornamento delle fonti sia più frequente del ritiro;
- che le citazioni a livello di frase reggano su PDF reali;
- che il verificatore sia accurato: le 49 coppie esistenti sono bozze scritte ed etichettate da Claude;
- che Aleph sia pari o migliore di un RAG con citazioni: nessun confronto è stato fatto.

## 1. Per chi, quale lavoro, cosa non fa

**Utente:** chi sviluppa in Python un'applicazione che **conserva o ripubblica** risposte citate, su fonti che cambiano. Esempi: assistenti su policy interne, schede normative, sintesi di letteratura, documentazione di prodotto. Chi genera risposte usa e getta non ne ha bisogno: gli basta rifare la domanda.

**Alternative**, lette sulle loro pagine o nel loro codice:

| Alternativa | Cosa offre | Cosa resta scoperto |
|---|---|---|
| [Citations di Anthropic](https://platform.claude.com/docs/en/build-with-claude/citations) | Puntatori validi ai documenti forniti: caratteri per il testo, pagine per i PDF | Nella parte letta, nulla su cosa succede quando il documento cambia dopo la risposta |
| [Cognee](https://docs.cognee.ai/core-concepts/main-operations/forget) | `forget` elimina nodi del grafo e risposte in sessione derivate dal documento | La cronologia delle ricerche resta, se si elimina un solo documento. Nel README non ho trovato citazioni al carattere |
| [Graphiti](https://github.com/getzep/graphiti) | `remove_episode` elimina i fatti senza altro sostegno e ricostruisce i riassunti | Provenienza a livello di episodio. Richiede un database a grafo e una chiave LLM |
| [LangChain indexing](https://raw.githubusercontent.com/langchain-ai/langchain/master/libs/core/langchain_core/indexing/api.py) | Riallinea il vector store alle fonti | Non tocca le risposte già prodotte |
| [sprawll](https://pypi.org/project/sprawll/) | Pubblica solo affermazioni ancorate a fonti archiviate | Lavora per singolo report. Il README non parla di ritiro |

**Il concorrente più serio è una tabella SQL** che collega risposte e documenti. Per il ritiro di un intero documento dà quasi lo stesso risultato. Aleph deve vincere su quattro punti:

- **aggiornamenti:** cadono solo le risposte la cui citazione è cambiata;
- **citazioni:** quelle inesistenti vengono rifiutate;
- **catene:** l'invalidazione attraversa i derivati;
- **controllo:** la coerenza dell'archivio si verifica con una chiamata.

**Cosa non fa:** non è un framework RAG, un vector database, una memoria conversazionale o un rilevatore di allucinazioni. Non dice se una fonte è vera. Non promette che una frase sia corretta, solo quale controllo ha superato.

## 2. API pubblica

### I primi cinque minuti

Codice **proposto**; oggi non esiste.

```python
from citefall import KnowledgeBase

with KnowledgeBase("kb.db") as kb:
    policy = kb.add_source(
        "Data are kept for 30 days. Backups are kept for 90 days.",
        name="policy.md",
    )
    data = kb.add_claim(policy, quote="Data are kept for 30 days.")
    backup = kb.add_claim(policy, quote="Backups are kept for 90 days.")

    kb.save_answer("How long are data kept?",
                   [("Data are kept for 30 days.", [data])])
    kb.save_answer("How long are backups kept?",
                   [("Backups are kept for 90 days.", [backup])])

    # La policy cambia: una frase su due.
    change = kb.update_source(
        policy, "Data are kept for 60 days. Backups are kept for 90 days.")

    [a.question for a in change.stale_answers]   # ["How long are data kept?"]
    kb.get_answer("How long are backups kept?")  # ancora valida
    change.to_review   # la segnala: è cambiata la frase accanto
```

Non servono chiave API, server o modello. Chi usa già Citations salta gli `add_claim`: `citefall.adapters.anthropic` trasforma i blocchi della risposta in frasi e citazioni. Il prototipo l'ha fatto con dati simulati, per il testo semplice.

### Superficie

| Metodo | Risultato |
|---|---|
| `add_source(text, name, metadata=None)` | `Source` (se il contenuto esiste già, restituisce quella esistente) |
| `add_claim(source, quote, statement=None, start=None)` | `Claim` |
| `check_answer(parts)` | `AnswerCheck`, senza scrivere nulla |
| `save_answer(question, parts, key=None, attested_by=None)` | `Answer` |
| `get_answer(question \| key)`, `stale_answers()` | `Answer \| None`, elenco |
| `impact(source, new_text=None)` | `Impact`: simulazione, nessuna modifica |
| `update_source(source, new_text)` | `Impact` applicato |
| `retract(source, reason)`, `restore(source)` | `Impact` applicato |
| `check()` | violazioni degli invarianti |

I risultati sono dataclass immutabili e tipizzate, mai `sqlite3.Row`. Ad `add_claim` basta la citazione: soggetto, predicato e oggetto diventano facoltativi.

**Eccezioni:** tutte derivano da `AlephError`, con `code` stabile e campi tipizzati al posto di `ValueError("code:ids")`. Le prime sono `QuoteNotFound`, `QuoteAmbiguous`, `SourceNotFound`, `DuplicateSource`, `AnswerRejected`, `InactiveCitation`, `SchemaTooNew`. `QuoteAmbiguous` serve perché oggi una citazione ripetuta viene agganciata alla prima occorrenza senza avviso.

### Tre comportamenti nuovi

1. **`update_source` conserva ciò che regge.** Crea una nuova versione immutabile della fonte. Per ogni citazione confronta il testo, senza approssimazioni:
   - citazione assente, o frase che la contiene modificata: il claim decade, e con lui le risposte che lo citano;
   - frase identica ma frasi vicine cambiate: la risposta resta valida e compare in `change.to_review`;
   - tutto identico: passa alla nuova versione.
2. **Le risposte decadute lasciano una traccia.** Oggi la riga viene cancellata, quindi l'applicazione non sa cosa correggere. Si conservano domanda, chiave esterna, causa e data. Non la prosa, che non deve poter tornare in uso.
3. **Lo stato è sempre esplicito.** `supported` (confermata da un controllo), `attested` (garantita da una persona), `unverified` (nessun controllo ha potuto decidere). L'ultimo stato è nuovo (decisione 3, approvata).

### Cosa resta interno

Oggi, per il percorso aggiungi-verifica-ritira, uno sviluppatore deve:

- calcolare da sé gli offset e passarli a `Store.add_claim`;
- importare `query._parse_citations` e `views.check_view`;
- ricopiare da `agent_cli.cmd_view_cache` le regole che rifiutano le risposte non supportate;
- scegliere tra due ritiri: `Store.retract_source` funziona sempre, `authority.retract_source` esige metadati scientifici e segnala gli errori con un dizionario;
- interpretare `None` da `add_source` come "già presente";
- chiudere la connessione a mano, e usarla in un solo thread.

La regola: **le garanzie scendono in `Store`, la CLI diventa un involucro.** È pubblico solo ciò che esporta `citefall` insieme a `citefall.adapters`. `Store`, lo schema SQLite, i prompt e i moduli `query`, `views`, `contradictions` sono interni. `Store` resta importabile per una versione, con avviso.

La libreria non deve avere effetti all'import: oggi `log.py` installa un gestore su stderr e `llm.py` legge l'ambiente.

**Stabilità:**

- `0.x`: una versione minore può rompere l'API, con nota nel changelog e, dove possibile, avviso nella precedente.
- `1.0`: versionamento semantico, solo dopo due utenti esterni in uso reale e tre mesi senza rotture.
- File: ogni versione apre gli archivi creati dalle precedenti e rifiuta quelli più nuovi, come oggi. Un archivio per versione pubblicata entra nei test.

## 3. Nucleo e parti opzionali

| Parte | Collocazione |
|---|---|
| Fonti, claim, risposte, cascata, `check()`, controllo deterministico | **Nucleo**, promessa pubblica |
| Ricerca FTS | Nucleo, ma non in vetrina |
| `ingest`, `ask`, verificatore LLM | Opzionale: `citefall.pipeline`, sperimentale |
| Condizioni, contraddizioni, concetti, autorità, sensi dei predicati | Estensioni sperimentali, solo CLI |
| `source_metadata` | Dizionario libero nel nucleo; le regole per dominio restano nell'estensione |

**Raccomandazione:** separare subito la *superficie*, rimandare la separazione dello *schema*. Le tabelle inutilizzate non disturbano nessuno, mentre la configurazione `features` della Fase 4 richiede migrazioni e raddoppia i test. Conviene farla solo se qualcuno usa il nucleo. Fino ad allora le estensioni sono congelate: si correggono i difetti, non si aggiungono funzioni.

## 4. LLM, verificatore e integrazioni

**`anthropic` diventa un extra** (`pip install <nome>[anthropic]`), importato solo quando serve. Il nucleo passa a zero dipendenze. È una modifica piccola, perché l'assenza del pacchetto è già gestita.

**LLM proprio.** Il protocollo richiede un solo metodo, `complete(system, user, max_tokens) -> str`; il parsing JSON e il nuovo tentativo li fa la libreria. Il modello va indicato esplicitamente: un default nella libreria invecchia. Si mantiene un solo adattatore (Anthropic) e si documenta un esempio per endpoint compatibili OpenAI.

**Verificatore proprio.** Protocollo `verify(sentence, evidence, context) -> Verdict`, con `SUPPORTED | UNSUPPORTED | UNCERTAIN`. Il controllo deterministico gira sempre per primo e un verificatore esterno non può annullare un suo `UNSUPPORTED`. Il nome del verificatore finisce nel record della risposta.

Limite da dichiarare: senza un verificatore, una parafrasi è quasi sempre `UNCERTAIN`. Il controllo deterministico conferma solo la citazione integrale e respinge numeri, date, unità e negazioni aggiunti.

| Integrazione | Ora? | Perché |
|---|---|---|
| Citations di Anthropic | **Sì** | Fornisce citazioni e posizioni: è l'ingresso più economico, e rende Aleph complementare |
| Esempio con un RAG qualsiasi | **Sì** | Una pagina di documentazione, senza codice da mantenere |
| Server MCP | **Dopo la prova di domanda** | Serve agli agenti, non a chi importa una libreria. L'[SDK `mcp`](https://pypi.org/project/mcp/) chiede Python 3.11 e molte dipendenze: solo come extra, con 6-8 strumenti e non 65 |
| LangChain, LlamaIndex | **No** | Manutenzione continua senza richiesta. Si apre alla seconda richiesta di utenti diversi |

L'MCP ridotto si discosta dalla Fase 5, che prevede di esporre l'intera superficie agente.

## 5. Pacchetto e pubblicazione

**Nome: cambiarlo adesso**, finché non ci sono utenti. Su PyPI `aleph` è uno strumento di bioinformatica. [Aleph di OCCRP](https://github.com/alephdata/aleph) è un noto progetto di ricerca documentale; il gruppo ne ha annunciato la fine della manutenzione, ma prosegue con "Aleph Pro". C'è poi Aleph Alpha. `claimlayer`, raccomandato in un primo momento, è scartato: il controllo del 24 dicembre ha trovato [Claimlayer di PocketSeed](https://claimlayer.io/), che collega i contenuti aziendali alle prove che li sostengono e li controlla nel tempo, oltre a claimlayer.com (concessioni minerarie) e [ClaimLayer](https://github.com/aksiomatixx/ClaimLayer) (infortuni sul lavoro). **Deciso il 24 dicembre 2026: `citefall`.** Pacchetto e import sono già rinominati; il comando `aleph`, le variabili `ALEPH_*` e gli archivi `aleph.db` restano invariati. Il nome del repository è da decidere. Lo stesso giorno `citefall` non risultava su PyPI, npm e GitHub, e i domini .com, .io e .ai non rispondevano. I registri dei marchi non sono stati controllati: va fatto prima di pubblicare. Pacchetto e import devono avere lo stesso nome.

**Prima della pubblicazione:**

- file `LICENSE` MIT: fatto, esclusi i testi in `corpus/`;
- URL del progetto corretti;
- `py.typed`, changelog, versione letta da un solo punto;
- **sdist ripulito:** fatto, esclude `corpus/`, `CLAUDE.md` e `skills/`. Nel repository, il commento di Brocardi e le due sintesi dottrinali sono sostituiti da link in `corpus/manifest.json`; restano nella cronologia Git;
- README coerente: il comando di installazione è corretto, ma mostra ancora l'ingest di `*.pdf`, che non è supportato;
- pubblicazione da GitHub Actions con *trusted publishing*, prima su TestPyPI.

**CI:** aggiungere Windows con Python 3.10 e 3.14, un test che installa il wheel in un ambiente vuoto senza extra, il controllo dei tipi sulla superficie pubblica e l'esecuzione degli esempi. Correggere la codifica dell'output e le connessioni aperte.

**Documentazione minima:** README di una pagina, "aggiungi Aleph al tuo RAG", "cosa garantisce e cosa no", riferimento API e due esempi eseguibili: una policy che cambia e un articolo ritirato.

## 6. Formati, soprattutto PDF

La libreria riceve **testo**. L'estrazione è un passo separato, così il contratto non cambia: la citazione è alla lettera rispetto al testo canonico salvato, che è immutabile.

Una prova con [pypdfium2](https://pypi.org/project/pypdfium2/) su un PDF sintetico ha dato coordinate per carattere, ma "sub-stantial" spezzato a fine riga è diventato `sub\ufffestantial` e l'intestazione è finita nel testo. La citazione leggibile **non** si trova quindi alla lettera nell'estrazione grezza.

Progetto per `[pdf]`:

1. estrarre con pypdfium2 (licenze permissive, nessuna dipendenza Python; PyMuPDF è AGPL o commerciale);
2. applicare una normalizzazione deterministica e versionata: ricomporre le parole spezzate, unificare gli spazi, togliere le intestazioni ripetute;
3. salvare il testo canonico con hash del file, versione dell'estrattore e mappa da ogni carattere a pagina e riquadro;
4. rifiutare i PDF senza testo con un errore chiaro. Niente OCR nella prima versione;
5. lasciare a chi ha layout complessi la possibilità di passare testo e mappa propri, per esempio da Docling.

Il punto 2 cambia ciò che significa "alla lettera": alla lettera rispetto al testo canonico, con rimando alla pagina originale. Va dichiarato. Anche un aggiornamento dell'estrattore può spostare le citazioni: si gestisce come una nuova versione della fonte.

DOCX e HTML vengono dopo, su richiesta.

## 7. Prove

| Domanda | Prova | Esito che conta |
|---|---|---|
| Aleph individua le risposte giuste quando una fonte cambia? | 30 coppie di versioni reali di documenti pubblici, 150 risposte. Confronto con tabella risposta-documento e tabella risposta-chunk | Nessuna risposta colpita sfugge, e invalidazioni inutili almeno dimezzate rispetto alla tabella per documento |
| `ask` regge il confronto con un RAG con citazioni? | 100 domande da ALCE o QASPER, stesso modello, chunk citati e Citations | Attribuzione, completezza, costo e latenza, anche se Aleph perde |
| Quanto sbaglia il verificatore? | 200-300 coppie etichettate da persone, 50 doppie | Falsi accettati e falsi rifiutati, con intervalli di confidenza |
| La ricerca trova ciò che serve? | 100 domande etichettate da persone; FTS, embedding, ibrido | Recall@10, con le domande a sinonimi riportate a parte |
| Quanto costa? | Ingest di `corpus/`, poi 10.000 e 100.000 claim | Costo per 1.000 token di fonte, per risposta, latenza al 95º percentile |

**La prima prova è la più importante**, perché misura la promessa della libreria, e non richiede un verificatore. Se Aleph non batte la tabella per documento, la libreria non ha ragione di esistere.

La seconda decide il futuro di `ask`, non quello del nucleo. "autodifesa" che non trova "legittima difesa" è un problema di `ask`: chi porta il proprio RAG non lo incontra.

Ipotesi e soglie si scrivono prima di eseguire, e si pubblicano anche i risultati negativi. Le etichette umane devono venire da persone diverse da chi ha scritto i controlli. La spesa API va stimata su 10 casi e poi limitata con un tetto.

## 8. Fasi

Le dimensioni sono relative (S, M, L): mancano le basi per una stima in giorni.

### L0. Garanzie nella libreria (M) → Fase 4, parte

> **Avanzamento, 24 dicembre 2026**: fatti citazioni e ID in `Store`, ritiro unico, errori tipizzati sul percorso principale, `anthropic` facoltativo, correzioni Windows con CI verde, stato `unverified`, decadenza delle risposte di `ask` con ogni claim citato. La tabella dei fatti verificati descrive lo stato precedente. Fatti anche il nome `citefall`, gli URL, la licenza e lo sdist. I tre testi di commento in `corpus/` sono sostituiti da link. Resta il controllo dei marchi.

- **Contenuto:** controllo della citazione e degli ID citati in `Store`; un solo ritiro valido per ogni dominio; errori tipizzati; `anthropic` facoltativo; nessun effetto all'import; correzioni Windows; licenza, nome, sdist.
- **Uscita:** i due casi "Accettata" della tabella iniziale hanno un test che ne impedisce il ritorno; `check()` segnala i claim con citazione vuota o fuori posto; CI verde su Linux e Windows; il wheel funziona in un ambiente vuoto.
- **Dipendenze:** decisione 2, solo per nome, licenza e sdist. Il resto può partire.
- **Rischio:** archivi esistenti con claim non validi. Vanno segnalati, mai corretti in silenzio.
- **Congelare:** nuovi comandi CLI ed estensioni.

### L1. La cosa più piccola da provare (M) → Fase 5, anticipata

- **Contenuto:** `KnowledgeBase` con i metodi del §2, `update_source`, traccia delle risposte decadute, adattatore Citations, quickstart e due esempi. Versione alfa installabile.
- **Uscita:** una persona esterna completa il quickstart in meno di 10 minuti senza aiuto; l'esempio della policy conserva la risposta non toccata; i test a proprietà coprono `update_source`; la prova sulle versioni reali (§7, prima riga) è pubblicata.
- **Dipendenze:** L0.
- **Da risolvere:** `claim-add` e `ingest` svuotano tutta la cache. Le risposte salvate vanno separate da quelle di `ask`, altrimenti cadono anche loro.
- **Rischi:** l'aggiornamento conserva una citazione il cui senso è cambiato altrove nel documento. La segnalazione in `to_review` riduce il rischio ma non lo elimina, e va documentato.
- **Congelare:** interfaccia di revisione, MCP, PDF.

### Porta A. Qualcuno la vuole? (S, circa sei settimane)

1. **Prima del codice di L1**, parlare con 10 sviluppatori che conservano risposte citate. Domande sul passato, senza mostrare Aleph: "Quando è cambiata una fonte l'ultima volta? Come avete trovato le risposte da correggere? Cosa vi è costato?"
2. Dare l'alfa a chi ha il problema e osservare l'installazione.
3. Pubblicare un articolo con la prova sulle versioni reali, non con un elenco di funzioni.

Contano gli usi su dati propri, le segnalazioni da sconosciuti e chi la usa ancora dopo due settimane. Stelle e download no. Nessuna telemetria.

**Si continua** se almeno 4 persone su 10 raccontano un caso concreto e almeno 3 usano l'alfa su dati propri, 2 delle quali ancora dopo due settimane.
**Ci si ferma** se una sola persona o nessuna ha il problema, o se nessuno la usa su dati propri entro sei settimane dall'alfa, o se la prova del §7 non batte la tabella per documento.
**In mezzo:** un solo ciclo di correzione, poi si decide. Le soglie sulle conversazioni sono confermate (decisione 4); quelle sull'uso dell'alfa si fissano prima di distribuirla.

Fermarsi significa pubblicare i risultati, correggere i difetti noti e tenere Aleph come strumento personale o come skill per agenti.

### L2. Prove su `ask` (M) → Fasi 2, 3 e parte della 6

- **Contenuto:** confronto con RAG, etichette umane, misure di ricerca e costo.
- **Uscita:** rapporti pubblicati con i dati per ripeterli; decisione scritta su `ask`: promuovere, tenere sperimentale o togliere.
- **Dipendenze:** porta A superata, etichettatori, budget. **Rischio:** etichette scarse o di parte.
- **Fermare:** lo sviluppo di `ask`, se perde su attribuzione senza vantaggi su costo o completezza.

### L3. PDF (L) → Fase 5

- **Contenuto:** progetto del §6. Si anticipa rispetto a L2 se è il motivo principale di abbandono emerso nella porta A.
- **Uscita:** su 30 PDF reali (una e due colonne, sillabazione, note), almeno il 95% di 300 citazioni scelte da una persona si ritrova e porta alla pagina giusta; i fallimenti danno errore, mai una posizione sbagliata.
- **Dipendenze:** L1. **Rischio:** ordine delle colonne e tabelle. Se la soglia non si raggiunge, si dichiarano i layout supportati.

### L4. Nucleo separato e MCP (L) → Fasi 4 e 5

- **Contenuto:** configurazione `features`, migrazioni, server MCP ridotto se richiesto, interfaccia di revisione solo se serve agli studi della Fase 6.
- **Uscita:** criteri della Fase 4 (test completi con estensioni spente, migrazione testata, invarianti puliti) e un agente che usa gli strumenti MCP dall'inizio alla fine.
- **Dipendenze:** porta A, L2. **Rischio:** doppia matrice di test. Le estensioni senza utenti si tolgono invece di migrarle.

### L5. Versione 1.0 (S) → chiude la Fase 5

- **Uscita:** due utenti esterni in uso reale, tre mesi senza rotture, archivi di tutte le versioni pubblicate aperti nei test.
- **Dipendenze:** L1 e le fasi confermate dalla porta A. **Rischio:** promettere stabilità troppo presto.

**Dove mi discosto dalla roadmap.** La roadmap mette il confronto con il RAG prima di qualsiasi interfaccia. Propongo di anticipare solo l'API del nucleo, perché non genera risposte e quel confronto non ne misura il valore. Il vincolo resta per `ask`, MCP e interfaccia di revisione. Se approvi, la roadmap va aggiornata.

## Decisioni che spettano a te

1. **La promessa. Decisa il 24 dicembre 2026:** libreria che segue l'impatto dei cambiamenti sulle risposte. `ask` e il resto restano sperimentali. Restano aperte la 2 e la 5.
2. **Nome e pubblicazione.** `claimlayer`, approvato il 24 dicembre 2026, è stato poi scartato: esiste un prodotto molto vicino (§5). **Il nome è `citefall`, deciso lo stesso giorno.** I tre testi di commento in `corpus/` sono stati tolti e sostituiti da link; la cronologia Git non è stata riscritta.
3. **Due regole da modificare. Approvate il 24 dicembre 2026.** Si possono salvare risposte `unverified`, sempre etichettate come tali; le frasi respinte da un controllo restano rifiutate. Il ritiro vale per ogni tipo di fonte, con un motivo registrato. `CLAUDE.md` va aggiornato insieme al codice.
4. **Il tuo tempo per la porta A. Deciso il 24 dicembre 2026:** farai le 10 conversazioni prima della nuova API, con [questa traccia](interview-guide.md). Soglie confermate lo stesso giorno: 4 o più casi concreti su 10 per continuare, 2 o 3 per un solo ciclo di altre 5 conversazioni, 0 o 1 per fermarsi a L0.
5. **Risorse per le prove.** Chi etichetta i dati, e qual è il tetto di spesa per le API?

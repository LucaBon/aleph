# Traccia per le 10 conversazioni

Serve alla porta A di [library-plan.md](library-plan.md). Domanda a cui rispondere: **chi conserva risposte citate ha già avuto un problema concreto quando una fonte è cambiata?**

Durata: 25 minuti. Aleph si nomina solo alla fine.

## Chi cercare

Tutte e tre le condizioni devono essere vere:

1. sviluppa o mantiene un'applicazione che produce risposte, schede o report a partire da documenti;
2. quei testi vengono **conservati, inviati o ripubblicati**, non solo mostrati in chat;
3. le fonti cambiano almeno qualche volta l'anno.

Distribuzione indicativa: 3 su policy o conformità, 3 su letteratura scientifica o sanità, 2 su ambito legale, 2 su documentazione di prodotto. Al massimo 3 persone che già conosci: tendono a essere gentili.

**Da escludere:** chi sta solo valutando un RAG, chi vende strumenti RAG, chi ha solo un prototipo.

**Dove cercare:** contatti di secondo grado, autori di progetti pubblici che salvano risposte con citazioni, comunità di sviluppatori RAG, gruppi di sintesi delle evidenze.

## Messaggio di invito

> Ciao, sto studiando come i team gestiscono le risposte generate da documenti quando i documenti cambiano. Ho visto che lavori su [progetto]. Mi racconteresti in 25 minuti come fate oggi? Non vendo nulla e non ti chiedo di provare niente.

Versione inglese:

> Hi, I'm looking into how teams handle document-based generated answers when the documents change. I saw you work on [project]. Could you spare 25 minutes to tell me how you do it today? I'm not selling anything or asking you to try anything.

## Domande

**Contesto (5 minuti)**

1. Cosa produce la vostra applicazione, e chi legge il risultato?
2. Dove finiscono le risposte dopo essere state generate?

**L'ultimo episodio (12 minuti, la parte che conta)**

3. Quando è cambiata o è stata ritirata una fonte l'ultima volta? Raccontami cosa è successo.
4. Come ve ne siete accorti?
5. Come avete trovato le risposte da correggere? Mi mostri lo strumento o la query?
6. Quanto tempo ha richiesto, e chi se n'è occupato?
7. Che conseguenze ha avuto, o avrebbe avuto, una risposta sbagliata rimasta in giro?

**Soluzione attuale (5 minuti)**

8. Cosa avete già costruito o provato? Cosa non vi basta?
9. Quando un documento cambia in un solo punto, rigenerate tutto? È un problema?

**Chiusura (3 minuti)**

10. Chi altro dovrei sentire?
11. Solo se ha raccontato un episodio concreto: "Sto lavorando a una libreria Python per questo. Vuoi provare l'alfa sui tuoi dati?"

## Cosa evitare

- "Useresti…?", "Ti sarebbe utile…?": chiedono un'opinione, non un fatto.
- Spiegare Aleph prima della domanda 11.
- Riempire i silenzi dopo la domanda 3. Se non c'è un episodio, **è una risposta valida**: segnala.

## Come valutare

Subito dopo ogni conversazione, un punteggio:

| Punti | Significato |
|---|---|
| 0 | Non ha il problema, oppure rigenera tutto senza fastidio |
| 1 | Lo riconosce, ma non ricorda un episodio |
| 2 | Racconta un episodio concreto, con un costo |
| 3 | Come sopra, e ha già costruito o pagato una soluzione |

Conta come **caso concreto** solo un punteggio di 2 o 3.

| Casi concreti su 10 | Decisione |
|---|---|
| 4 o più | Si scrive l'API (L1) e si dà l'alfa a chi l'ha chiesta |
| 2 o 3 | Un solo ciclo: si restringe al settore dei casi trovati, con altre 5 conversazioni |
| 0 o 1 | Ci si ferma a L0 |

Dopo le prime 3 conversazioni si possono correggere le domande, **non le soglie**.

Da annotare anche: cosa innesca il problema (aggiornamento o ritiro), formato delle fonti, dove sono salvate le risposte, frasi testuali. Se gli episodi riguardano quasi solo ritiri interi, `update_source` perde priorità. Se le fonti sono quasi tutte PDF, L3 va anticipata.

## Scheda

```text
Codice: P01          Data:            Settore:
Fonti (formato, frequenza dei cambiamenti):
Dove finiscono le risposte:
Ultimo episodio:
Innesco: aggiornamento / ritiro / altro
Tempo e persone coinvolte:
Soluzione attuale:
Frase testuale:
Punteggio 0-3:       Vuole l'alfa: sì / no
```

Le schede compilate **non vanno nel repository, che è pubblico**. Usa codici al posto dei nomi, tieni a parte la corrispondenza, e chiedi il consenso prima di registrare o citare qualcuno.

"""
nlu_pipeline.py
===============

NLU-Pipeline für einen WhatsApp-basierten Kundenservice-Chatbot (Deutsch).

Erkennt **mehrere Intents pro Nutzernachricht** (Multi-Intent-Erkennung) mithilfe von:
    - **spaCy** (de_core_news_lg): Satzgrenzen-Segmentierung, Lemmatisierung, NER
    - **Semantic Router** + HuggingFaceEncoder: semantische Ähnlichkeitsklassifikation

Intent-Hierarchie
-----------------
1   Dokument
    1.1  Dokument einreichen
    1.2  Vollständigkeit der Dokumente abfragen
2   Status Abfrage
    2.1  Abfrage aktuell berechneter Streitwert
    2.2  Abfrage der eingereichten Fälle
    2.3  Abfrage des aktuellen Verfahrensstands pro Fall
3   FAQ Abfrage
    3.1  Fragen zu allgemeinem Ablauf
    3.2  Fragen zu Verortung des aktuellen Falls im Gesamtablauf
    3.3  Fragen zu rechtlichen Rahmenbedingungen
4   Menschlichen Mitarbeiter kontaktieren
    4.1  Nachricht für menschlichen Mitarbeiter hinterlassen
    4.2  Termin mit menschlichem Mitarbeiter vereinbaren

Verwendung
----------
    from nlu_pipeline import NLUPipeline

    pipeline = NLUPipeline()
    intents = pipeline.process(
        "Ich möchte Dokumente einreichen und gleichzeitig den Status abfragen."
    )
    for intent in intents:
        print(intent)

Installation
------------
    pip install -r requirements.txt
    python -m spacy download de_core_news_lg
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import spacy
from spacy.tokens import Doc

# ---------------------------------------------------------------------------
# Semantic Router – versions-tolerante Imports
# ---------------------------------------------------------------------------
from semantic_router.route import Route

try:
    from semantic_router.encoders import HuggingFaceEncoder
except ImportError:  # ältere Paket-Strukturen
    from semantic_router.encoders.huggingface import HuggingFaceEncoder  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konstanten
# ---------------------------------------------------------------------------

DEFAULT_SPACY_MODEL: str = "de_core_news_lg"

#: Multilinguales Sentence-Transformer-Modell mit sehr guter Deutsch-Unterstützung.
DEFAULT_ENCODER_MODEL: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

#: Cosine-Ähnlichkeit, ab der ein Intent als erkannt gilt (0.0 – 1.0).
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.62

#: Minimale Token-Anzahl eines Satzes, damit er einzeln bewertet wird.
MIN_SENTENCE_TOKENS: int = 3


# ---------------------------------------------------------------------------
# Intent-Datenmodell
# ---------------------------------------------------------------------------


@dataclass
class Intent:
    """Repräsentiert eine erkannte Nutzerabsicht (Intent).

    Attributes:
        intent_id:          Hierarchische ID, z. B. ``"1.1"``.
        intent_name:        Bezeichnung, z. B. ``"Dokument einreichen"``.
        parent_group_id:    ID der übergeordneten Gruppe, z. B. ``"1"``.
        parent_group_name:  Name der Gruppe, z. B. ``"Dokument"``.
        confidence:         Cosine-Ähnlichkeit [0.0 – 1.0].
        text_span:          Textteil, der diesen Intent ausgelöst hat.
    """

    intent_id: str
    intent_name: str
    parent_group_id: str
    parent_group_name: str
    confidence: float
    text_span: str = ""

    def __repr__(self) -> str:
        return (
            f"Intent("
            f"id={self.intent_id!r}, "
            f"name={self.intent_name!r}, "
            f"confidence={self.confidence:.3f}, "
            f"span={self.text_span!r})"
        )


# ---------------------------------------------------------------------------
# Intent-Metadaten (Route-Name → Intent-Attribute)
# ---------------------------------------------------------------------------

INTENT_META: dict[str, dict[str, str]] = {
    # --- 1. Dokument --------------------------------------------------------
    "dokument_einreichen": {
        "intent_id": "1.1",
        "intent_name": "Dokument einreichen",
        "parent_group_id": "1",
        "parent_group_name": "Dokument",
    },
    "dokument_vollstaendigkeit": {
        "intent_id": "1.2",
        "intent_name": "Vollständigkeit der Dokumente abfragen",
        "parent_group_id": "1",
        "parent_group_name": "Dokument",
    },
    # --- 2. Status Abfrage --------------------------------------------------
    "streitwert_abfrage": {
        "intent_id": "2.1",
        "intent_name": "Abfrage aktuell berechneter Streitwert",
        "parent_group_id": "2",
        "parent_group_name": "Status Abfrage",
    },
    "faelle_abfrage": {
        "intent_id": "2.2",
        "intent_name": "Abfrage der eingereichten Fälle",
        "parent_group_id": "2",
        "parent_group_name": "Status Abfrage",
    },
    "verfahrensstand_abfrage": {
        "intent_id": "2.3",
        "intent_name": "Abfrage des aktuellen Verfahrensstands pro Fall",
        "parent_group_id": "2",
        "parent_group_name": "Status Abfrage",
    },
    # --- 3. FAQ Abfrage -----------------------------------------------------
    "faq_allgemeiner_ablauf": {
        "intent_id": "3.1",
        "intent_name": "Fragen zu allgemeinem Ablauf",
        "parent_group_id": "3",
        "parent_group_name": "FAQ Abfrage",
    },
    "faq_fallverortung": {
        "intent_id": "3.2",
        "intent_name": "Fragen zu Verortung des aktuellen Falls im Gesamtablauf",
        "parent_group_id": "3",
        "parent_group_name": "FAQ Abfrage",
    },
    "faq_rechtliche_rahmenbedingungen": {
        "intent_id": "3.3",
        "intent_name": "Fragen zu rechtlichen Rahmenbedingungen",
        "parent_group_id": "3",
        "parent_group_name": "FAQ Abfrage",
    },
    # --- 4. Menschlichen Mitarbeiter kontaktieren ---------------------------
    "mitarbeiter_nachricht": {
        "intent_id": "4.1",
        "intent_name": "Nachricht für menschlichen Mitarbeiter hinterlassen",
        "parent_group_id": "4",
        "parent_group_name": "Menschlichen Mitarbeiter kontaktieren",
    },
    "mitarbeiter_termin": {
        "intent_id": "4.2",
        "intent_name": "Termin mit menschlichem Mitarbeiter vereinbaren",
        "parent_group_id": "4",
        "parent_group_name": "Menschlichen Mitarbeiter kontaktieren",
    },
}


# ---------------------------------------------------------------------------
# Route-Definitionen mit deutschen Trainingsäußerungen
# ---------------------------------------------------------------------------


def _build_routes() -> list[Route]:
    """Erstellt alle Semantic-Router-Routes mit deutschen Beispieläußerungen."""
    return [
        # ------------------------------------------------------------------ #
        # 1. Dokument                                                          #
        # ------------------------------------------------------------------ #
        Route(
            name="dokument_einreichen",
            utterances=[
                "Ich möchte ein Dokument einreichen.",
                "Ich schicke euch meine Unterlagen.",
                "Hier sind meine Belege.",
                "Ich habe neue Dokumente für Sie.",
                "Wie kann ich Unterlagen einreichen?",
                "Ich möchte Dateien hochladen.",
                "Ich habe eine Rechnung beizufügen.",
                "Meine Dokumente schicke ich gleich rüber.",
                "Ich habe die angeforderten Unterlagen zusammengestellt.",
                "Bitte nehmen Sie dieses Dokument entgegen.",
                "Ich sende Ihnen die Vertragsunterlagen zu.",
                "Dokument einreichen.",
                "Unterlagen hochladen.",
                "Ich möchte meinen Beleg einschicken.",
                "Hier ist die angeforderte Datei.",
            ],
        ),
        Route(
            name="dokument_vollstaendigkeit",
            utterances=[
                "Sind alle meine Unterlagen vollständig?",
                "Fehlen noch Dokumente?",
                "Welche Unterlagen fehlen noch?",
                "Ist meine Dokumentation komplett?",
                "Habe ich alle nötigen Belege eingereicht?",
                "Was muss ich noch einreichen?",
                "Sind alle Dokumente vorhanden?",
                "Welche Unterlagen brauchen Sie noch von mir?",
                "Was fehlt noch in meiner Akte?",
                "Sind meine Dokumente ausreichend?",
                "Checkliste: Welche Dokumente fehlen?",
                "Welche Belege fehlen noch?",
                "Ist die Akte vollständig?",
                "Sind alle erforderlichen Nachweise eingereicht?",
                "Was fehlt noch für meinen Fall?",
            ],
        ),
        # ------------------------------------------------------------------ #
        # 2. Status Abfrage                                                    #
        # ------------------------------------------------------------------ #
        Route(
            name="streitwert_abfrage",
            utterances=[
                "Wie hoch ist der aktuelle Streitwert?",
                "Wie wurde der Streitwert berechnet?",
                "Welchen Betrag fordere ich?",
                "Wie viel Geld steht mir zu?",
                "Was ist der berechnete Streitwert für meinen Fall?",
                "Können Sie mir den Streitwert mitteilen?",
                "Wie viel ist mein Anspruch wert?",
                "Was ist der Gesamtbetrag meiner Forderung?",
                "Auf welchen Betrag beläuft sich mein Fall?",
                "Streitwert abfragen.",
                "Wie hoch ist meine Forderung?",
                "Wie hoch ist der errechnete Streitwert?",
                "Zeig mir den aktuellen Streitwert.",
                "Was ist der Wert meines Anspruchs?",
            ],
        ),
        Route(
            name="faelle_abfrage",
            utterances=[
                "Welche Fälle habe ich eingereicht?",
                "Zeig mir meine offenen Fälle.",
                "Wie viele Fälle habe ich bei euch?",
                "Meine Fallübersicht bitte.",
                "Was sind meine aktuellen Fälle?",
                "Liste meiner Verfahren.",
                "Welche Verfahren habe ich laufen?",
                "Bitte zeig mir alle meine Fälle.",
                "Ich möchte eine Übersicht meiner Fälle sehen.",
                "Welche Anträge habe ich gestellt?",
                "Meine Verfahren anzeigen.",
                "Zeige alle eingereichten Fälle.",
                "Welche Fälle liegen bei Ihnen vor?",
                "Was sind meine anhängigen Verfahren?",
            ],
        ),
        Route(
            name="verfahrensstand_abfrage",
            utterances=[
                "Was ist der aktuelle Stand meines Falles?",
                "Wie weit ist mein Verfahren?",
                "Wo steht mein Fall gerade?",
                "Was ist der Status meines Verfahrens?",
                "Gibt es Neuigkeiten zu meinem Fall?",
                "Was passiert gerade mit meinem Fall?",
                "In welcher Phase ist mein Fall?",
                "Wie ist der Bearbeitungsstand?",
                "Hat sich bei meinem Fall etwas getan?",
                "Wie ist der aktuelle Fortschritt meines Verfahrens?",
                "Aktuellen Status des Falls abfragen.",
                "Was ist der Stand des Verfahrens?",
                "Wann wird mein Fall bearbeitet?",
                "Wie ist der aktuelle Verfahrensstand?",
                "Was ist der Bearbeitungsstatus meines Anliegens?",
            ],
        ),
        # ------------------------------------------------------------------ #
        # 3. FAQ Abfrage                                                       #
        # ------------------------------------------------------------------ #
        Route(
            name="faq_allgemeiner_ablauf",
            utterances=[
                "Wie funktioniert das Verfahren?",
                "Was ist der allgemeine Ablauf?",
                "Wie läuft das ab?",
                "Was sind die nächsten Schritte generell?",
                "Wie funktioniert dieser Service?",
                "Kannst du mir den Ablauf erklären?",
                "Was passiert nach der Anmeldung?",
                "Wie lange dauert das Verfahren insgesamt?",
                "Was muss ich generell tun?",
                "Wie sieht der Gesamtprozess aus?",
                "Wie ist der generelle Ablauf?",
                "Erkläre mir den Prozessablauf.",
                "Wie geht das Verfahren vonstatten?",
                "Was sind die Prozessschritte?",
                "Wie funktioniert das ganze System?",
            ],
        ),
        Route(
            name="faq_fallverortung",
            utterances=[
                "In welchem Schritt befindet sich mein Fall im Gesamtablauf?",
                "Wie weit sind wir im Prozess für meinen Fall?",
                "Welche Phase hat mein Fall im Gesamtprozess erreicht?",
                "Wo genau im Ablauf befinde ich mich?",
                "Welcher Schritt kommt als nächstes für meinen Fall?",
                "Wie viele Schritte sind noch übrig für meinen Fall?",
                "Was ist die aktuelle Phase meines Verfahrens im Ablauf?",
                "Wie ordne ich meinen Fall in den Gesamtablauf ein?",
                "In welchem Stadium ist mein Verfahren im Vergleich zum Gesamtprozess?",
                "Was kommt nach dem aktuellen Schritt für mich?",
                "Wie ist mein Fall im Gesamtprozess einzuordnen?",
                "Wo stehe ich im Verfahrensprozess?",
                "Mein Fall – wo ist er im Ablauf?",
                "Wie weit bin ich mit meinem Fall?",
            ],
        ),
        Route(
            name="faq_rechtliche_rahmenbedingungen",
            utterances=[
                "Was sind die rechtlichen Grundlagen?",
                "Welche Gesetze gelten hier?",
                "Was sagt das Recht dazu?",
                "Welche rechtlichen Möglichkeiten habe ich?",
                "Was sind meine rechtlichen Optionen?",
                "Welche gesetzlichen Regelungen sind relevant?",
                "Auf welcher Rechtsgrundlage basiert das Verfahren?",
                "Was besagt das Gesetz in diesem Fall?",
                "Welche Paragraphen sind relevant?",
                "Gibt es rechtliche Einschränkungen?",
                "Rechtliche Rahmenbedingungen erklären.",
                "Welche rechtlichen Regeln gelten hier?",
                "Was sind meine Rechte in diesem Verfahren?",
                "Welche gesetzlichen Vorschriften gelten?",
                "Was ist die rechtliche Grundlage?",
            ],
        ),
        # ------------------------------------------------------------------ #
        # 4. Menschlichen Mitarbeiter kontaktieren                             #
        # ------------------------------------------------------------------ #
        Route(
            name="mitarbeiter_nachricht",
            utterances=[
                "Ich möchte eine Nachricht für einen Mitarbeiter hinterlassen.",
                "Bitte leiten Sie meine Nachricht an einen Mitarbeiter weiter.",
                "Kann ich eine Notiz für Ihr Team hinterlassen?",
                "Ich brauche persönliche Beratung durch einen Mitarbeiter.",
                "Ich möchte mit einem menschlichen Mitarbeiter sprechen.",
                "Können Sie mein Anliegen an einen Mitarbeiter weitergeben?",
                "Ich habe eine wichtige Nachricht für Ihr Team.",
                "Bitte geben Sie das an Ihre Kollegen weiter.",
                "Ich möchte Kontakt mit einem Berater aufnehmen.",
                "Nachricht an Mitarbeiter hinterlassen.",
                "Mitarbeiter informieren.",
                "Ich möchte dem Sachbearbeiter etwas mitteilen.",
                "Bitte richten Sie meinem Ansprechpartner aus, dass …",
                "Ich habe einen Hinweis für den zuständigen Mitarbeiter.",
            ],
        ),
        Route(
            name="mitarbeiter_termin",
            utterances=[
                "Ich möchte einen Termin vereinbaren.",
                "Wann ist jemand für mich erreichbar?",
                "Kann ich einen Rückruf bekommen?",
                "Ich möchte einen Beratungstermin buchen.",
                "Bitte rufen Sie mich zurück.",
                "Ich hätte gerne einen Gesprächstermin.",
                "Wie kann ich einen Termin machen?",
                "Ist ein persönliches Gespräch möglich?",
                "Ich möchte telefonisch beraten werden.",
                "Wann haben Sie Zeit für ein Gespräch?",
                "Termin vereinbaren.",
                "Rückruf anfragen.",
                "Ich möchte einen Telefontermin.",
                "Wann kann ich jemanden persönlich erreichen?",
                "Ich hätte gerne ein Beratungsgespräch.",
            ],
        ),
    ]


# ---------------------------------------------------------------------------
# NLU-Pipeline
# ---------------------------------------------------------------------------


class NLUPipeline:
    """NLU-Pipeline für den WhatsApp-Kundenservice-Chatbot.

    Erkennt **mehrere Intents** pro Nutzernachricht durch:

    1. **spaCy**: Tokenisierung und Satzgrenzen-Segmentierung mit
       ``de_core_news_lg``.  Jeder Satz wird separat bewertet, um Intents
       in verschiedenen Satzteilen zu erkennen.
    2. **Semantic Router / HuggingFaceEncoder**: Jeder Satz (sowie der
       Gesamttext als Ergänzung) wird gegen alle Trainingsäußerungen
       eingebettet und per Cosine-Ähnlichkeit bewertet.
    3. **Multi-Intent-Aggregation**: Alle Routes, deren maximale Ähnlichkeit
       mit einem beliebigen Satz über dem ``confidence_threshold`` liegt,
       werden als Intent zurückgegeben.

    Args:
        spacy_model:          spaCy-Modell (Standard: ``de_core_news_lg``).
        encoder_model:        HuggingFace Sentence-Transformer-Modell.
        confidence_threshold: Mindestkonfidenz für einen Intent [0.0 – 1.0].
    """

    def __init__(
        self,
        spacy_model: str = DEFAULT_SPACY_MODEL,
        encoder_model: str = DEFAULT_ENCODER_MODEL,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        logger.info("Lade spaCy-Modell '%s' …", spacy_model)
        self.nlp: spacy.language.Language = spacy.load(spacy_model)

        logger.info("Initialisiere Encoder '%s' …", encoder_model)
        self.encoder: HuggingFaceEncoder = HuggingFaceEncoder(name=encoder_model)

        self.confidence_threshold: float = confidence_threshold
        self.routes: list[Route] = _build_routes()

        logger.info("Berechne Utterance-Embeddings für %d Routes …", len(self.routes))
        # route_name -> float32 Array (n_utterances × embedding_dim)
        self._utterance_embeddings: dict[str, np.ndarray] = {}
        self._precompute_embeddings()

        logger.info("NLU-Pipeline bereit.")

    # ---------------------------------------------------------------------- #
    # Interne Hilfsmethoden                                                    #
    # ---------------------------------------------------------------------- #

    def _precompute_embeddings(self) -> None:
        """Berechnet und cached Embeddings aller Trainingsäußerungen."""
        for route in self.routes:
            embeddings = self.encoder(route.utterances)
            self._utterance_embeddings[route.name] = np.array(
                embeddings, dtype=np.float32
            )

    def _embed(self, texts: list[str]) -> np.ndarray:
        """Gibt ein (n × d)-Array der normierten Embeddings zurück."""
        raw = np.array(self.encoder(texts), dtype=np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return raw / norms

    def _score_against_all_routes(
        self, text: str
    ) -> list[tuple[str, float]]:
        """Bewertet einen Text gegen alle Routes per Cosine-Ähnlichkeit.

        Returns:
            Liste von ``(route_name, max_cosine_similarity)``,
            absteigend nach Score sortiert.
        """
        query_emb = self._embed([text])[0]  # shape (d,)

        results: list[tuple[str, float]] = []
        for route_name, utterance_embs in self._utterance_embeddings.items():
            # Utterance-Embeddings sind *nicht* vorher normiert gespeichert
            norms = np.linalg.norm(utterance_embs, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            normed_utts = utterance_embs / norms  # (n × d)

            cosine_sims: np.ndarray = normed_utts @ query_emb  # (n,)
            max_sim = float(cosine_sims.max())
            results.append((route_name, max_sim))

        return sorted(results, key=lambda x: x[1], reverse=True)

    def _extract_sentences(self, doc: Doc) -> list[str]:
        """Gibt relevante Sätze (>= MIN_SENTENCE_TOKENS Tokens) zurück."""
        sentences: list[str] = []
        for sent in doc.sents:
            text = sent.text.strip()
            if len(sent) >= MIN_SENTENCE_TOKENS and text:
                sentences.append(text)
        return sentences

    def _make_intent(
        self, route_name: str, confidence: float, text_span: str
    ) -> Intent:
        """Erstellt ein :class:`Intent`-Objekt aus Route-Name und Score."""
        meta = INTENT_META[route_name]
        return Intent(
            intent_id=meta["intent_id"],
            intent_name=meta["intent_name"],
            parent_group_id=meta["parent_group_id"],
            parent_group_name=meta["parent_group_name"],
            confidence=round(confidence, 4),
            text_span=text_span,
        )

    # ---------------------------------------------------------------------- #
    # Öffentliche API                                                          #
    # ---------------------------------------------------------------------- #

    def process(self, text: str) -> list[Intent]:
        """Verarbeitet eine Nutzernachricht und gibt alle erkannten Intents zurück.

        Ablauf:

        1. spaCy segmentiert den Text in Sätze.
        2. Jeder Satz wird gegen alle Routes gescort.
        3. Der Gesamttext wird zusätzlich bewertet (erfasst Intents, die
           sich über Satzgrenzen erstrecken).
        4. Duplikate werden eliminiert; bei Überschneidungen gewinnt der
           höhere Konfidenzwert.
        5. Das Ergebnis ist absteigend nach Konfidenz sortiert.

        Args:
            text: Rohe Nutzernachricht.

        Returns:
            Liste von :class:`Intent`-Objekten (kann leer sein).
        """
        text = text.strip()
        if not text:
            return []

        doc: Doc = self.nlp(text)
        sentences: list[str] = self._extract_sentences(doc)

        # Fallback: Gesamttext als einzelner Satz
        if not sentences:
            sentences = [text]

        # route_name -> (confidence, text_span) – bestes Ergebnis pro Route
        detected: dict[str, tuple[float, str]] = {}

        # ── Satzebene: jeden Satz einzeln bewerten ─────────────────────────
        for sentence in sentences:
            for route_name, confidence in self._score_against_all_routes(sentence):
                if confidence >= self.confidence_threshold:
                    prev_conf = detected.get(route_name, (0.0, ""))[0]
                    if confidence > prev_conf:
                        detected[route_name] = (confidence, sentence)

        # ── Gesamttext-Ebene: erfasst Intents über Satzgrenzen hinweg ──────
        if len(sentences) > 1:
            for route_name, confidence in self._score_against_all_routes(text):
                if confidence >= self.confidence_threshold:
                    prev_conf = detected.get(route_name, (0.0, ""))[0]
                    if confidence > prev_conf:
                        detected[route_name] = (confidence, text)

        # ── Intent-Objekte bauen und sortieren ─────────────────────────────
        intents: list[Intent] = [
            self._make_intent(route_name, confidence, span)
            for route_name, (confidence, span) in detected.items()
        ]

        return sorted(intents, key=lambda i: i.confidence, reverse=True)


# ---------------------------------------------------------------------------
# Modul-Level Convenience-Funktion
# ---------------------------------------------------------------------------


_default_pipeline: Optional[NLUPipeline] = None


def get_pipeline(
    spacy_model: str = DEFAULT_SPACY_MODEL,
    encoder_model: str = DEFAULT_ENCODER_MODEL,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> NLUPipeline:
    """Gibt eine (gecachte) Standard-NLUPipeline-Instanz zurück.

    Beim ersten Aufruf werden Modelle geladen; nachfolgende Aufrufe
    geben dieselbe Instanz zurück.
    """
    global _default_pipeline
    if _default_pipeline is None:
        _default_pipeline = NLUPipeline(
            spacy_model=spacy_model,
            encoder_model=encoder_model,
            confidence_threshold=confidence_threshold,
        )
    return _default_pipeline


def recognize_intents(text: str) -> list[Intent]:
    """Komfort-Funktion: Erkennt Intents mit der Standard-Pipeline.

    Args:
        text: Rohe Nutzernachricht.

    Returns:
        Liste von :class:`Intent`-Objekten.
    """
    return get_pipeline().process(text)


# ---------------------------------------------------------------------------
# Demo / Schnelltest
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    DEMO_MESSAGES: list[str] = [
        # Einfacher Single-Intent
        "Ich möchte ein Dokument einreichen.",
        # Multi-Intent: Dokument + Status
        "Ich schicke euch die Unterlagen. Außerdem würde ich gerne den "
        "aktuellen Stand meines Verfahrens wissen.",
        # Multi-Intent: Status + Mitarbeiter
        "Wie hoch ist eigentlich mein Streitwert? "
        "Und können Sie mich bitte zurückrufen?",
        # FAQ
        "Wie läuft das Verfahren generell ab und welche Gesetze gelten dabei?",
        # Termin + Nachricht
        "Ich möchte einen Termin vereinbaren und vorher noch eine "
        "Nachricht für meinen Sachbearbeiter hinterlassen.",
        # Vollständigkeit + Verfahrensstand
        "Sind alle meine Unterlagen komplett und was ist der aktuelle "
        "Status meines Falls?",
    ]

    pipeline = NLUPipeline()

    for msg in DEMO_MESSAGES:
        print("\n" + "=" * 70)
        print(f"Eingabe: {msg}")
        print("-" * 70)
        results = pipeline.process(msg)
        if results:
            for intent in results:
                print(f"  {intent}")
        else:
            print("  (kein Intent erkannt)")

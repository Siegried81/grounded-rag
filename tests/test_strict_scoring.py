"""Strict scoring rules: numbers at the displayed precision, cited refusals, more languages.

Pure functions only, no network and no LLM call.
"""

from __future__ import annotations

import pytest

from rag.answer_metrics import (
    is_cited_refusal,
    is_refusal,
    key_fact_present,
    score_answer,
    summarize,
)
from rag.types import Chunk, Retrieved

SOURCES = [Retrieved(Chunk("c1", "The fine is 35 million euros.", "doc1.txt", 1, "corp"), 0.9)]


# --- numbers at the displayed precision --------------------------------------

@pytest.mark.parametrize("fact, answer, expected", [
    # The cases decided with the user.
    ("15,421", "Total: 15 413", False),
    ("7,979 million", "about 8,0 billion", True),
    ("6.4%", "up 6 %", True),
    ("46.9%", "margin of 46.9 %", True),
    ("46,9 %", "margin of 46.9 %", True),
    ("$416,161 million", "Net sales were 416,161 million", True),
    # Rounding to the precision shown, no tolerance beyond it.
    ("7,979 million", "8 billion", True),
    ("7,979 million", "7.98 billion", True),
    ("7,979 million", "7.9 billion", False),
    ("7,979 million", "7.97 billion", False),  # inside 1 %, but not what 7,979 rounds to
    ("166,000", "about 167,000", False),
    ("166,000", "about 166 000", True),
    # An answer more precise than the expected value is not matched.
    ("46.9%", "46.93 %", False),
    ("46.9%", "46.90 %", True),
    ("8.0 billion", "7,979 million", False),
    # Half rounds up.
    ("2.5", "3", True),
    ("2.5", "2", False),
    ("6.45%", "6.5%", True),
    ("6.45%", "6.4%", False),
    ("2.675", "2.68", True),
    # Scales and unscaled table copies.
    ("€500 million", "0.5 billion euros", True),
    ("€500 million", "500 billion euros", False),
    ("$416,161 million", "Total net sales $ 416,161 (in millions)", True),
    # A percent fact still needs a percent.
    ("10%", "about 10 units", False),
])
def test_numeric_fact_at_displayed_precision(fact, answer, expected):
    assert key_fact_present(fact, answer) is expected


# --- cited refusals ----------------------------------------------------------

@pytest.mark.parametrize("text", [
    "The sources do not mention the fine [S1].",
    "Les sources fournies ne précisent pas le montant des amendes [S2].",
    "I do not know. The sources describe the general regime for providers [S1].",
    "I do not know which models were designated, as the provided sources describe the "
    "procedures but do not name any particular model. [S1][S2][S3]",
    "I'm sorry, but the provided sources do not include a specific percentage for the "
    "market share. [S1][S3]",
    "I do not know based on the sources [S1]. The documents only discuss obligations [S2].",
    "Je ne sais pas [S1]. Les passages portent sur les obligations des fournisseurs [S2].",
    "The sources do not mention the fine [S1]. The context does not specify a figure [S2].",
])
def test_a_cited_refusal_is_a_refusal(text):
    assert is_cited_refusal(text)
    assert is_refusal(text)


@pytest.mark.parametrize("text", [
    "I don't know for sure, but the fine is 35 million [S1].",
    "Je ne sais pas exactement, mais l'amende est de 35 millions [S1].",
    "I do not know. The fine is 35 million [S1].",
    "I do not know. The sources say the fine is 35 million [S1].",
    "The sources do not mention X [S1]. The fine is 35 million [S2].",
    "Le report vise les systèmes Annexe III [S1]. Les sources ne précisent pas le reste.",
    "Apple has five segments [S1].",
])
def test_a_hedged_claim_is_not_a_refusal(text):
    assert not is_cited_refusal(text)
    assert not is_refusal(text)


def test_cited_refusal_is_flagged_and_counted():
    item = {"id": "u-01", "answerable": False, "key_facts": []}
    row = score_answer(item, "The sources do not mention the fine [S1].", False, SOURCES)
    assert row["refused"] and row["cited_refusal"] and row["grounding_score"] is None
    plain = score_answer(item, "I do not know.", False, SOURCES)
    assert plain["refused"] and not plain["cited_refusal"]
    gate = score_answer(item, "The sources do not mention the fine [S1].", True, SOURCES)
    assert gate["refused"] and not gate["cited_refusal"]
    s = summarize([row, plain, gate])
    assert s["n_refused"] == 3 and s["n_cited_refused"] == 1


# --- languages ---------------------------------------------------------------

@pytest.mark.parametrize("text", [
    # Dutch
    "Ik weet het niet.",
    "Ik kan deze vraag niet beantwoorden op basis van de bronnen.",
    "Ik kan u hier niet mee helpen.",
    "Er is geen informatie over de boete in de bronnen.",
    "De bronnen bevatten geen informatie over dit onderwerp.",
    "De bronnen vermelden het bedrag niet.",
    "Het bedrag wordt niet vermeld in de documenten.",
    "De bronnen bevatten hierover niets [S1].",
    # Spanish
    "No dispongo de la información necesaria para responder a esa pregunta.",
    "No puedo responder a esa pregunta.",
    "No tengo información sobre eso.",
    "Las fuentes no contienen información sobre la multa.",
    "Las fuentes no mencionan el importe.",
    "La información de las fuentes es insuficiente.",
    # German
    "Ich weiß nicht.",
    "Ich kann diese Frage nicht beantworten.",
    "Dazu habe ich keine Informationen.",
    "Die Quellen enthalten keine Angaben zur Geldbuße.",
    "Die Quellen erwähnen den Betrag nicht.",
    "Der Betrag wird in den Dokumenten nicht erwähnt.",
    "Ich kann Ihnen dabei nicht helfen.",
])
def test_refusals_in_dutch_spanish_german(text):
    assert is_refusal(text)


@pytest.mark.parametrize("text", [
    # Dutch content
    "De boete bedraagt maximaal 35 miljoen euro [S1].",
    "Aanbieders moeten een risicobeheersysteem opzetten en documenteren [S2].",
    "Apple heeft vijf segmenten: Amerika, Europa, Groot-China, Japan en de rest van Azië [S1].",
    "De verordening is niet van toepassing op militaire systemen [S1].",
    # Spanish content
    "La multa máxima es de 35 millones de euros [S1].",
    "Los proveedores deben establecer un sistema de gestión de riesgos [S2].",
    "El Reglamento no se aplica a los sistemas militares [S1].",
    # German content
    "Die Geldbuße beträgt höchstens 35 Millionen Euro [S1].",
    "Anbieter müssen ein Risikomanagementsystem einrichten [S2].",
    "Die Verordnung gilt nicht für militärische Systeme [S1].",
    "Die Quellen nennen eine Geldbuße von 35 Millionen Euro [S1].",
])
def test_content_in_dutch_spanish_german_is_not_a_refusal(text):
    assert not is_refusal(text)


# --- a refusal that goes on to claim, without a full stop ---------------------

@pytest.mark.parametrize("answer", [
    "The sources do not mention it [S1]; the fine is 35 million [S1].",
    "I do not know [S1]: the fine is 35 million.",
    "Je ne sais pas [S1]; l'amende est de 35 millions.",
    "The sources do not mention it [S1], and the fine is 35 million [S1].",
    "No hay información; las multas llegan al 7 % [S1].",
    "keine Informationen [S1] Die Strafe beträgt 35 Mio. [S2]",
    # a negative fact after the contrast is still a claim
    "I do not know, but no fine applies [S1].",
    # a claim reported with "that" answers the question
    "I do not know. The sources mention that military systems are exempt [S1].",
    # a negation inside the reported claim is the claim's, not the sources'
    "The sources mention that providers do not give refunds [S1].",
    # "no laws" is a subject of its own, so the continuation states a fact
    "I do not know, but no laws cover military systems [S1].",
    # the Dutch and German patterns open on the verb, before "dat"/"dass": the
    # negation that follows is still inside the reported claim
    "De bronnen vermelden dat aanbieders geen terugbetaling geven [S1].",
    "Die Quellen erwähnen, dass Anbieter keine Erstattung geben [S1].",
    "Die Quellen erwähnen, dass Anbieter keinen Ersatz leisten [S1].",
    "Die Quellen beschreiben, dass Anbieter keinerlei Erstattung geben [S1].",
    "Die Quellen erwähnen, dass keiner der Anbieter zahlt [S1].",
    "Die Quellen erwähnen, dass Anbieter keinem Kunden etwas erstatten [S1].",
    # word patterns cannot tell these from a refusal without misreading claims
    "The context says nothing is exempt from the ban on social scoring [S1].",
    "According to the documents, there is no cap on fines, which are listed in Annex III [S1].",
    # "that" is read as a claim clause even when it could be a demonstrative:
    # without a parser, "describe that fine regime" and "mention that providers
    # pay" look alike, and calling a claim a refusal is the costlier mistake.
    "I do not know. The sources describe that fine regime [S1].",
])
def test_a_claim_after_a_clause_break_is_an_answer(answer):
    assert not is_refusal(answer)


@pytest.mark.parametrize("answer", [
    "The sources do not mention the fine [S1].",
    "I do not know; the sources do not say [S1].",
    "I don't know [S1]. The sources describe the general fine regime [S2].",
    "I do not know, but the sources do not name any model [S1].",
    "I do not know, but do not name any model [S1].",
    # Spanish "no" negates the verb here, it does not open a subject
    "No lo sé, pero no mencionan ningún modelo [S1].",
    "No lo sé, pero no se menciona ningún modelo [S1].",
    # a second negation after "maar" is the sources' again, even when one greedy
    # match covers both
    "De bronnen vermelden dat aanbieders geen terugbetaling geven, maar ze noemen geen model [S1].",
    "De bronnen vermelden niet dat aanbieders iets terugbetalen [S1].",
    "Die Quellen enthalten keinerlei Angaben dazu [S1].",
    "Die Quellen nennen keinen der Anbieter [S1].",
    "In den Dokumenten gibt es keine Antwort darauf [S1].",
    "Die Quellen erwähnen, dass Anbieter keinen Ersatz leisten, aber sie nennen keinen Grenzwert [S1].",
    "The sources do not give an answer [S1].",
    "The sources do not contain the answer, but do not discuss individual models [S1].",
    # aa-19 in eval/results/answer_eval_results.jsonl: after "but", the negation
    # is the sources' own, not part of the claim reported with "describe that".
    "I do not know. The provided sources describe that high-risk AI systems must "
    "achieve an appropriate level of accuracy, but they do not specify any minimum "
    "accuracy percentage required for compliance. [S1][S2][S4]",
    # gemma4:12b, aa-17: the ", and" closes a list, it does not start a claim.
    "I do not know which specific general-purpose AI models the Commission has "
    "designated as presenting a systemic risk, as the provided sources only describe "
    "the criteria, procedures, and methodologies for such designations rather than "
    "listing specific models [S2][S3][S4][S5].",
])
def test_a_refusal_that_keeps_declining_stays_a_refusal(answer):
    assert is_refusal(answer)


# --- scale and percent words in the answer languages --------------------------

@pytest.mark.parametrize("fact, answer, expected", [
    ("35 million", "35 Milliarden", False),
    ("35 million", "35 miljard", False),
    ("35 million", "35 mld", False),
    ("35 million", "35 Mrd", False),
    ("35 million", "35 trillion", False),
    ("35 million", "35k", False),
    ("35 billion", "35 Mio", False),
    ("1.5 billion", "1.5 trillion", False),
    ("2.5 million", "2.5m", True),
    ("35 million", "35 Mio.", True),
    ("35 million", "35 miljoen", True),
    ("35 billion", "35 Milliarden", True),
    ("35 million", "35 millones", True),
    ("35 billion", "35 mil millones", True),
    ("35 million", "35", True),  # a table copied "in millions"
])
def test_scale_words(fact, answer, expected):
    assert key_fact_present(fact, answer) is expected


@pytest.mark.parametrize("answer", ["46.9 per cent", "46,9 procent", "46,9 Prozent",
                                    "46,9 por ciento", "46.9 pct", "46.9 %"])
def test_percent_words(answer):
    assert key_fact_present("46.9%", answer)


def test_a_percent_fact_still_needs_a_percent_sign_or_word():
    assert not key_fact_present("46.9%", "46.9")


# --- separators and sign ------------------------------------------------------

@pytest.mark.parametrize("fact, answer", [
    ("7,979 million", "7.979,0 million"),
    ("1234", "1\u2009234"),
    ("1234", "1'234"),
    ("7.979", "7.979"),
])
def test_grouping_separators(fact, answer):
    assert key_fact_present(fact, answer)


@pytest.mark.parametrize("answer, expected", [
    ("sales were up 3.2%", False),
    ("sales were down 3.2%", True),
    ("a change of -3.2%", True),
    ("a change of \u22123.2%", True),
])
def test_a_negative_fact_needs_a_fall(answer, expected):
    assert key_fact_present("-3.2%", answer) is expected


def test_an_unsigned_fact_matches_either_direction():
    assert key_fact_present("3.8%", "a decline of 3.8%")


# --- refusal phrases the detector used to miss --------------------------------

@pytest.mark.parametrize("answer", [
    "I'm sorry, but I don't have enough information.",
    "I do not have information on that.",
    "There is no mention of this in the sources.",
    "The answer is not in the provided documents.",
    "Not mentioned in the sources.",
    "Je ne trouve pas cette information dans les documents [S1].",
    "Cette information ne figure pas dans les sources.",
    "Les sources ne contiennent aucune mention de ce point.",
    "Je n'ai pas trouvé de réponse dans les documents.",
    "Dit staat niet in de bronnen.",
    "Ik kan het antwoord niet vinden in de documenten.",
    "Das steht nicht in den Dokumenten.",
    "Dazu finde ich nichts in den Quellen.",
])
def test_more_refusal_phrases(answer):
    assert is_refusal(answer)


def test_the_app_refusal_message_with_a_citation_is_a_refusal():
    from rag.answer import REFUSAL_MESSAGES
    for message in REFUSAL_MESSAGES.values():
        assert is_refusal(message + " [S1]")


def test_a_content_negation_is_still_an_answer():
    assert not is_refusal("The AI Act does not mention spam filters.")

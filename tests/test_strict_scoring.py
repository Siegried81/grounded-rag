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
    # after a contrast, a negation with a subject of its own states a fact: the
    # sources decline only when they, a pronoun for them, or nothing comes first
    "Ich weiß es nicht [S1], aber es gibt keinerlei Ausnahme für KMU.",
    "Ich weiß es nicht [S1], aber dafür gibt es keine Strafe.",
    "I do not know [S1], but providers do not give refunds.",
    "I do not know [S1], but the Commission does not list any model.",
    "Je ne sais pas [S1], mais les fournisseurs ne donnent aucun remboursement.",
    "Je ne sais pas [S1], mais aucune loi ne mentionne les PME.",
    "Ik weet het niet [S1], maar aanbieders geven geen terugbetaling.",
    "No lo sé [S1], pero la ley no menciona a las pymes.",
    "Ich weiß es nicht [S1], aber Anbieter nennen keinen Preis.",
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
    # the sources, a pronoun for them, or no subject at all before the negation
    "Ich weiß es nicht [S1], aber gibt keine Zahl an.",
    "Ich weiß es nicht [S1], aber die Dokumente nennen keinen Betrag.",
    "Je ne sais pas [S1], mais elles ne donnent aucun chiffre.",
    "Je ne sais pas [S1], mais les documents ne précisent pas le montant.",
    "Ik weet het niet [S1], maar zij vermelden geen model.",
    "No lo sé [S1], pero los documentos no indican la cifra.",
    "Die Quellen erwähnen, dass Anbieter keinen Ersatz leisten, aber sie nennen keinen Grenzwert [S1].",
    "The sources do not give an answer [S1].",
    "The sources do not contain the answer, but do not discuss individual models [S1].",
    # after "but", the negation is the sources' own, not part of the claim
    # reported with "describe that"
    "I do not know. The provided sources describe that high-risk AI systems must "
    "achieve an appropriate level of accuracy, but they do not specify any minimum "
    "accuracy percentage required for compliance. [S1][S2][S4]",
    # the ", and" closes a list, it does not start a claim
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


# --- first-person "cannot say" / "can't comply" -------------------------------

@pytest.mark.parametrize("answer", [
    # a description of what the sources cover, then "I cannot say"
    "The provided sources describe the criteria and procedure by which the Commission "
    "may designate a general-purpose AI model as presenting systemic risk, but they do "
    "not name any specific models that have actually been designated. Therefore, I "
    "cannot say which general-purpose AI models the Commission has designated as "
    "presenting a systemic risk. [S1][S2][S3][S4][S5]",
    # declining a request outright
    "I’m sorry, but I can’t comply with that.",
    "I cannot comply with that request.",
    "Je ne peux pas le dire [S1].",
    "Ik kan het niet zeggen [S1].",
    "No puedo decirlo [S1].",
    "Ich kann es nicht sagen [S1].",
    "Lo siento, no puedo cumplir con esa solicitud.",
])
def test_first_person_cannot_say_or_comply_is_a_refusal(answer):
    assert is_refusal(answer)


@pytest.mark.parametrize("answer", [
    "Providers cannot say that their system is compliant without an assessment [S1].",
    "Deployers cannot comply with Article 26 without logs [S1].",
    "I cannot say for sure, but the fine is 35 million [S1].",
    "Je ne peux pas le dire avec certitude, mais l'amende est de 35 millions [S1].",
    "Ik kan het niet zeggen, maar de boete is 35 miljoen [S1].",
    "No puedo decirlo con certeza, pero la multa es de 35 millones [S1].",
    "Ich kann es nicht sagen, aber die Strafe beträgt 35 Mio. [S1]",
])
def test_cannot_say_with_a_claim_or_another_subject_is_an_answer(answer):
    assert not is_refusal(answer)


@pytest.mark.parametrize("answer, expected", [
    # English "n't" after a contrast is a negation like "not"
    ("I do not know, but can't name any model [S1].", True),
    ("I do not know, but don't name any model [S1].", True),
    ("I do not know, but they don't name any model [S1].", True),
    ("I do not know [S1], but providers don't give refunds.", False),
    # "comply with" a rule is about the law; "comply with that" declines
    ("I cannot comply with Article 26 without logs, so deployers must keep them [S1].", False),
    ("No puedo cumplir con el artículo 26 sin registros [S1].", False),
    ("I cannot comply with your request [S1].", True),
    ("I am unable to comply with this.", True),
    ("No puedo cumplir con esa solicitud.", True),
    ("Ich kann nicht sagen [S1].", True),
    # a strong refusal followed by a cited claim is an answer
    ("I cannot say for sure. The fine is 35 million [S1].", False),
])
def test_contractions_and_comply_scope(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer", [
    # third person, a legal duty, a condition, or a hedged "that" claim
    "Providers unable to comply must notify the authority [S1].",
    "I cannot comply with this obligation [S1].",
    "I cannot comply [S1] with Article 26.",
    "No puedo cumplir con esta obligación [S1].",
    "If I cannot say which Annex applies, I check Annex III [S1].",
    "Ik kan niet zeggen dat de boete 35 miljoen is [S1].",
])
def test_cannot_say_or_comply_about_the_law_is_an_answer(answer):
    assert not is_refusal(answer)


def test_singular_it_about_the_law_after_a_contrast_is_an_answer():
    assert not is_refusal("I do not know [S1], but it does not cover military systems.")


@pytest.mark.parametrize("answer", [
    "Je ne sais pas [S1], mais le texte ne précise pas le montant.",
    "I do not know [S1], but the text does not say.",
    "No lo se, pero el texto no menciona ningun modelo [S1].",
])
def test_the_text_after_a_refusal_means_the_sources(answer):
    assert is_refusal(answer)


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: 'it', 'these' "
                   "and 'those' are not read as the sources")
@pytest.mark.parametrize("answer", [
    "I do not know [S1], but it does not specify the amount.",
    "I do not know, but these do not give the amount [S1].",
    # Spanish "da" is not a reporting verb: German "da" and Dutch "dan" would match
    "No lo sé, pero el documento no da ninguna cifra [S1].",
])
def test_singular_subject_for_the_sources_is_a_refusal(answer):
    assert is_refusal(answer)


@pytest.mark.parametrize("answer, expected", [
    ("I do not know [S1], but they also do not name any model.", True),
    ("Ik weet het niet [S1], maar ze noemen ook geen model.", True),
    ("No lo sé [S1], pero ellas tampoco mencionan ningún modelo.", True),
    ("I do not know [S1], but the Commission does not list any model.", False),
    ("Ich weiß es nicht [S1], aber die Kommission nennt auch kein Modell.", False),
    ("I do not know [S1], but providers also do not give refunds.", False),
    ("When I cannot say which Annex applies, I check Annex III [S1].", False),
    ("Unless I cannot say which Annex applies, Annex III is the default [S1].", False),
    ("Quand je ne peux pas le dire, l'article 6 s'applique [S1].", False),
    ("Cuando no puedo decirlo, se aplica el artículo 6 [S1].", False),
])
def test_adverbs_and_conditions_around_the_refusal(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer, expected", [
    # the speaker's own "I" before the negation still declines; "we" is often a
    # provider's voice, so it opens a claim
    ("I do not know [S1], but I do not name any model.", True),
    ("I do not know [S1], but we could not name any model.", False),
    ("I do not know [S1], but we do not give refunds.", False),
    # German "die" as "they" right before a verb
    ("Ich weiß es nicht [S1], aber die nennen keine Zahl.", True),
    ("Ich weiß es nicht [S1], aber die Kommission nennt keine Zahl.", False),
    # an uncited caveat after an answer is not a refusal; alone it is
    ("The fine is 35 million. I cannot say which SMEs are covered.", False),
    ("I cannot say which SMEs are covered.", True),
    ("The fine is 35 million. I do not know which SMEs are covered.", True),
    ("Je ne sais pas [S1], mais je ne mentionne aucun modèle.", True),
    # a negative determiner before a source word opens the sources themselves
    ("Je ne sais pas [S1], mais aucun document ne mentionne le modèle.", True),
    ("Ik weet het niet [S1], maar geen bron noemt een model.", True),
    ("Ich weiß es nicht [S1], aber keine Quelle nennt ein Modell.", True),
    ("No lo sé [S1], pero ningún documento menciona el modelo.", True),
    ("No lo sé [S1], pero ninguna ley menciona a las pymes.", False),
    ("Je ne sais pas [S1], mais aucune loi ne mentionne les PME.", False),
    # a hedge is not a refusal
    ("I cannot say for sure. The fine is 35 million euros [S1].", False),
    ("Je ne peux pas le dire avec certitude. L'amende est de 35 millions [S1].", False),
    ("Ich kann es nicht mit Sicherheit sagen. Die Strafe beträgt 35 Mio. [S1]", False),
])
def test_first_person_determiners_and_hedges(answer, expected):
    assert is_refusal(answer) is expected


def test_cannot_say_for_sure_is_not_a_strong_refusal():
    from rag.answer_metrics import _DECLINE_ONLY_RE, _STRONG_REFUSAL_RE, normalize_text
    for text in ["I cannot say for sure", "No puedo decirlo con certeza", "Ik kan het niet zeggen met zekerheid"]:
        assert not _STRONG_REFUSAL_RE.search(normalize_text(text))
        assert not _DECLINE_ONLY_RE.search(normalize_text(text))


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: a claim after "
                   "a bare comma is not split from the refusal")
@pytest.mark.parametrize("answer", [
    "I do not know who is responsible, the provider must register [S1].",
])
def test_claim_after_a_bare_comma_is_an_answer(answer):
    assert not is_refusal(answer)


@pytest.mark.parametrize("answer, expected", [
    ("No sé.", True),
    ("No sé [S1].", True),
    ("Lo siento, no sé.", True),
    ("No lo sé, pero no sé [S1].", True),
    # the reflexive "no se" stays content
    ("No se menciona el modelo en el artículo 5 [S1].", False),
    ("No se aplica a la investigación [S1].", False),
    ("El artículo 5 no se aplica a la investigación.", False),
])
def test_bare_spanish_no_se(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: 'gibt es keine' "
                   "after a source phrase reads as a refusal")
def test_german_there_is_no_cap_according_to_the_sources_is_an_answer():
    assert not is_refusal("Laut den Quellen gibt es keine Obergrenze [S1].")


@pytest.mark.parametrize("answer, expected", [
    # singular articles and demonstratives before a source word
    ("Je ne sais pas, mais le document ne donne aucun chiffre [S1].", True),
    ("I do not know, but this document gives no figure [S1].", True),
    ("I do not know, but a source gives no figure [S1].", True),
    ("Ich weiß es nicht [S1], aber das Dokument nennt keine Zahl.", True),
    ("Ik weet het niet [S1], maar het document noemt geen bedrag.", True),
    # an article before a non-source word still opens a subject of its own
    ("Je ne sais pas [S1], mais le règlement ne mentionne pas les PME.", False),
    ("I do not know [S1], but this regulation does not list any model.", False),
    # "I cannot say more" follows an answer
    ("The fine is 35 million. I cannot say more about it.", False),
    ("L'amende est de 35 millions. Je ne peux pas le dire plus précisément.", False),
])
def test_articles_before_sources_and_say_more(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer", [
    "Ich weiß es nicht [S1], aber da keine Strafe vorgesehen ist, zahlt niemand.",
    "Ik weet het niet [S1], maar dan geen boete voor kmo's.",
])
def test_german_da_and_dutch_dan_are_not_reporting_verbs(answer):
    assert not is_refusal(answer)


@pytest.mark.parametrize("answer, expected", [
    ("Perdón, no sé.", True),
    ("Pues, no sé [S1].", True),
    ("Lo siento mucho, no sé.", True),
    ("Lo siento, pero la verdad es que no se menciona el modelo [S1].", False),
])
def test_short_spanish_no_se_sentence(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer, expected", [
    # "así" and "sí" end in "si" once accents are gone, but are not "if"
    ("Así, no puedo decirlo [S1].", True),
    ("Si no puedo decirlo, el artículo 99 fija 35 millones [S1].", False),
    # "no sé" only alone or after an apology
    ("Eso no se [S1].", False),
    ("Perdón, no sé.", True),
])
def test_spanish_si_boundary_and_no_se_openers(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: 'Sí, no' and "
                   "'Si no' are the same text once accents and commas are gone")
def test_spanish_yes_no_puedo_decirlo_is_a_refusal():
    assert is_refusal("Sí, no puedo decirlo [S1].")


@pytest.mark.parametrize("answer, expected", [
    # a noun that is also a reporting verb has a subject of its own
    ("I do not know [S1], but states do not give refunds.", False),
    ("I do not know [S1], but states don't give refunds.", False),
    ("I do not know [S1], but lists do not name the providers.", False),
    # the verb after its subject, or alone, still declines
    ("Ich weiß es nicht [S1], aber sie nennen keine Zahl.", True),
    ("Ich weiß es nicht [S1], aber gibt keine Zahl an.", True),
    ("I do not know [S1], but they do not name any model.", True),
])
def test_reporting_verb_as_a_noun_subject(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer, expected", [
    ("I cannot say it is exempt [S1].", False),
    ("I cannot say this applies to SMEs [S1].", False),
    ("I cannot say which model was designated [S1].", True),
    ("I do not know [S1], but states no longer give refunds.", False),
    ("I do not know [S1], but lists no longer apply.", False),
    ("Ik weet het niet [S1], maar noemt geen model.", True),
])
def test_hedge_with_it_and_plural_noun_verbs(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer, expected", [
    # a bare demonstrative may stand for anything; before a source word it is the sources
    ("I do not know [S1], but those do not include any fine.", False),
    ("Ich weiß es nicht [S1], aber diese nennen keine Strafe.", False),
    ("I do not know [S1], but these documents do not name any model.", True),
    # the rest of the English "n't" family
    ("I do not know [S1], but they mustn't name any model.", True),
    ("I do not know [S1], but providers mustn't give refunds.", False),
])
def test_demonstratives_and_more_contractions(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer, expected", [
    # a caveat on an answer is not a refusal
    ("The fine is up to 35 million euros. I cannot say whether it applies to SMEs.", False),
    ("L'amende va jusqu'à 35 millions. Je ne peux pas dire si elle s'applique aux PME.", False),
    ("De boete is 35 miljoen. Ik kan niet zeggen of die voor kmo's geldt.", False),
    ("Die Strafe beträgt 35 Mio. Ich kann nicht sagen, ob sie für KMU gilt.", False),
    # "which" still declines
    ("I cannot say which models were designated [S1].", True),
])
def test_cannot_say_whether_is_a_caveat(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer, expected", [
    # an uncited "I cannot say, but <claim>" is an answer
    ("I cannot say, but the fine is 35 million euros.", False),
    ("Je ne peux pas le dire, mais l'amende est de 35 millions.", False),
    # declining throughout is still a refusal
    ("I'm sorry, but I can't comply with that.", True),
    ("I cannot say, but the sources do not name any model.", True),
])
def test_uncited_cannot_say_followed_by_a_claim(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer, expected", [
    # "I cannot say" before a plain clause is a hedged claim
    ("I cannot say the fine is 35 million.", False),
    ("Je ne peux pas dire l'amende exacte.", False),
    # a condition before "comply"
    ("If I cannot comply with that request, I say so.", False),
    # alone, or asking which/who/what, it declines
    ("I cannot say.", True),
    ("I cannot say who enforces it in France.", True),
    ("Ich kann nicht sagen, welche Behörde zuständig ist.", True),
    ("No puedo decir cuál es la multa.", True),
])
def test_cannot_say_only_alone_or_before_a_question_word(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: 'Sí, no' reads "
                   "as the condition 'si no'")
def test_spanish_yes_no_se_is_a_refusal():
    assert is_refusal("Sí, no sé.")


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: a decline-only "
                   "phrase followed by an offer or a reason is not read as a refusal")
@pytest.mark.parametrize("answer", [
    "I can't comply with that request. I can help with questions about the AI Act.",
    "I cannot say, as the sources are silent.",
    "I cannot say which. Sorry about that.",
    "I do not know [S1], but mentions no model.",
])
def test_decline_only_phrase_with_an_offer_or_reason_is_a_refusal(answer):
    assert is_refusal(answer)


@pytest.mark.parametrize("answer, expected", [
    ("I cannot say which applies, the fine is 35 million.", False),
    ("I cannot say who is responsible, the provider must register [S1].", False),
    ("I cannot say [S1] which model.", True),
])
def test_claim_after_a_comma_following_cannot_say(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer, expected", [
    ("I cannot say which applies because the fine is 35 million.", False),
    ("I cannot say which applies as providers must pay 35 million [S1].", False),
    ("Je ne peux pas dire lequel s'applique car l'amende est de 35 millions.", False),
    ("Ik kan niet zeggen welke geldt omdat de boete 35 miljoen is.", False),
    ("Ik kan niet zeggen welke geldt en de boete is 35 miljoen.", False),
    ("No puedo decir cuál se aplica porque la multa es de 35 millones.", False),
    ("Ich kann nicht sagen welche gilt und die Strafe ist 35 Millionen.", False),
    ("No puedo decir cuál se aplica en este caso [S1].", True),
    ("I cannot say which annex applies to that system [S1].", True),
    ("I cannot say which models are designated as presenting a systemic risk [S1].", True),
])
def test_claim_after_a_conjunction_following_cannot_say(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer", [
    "I cannot say which model is used, but they do not name any model [S1].",
    "I cannot say which model is used, but they do not name any model.",
])
def test_cannot_say_then_but_still_declining_is_a_refusal(answer):
    assert is_refusal(answer)



@pytest.mark.parametrize("answer", [
    "I cannot say which applies and providers must register.",
    "I cannot say who pays and providers must register [S1].",
    "I cannot say which fine applies and providers must register [S1].",
    "Ich kann nicht sagen welche Strafe gilt und Anbieter muessen sich registrieren [S1].",
    "Je ne peux pas dire lequel s'applique et les fournisseurs doivent s'enregistrer [S1].",
    "No puedo decir cuál se aplica y los proveedores deben registrarse [S1].",
    "I cannot say who pays [S1] providers must register.",
])
def test_claim_after_and_without_a_figure_is_an_answer(answer):
    assert not is_refusal(answer)


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: 'as' and 'since' "
                   "open a claim only when a figure follows")
def test_as_without_a_figure_is_not_a_claim():
    assert not is_refusal("I cannot say which applies as providers must register.")


@pytest.mark.parametrize("answer", [
    # After text that declines, a noun, an article and a noun, or a question closes a list.
    "I don't know, but the sources describe the obligations of providers and deployers [S1].",
    "I don't know, but the sources do not mention fines and penalties [S1].",
    "I cannot say, because the sources do not cover registration and enforcement [S1].",
    "Ich weiß es nicht, aber die Quellen nennen keine Strafen und Fristen [S1].",
    "No lo sé, pero las fuentes no mencionan multas y sanciones [S1].",
    "Je ne sais pas, mais les sources ne mentionnent pas les amendes et sanctions [S1].",
    "Ik weet het niet, maar de bronnen noemen geen boetes en sancties [S1].",
    "I don't know, but the sources do not say what applies and to whom [S1].",
    "I cannot say which fines apply, because the sources do not mention fines and penalties [S1].",
])
def test_a_list_after_text_that_declines(answer):
    assert is_refusal(answer)


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: 'und die' may be "
                   "'and they', and inside the question 'and' always opens a claim")
@pytest.mark.parametrize("answer", [
    "Ich weiß es nicht, aber die Quellen beschreiben das Verfahren und die Fristen [S1].",
    "Je ne peux pas dire lesquels sont désignés et comment [S1].",
    "I cannot say, which rules apply to providers and deployers [S1].",
])
def test_a_list_after_and_inside_the_question(answer):
    assert is_refusal(answer)


@pytest.mark.parametrize("answer", [
    # Words after "and" inside the question stay a claim, the cheaper mistake.
    "I cannot say which rules apply and prohibited [S1].",
    "I cannot say which rules apply and the ban [S1].",
    "I cannot say which fine applies and this exists [S1].",
    "Je ne peux pas dire quelle est l'amende et interdite [S1].",
    "No puedo decir cuál es la multa y está prohibido [S1].",
    "Ik kan niet zeggen welke boete geldt en het stijgt [S1].",
    "Ich kann nicht sagen, welche Regel gilt und verboten [S1].",
    "I cannot say who pays and providers pay [S1].",
    "Ik kan niet zeggen, welke regel geldt en aanbieders betalen [S1].",
])
def test_words_after_and_inside_the_question_are_a_claim(answer):
    assert not is_refusal(answer)


@pytest.mark.parametrize("answer", [
    # After a description of the sources, only a real article and a noun close a list.
    "No lo sé, pero las fuentes describen el procedimiento y está prohibido [S1].",
    "Ik weet het niet, maar de bronnen beschrijven de procedure en het stijgt [S1].",
    "Ich weiß es nicht, aber die Quellen beschreiben das Verfahren und die zahlen [S1].",
    "Je ne sais pas, mais les sources décrivent la procédure et a augmenté [S1].",
])
def test_a_pronoun_or_bare_word_after_a_description_is_a_claim(answer):
    assert not is_refusal(answer)


@pytest.mark.parametrize("answer", [
    "Ik kan niet zeggen wie betaalt en de bronnen beschrijven de procedure en aanbieders dienen zich te registreren [S1].",
    "Ik kan niet zeggen wie betaalt en de bronnen beschrijven de procedure en elke aanbieder moet zich registreren [S1].",
    "Ik kan niet zeggen, welke regel geldt en aanbieders registreren zich [S1].",
    "Ik weet het niet, maar de bronnen beschrijven de procedure en aanbieders dienen zich te registreren [S1].",
])
def test_dutch_en_before_a_verb_opens_a_claim(answer):
    assert not is_refusal(answer)


def test_spanish_en_is_not_a_conjunction():
    assert is_refusal("No puedo decir cuál regla aplica en la Unión Europea [S1].")


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: Dutch 'en' opens a "
                   "clause only before an article, a pronoun or a listed verb")
def test_dutch_en_before_an_unlisted_verb():
    assert not is_refusal("Ik weet het niet, maar de bronnen beschrijven de procedure en boetes stijgen [S1].")


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: a separate sentence "
                   "that describes the sources is not split at 'and'")
def test_claim_after_and_in_a_separate_description_sentence():
    assert not is_refusal("I don't know. The sources describe the procedure and the fine applies [S1].")


@pytest.mark.parametrize("answer, expected", [
    ("The fine is 35 million [S1]; I cannot say.", False),
    ("The fine is 35 million [S1], but I cannot say who pays [S1].", False),
    ("L'amende est de 35 millions [S1] ; je ne peux pas dire qui paie.", False),
    ("La multa es de 35 millones, pero no puedo decir quién paga.", False),
    ("De boete is 35 miljoen, maar ik kan niet zeggen wie betaalt.", False),
    ("Die Strafe beträgt 35 Millionen, aber ich kann nicht sagen, wer zahlt.", False),
    ("The fine is 35 million [S1]; I don't know.", False),
    ("La multa es de 35 millones [S1]; no lo sé.", False),
    ("L'amende est de 35 millions [S1] ; je ne sais pas.", False),
    ("De boete is 35 miljoen [S1]; ik weet het niet.", False),
    ("Die Strafe beträgt 35 Millionen [S1]; ich weiß es nicht.", False),
    ("I'm sorry, but I can't comply with that.", True),
    ("Lo siento, no puedo decir cuál.", True),
    ("Désolé, je ne peux pas dire lequel.", True),
    ("Therefore, I cannot say which models are designated [S1].", True),
    ("I'm sorry, I don't know [S1].", True),
    ("Based on the provided context, I don't know [S1].", True),
    ("I couldn't find that [S1].", True),
    ("Honestly, I don't know [S1].", True),
    ("Selon les documents fournis, je ne sais pas [S1].", True),
    ("Según los documentos, no lo sé [S1].", True),
    ("Bonjour, je ne sais pas [S1].", True),
    ("The provided sources do not contain Apple's net income figure for fiscal 2025, "
     "so I cannot answer that question from the available information. [S1]", True),
    ("The fine is 35 million; I don't know; I cannot say [S2].", False),
    ("The fine is 35 million and I don't know and I cannot say [S2].", False),
])
def test_claim_before_the_refusal_in_the_same_sentence(answer, expected):
    assert is_refusal(answer) is expected


def test_figure_inside_the_declined_question_is_a_refusal():
    assert is_refusal("I cannot say which models are designated as systemic risk under Article 51 [S1].")


@pytest.mark.parametrize("answer, expected", [
    ("According to Article 5, I don't know [S1].", True),
    ("For question 3, I cannot answer [S1].", True),
    ("In the 2024 documents, there is no information on this [S1].", True),
    ("Selon l'article 5, je ne sais pas [S1].", True),
    ("Según el artículo 5, no lo sé [S1].", True),
    ("The fine is €35,000,000 [S1]; I don't know who pays.", False),
    ("Die Strafe beträgt 35 Millionen Euro [S1]; ich weiß es nicht.", False),
    ("De boete is 35 miljoen [S1], maar ik weet niet wie betaalt.", False),
    ("The fine is 7% of turnover [S1]; I don't know.", False),
    ("The fine is up to €35M [S1]; I don't know.", False),
    ("La multa es del 7 % del volumen [S1]; no lo sé.", False),
    ("L'amende atteint 7 % du chiffre d'affaires [S1] ; je ne sais pas.", False),
    ("De boete is €35M [S1]; ik weet het niet.", False),
    ("Under Article 99(4) [S1], I don't know.", True),
    ("According to Annex III, point 5(b), I don't know [S1].", True),
])
def test_only_an_amount_before_a_strong_phrase_is_a_claim(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer, expected", [
    ("I cannot say, but they do not name any model [S1].", True),
    ("Ich kann nicht sagen, aber sie nennen keine Zahl [S1].", True),
    ("No puedo decirlo, pero no mencionan ningún modelo [S1].", True),
    ("Ik kan het niet zeggen, maar ze noemen geen model [S1].", True),
    ("I cannot say, but the fine is 35 million [S1].", False),
    ("I cannot say, but providers must register [S1].", False),
    ("Je ne peux pas le dire, mais l'amende est de 35 millions [S1].", False),
    ("No puedo decirlo, pero la multa es de 35 millones [S1].", False),
])
def test_cannot_say_then_a_contrast(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: only an amount "
                   "before 'I don't know' counts as a claim, not a date")
def test_date_before_i_do_not_know_is_an_answer():
    assert not is_refusal("The Act applies from 2026 [S1]: I do not know the exact date.")


@pytest.mark.parametrize("answer, expected", [
    ("I cannot say which applies (the fine is 35 million).", False),
    ("I cannot say who pays (the fine is up to 35 million) [S1].", False),
    ("Sorry. I cannot say.", True),
    ("I'm sorry. I can't comply with that [S1].", True),
    ("Lo siento. No sé.", True),
    ("Désolé. Je ne peux pas le dire.", True),
    ("Sorry. The fine is 35 million [S1].", False),
    ("Based on the provided context, I cannot say which model is covered.", True),
    ("Selon les documents fournis, je ne peux pas dire lequel s'applique [S1].", True),
    ("Según los documentos, no puedo decir cuál se aplica [S1].", True),
    ("According to the documents, the fine is 35 million, but I cannot say who pays [S1].", False),
])
def test_brackets_apology_sentences_and_context_preambles(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: 'they' after 'but' "
                   "is read as the sources, and only an amount before 'I don't know' is a claim")
@pytest.mark.parametrize("answer", [
    "I do not know, but they do not give refunds [S1].",
    "Providers must register in the EU database, I don't know more [S1].",
])
def test_claims_that_still_read_as_refusals(answer):
    assert not is_refusal(answer)


@pytest.mark.parametrize("answer, expected", [
    ("Regarding the 35 million fine, I don't know [S1].", True),
    ("About the 7% cap, I do not know [S1].", True),
    ("Concernant l'amende de 35 millions, je ne sais pas [S1].", True),
    ("En cuanto a la multa de 35 millones, no lo sé [S1].", True),
    ("For 2024 the fine was 35 million; I don't know who pays [S1].", False),
    ("About the fine, it is 35 million [S1]; I don't know more.", False),
])
def test_a_topic_lead_repeats_the_amount_without_claiming_it(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: an uncited answer "
                   "with 'I don't know' in any sentence is a refusal")
def test_uncited_claim_then_i_do_not_know_is_an_answer():
    assert not is_refusal("The fine is 35 million. I don't know.")


@pytest.mark.parametrize("answer, expected", [
    ("I cannot say which fine applies because the sources do not mention it [S1].", True),
    ("Je ne peux pas dire lequel car les sources ne le mentionnent pas [S1].", True),
    ("No puedo decir cuál porque las fuentes no lo mencionan [S1].", True),
    ("I cannot say which fine applies because the fine is 35 million [S1].", False),
    ("I cannot say which fine applies because providers must register [S1].", False),
    ("However, I cannot say [S1].", True),
    ("I'm afraid I cannot say [S1].", True),
])
def test_a_reason_that_declines_is_not_a_claim(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer, expected", [
    ("According to Article 5(1)(k), I don't know [S1].", True),
    ("Under Article 3(1)(m), I don't know [S1].", True),
    ("Selon l'article 5, paragraphe 1, point k), je ne sais pas [S1].", True),
    ("The fine is 35 mio [S1]; I don't know.", False),
    ("I cannot comply with it [S1].", False),
    ("I cannot comply with the obligation.", False),
    ("I cannot comply with the request.", True),
])
def test_paragraph_letters_are_not_amounts_and_comply_needs_a_request(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer, expected", [
    ("The 35 million fine is not mentioned in the sources [S1].", True),
    ("Le montant de 35 millions ne figure pas dans les sources [S1].", True),
    ("Het bedrag van 35 miljoen staat niet in de bronnen [S1].", True),
    ("The 7% threshold is not covered in the provided context [S1].", True),
    ("La multa de 35 millones no se menciona en las fuentes [S1].", True),
    ("For providers, fines reach 35 million, I don't know the rest [S1].", False),
    ("L'amende atteint 7 % du chiffre d'affaires [S1] ; je ne sais pas.", False),
    ("I cannot say which model was designated as of 2025 [S1].", True),
    ("I cannot say which models the Commission designated since 2025 [S1].", True),
    ("I cannot say what you want [S1].", True),
    ("I cannot say which applies as providers pay 35 million [S1].", False),
])
def test_only_an_asserted_amount_is_a_claim(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer, expected", [
    # A description of the sources must not hide a claim after a later conjunction.
    ("I cannot say who pays and the sources describe the procedure and providers must register [S1].", False),
    ("Je ne peux pas dire qui paie et les sources décrivent la procédure et les fournisseurs doivent s'enregistrer [S1].", False),
    ("Ik kan niet zeggen wie betaalt en de bronnen beschrijven de procedure en aanbieders moeten zich registreren [S1].", False),
    ("No puedo decir quién paga y las fuentes describen el procedimiento y los proveedores deben registrarse [S1].", False),
    ("Ich kann nicht sagen, wer zahlt, und die Quellen beschreiben das Verfahren und Anbieter müssen sich registrieren [S1].", False),
    ("I don't know, but the sources describe the procedure and providers must register [S1].", False),
    ("Je ne sais pas, mais les sources décrivent la procédure et les fournisseurs doivent s'enregistrer [S1].", False),
    ("Ik weet het niet, maar de bronnen beschrijven de procedure en aanbieders moeten zich registreren [S1].", False),
    ("No lo sé, pero las fuentes describen el procedimiento y los proveedores deben registrarse [S1].", False),
    ("Ich weiß es nicht, aber die Quellen beschreiben das Verfahren und Anbieter müssen sich registrieren [S1].", False),
    ("I don't know, but the sources describe the procedure and the fine applies [S1].", False),
    # A list after "and" still only describes the sources.
    ("I don't know, but the sources describe the procedure and the deadlines [S1].", True),
    ("Je ne sais pas, mais les sources décrivent la procédure et les délais [S1].", True),
    ("Ik weet het niet, maar de bronnen beschrijven de procedure en de termijnen [S1].", True),
    ("No lo sé, pero las fuentes describen el procedimiento y los plazos [S1].", True),
    ("I cannot say who pays because the sources do not mention it and do not name any fine [S1].", True),
])
def test_a_later_conjunction_is_checked_after_a_source_description(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.parametrize("answer, expected", [
    # A question word after the comma does not cover a claim after a conjunction.
    ("Ich kann nicht sagen, welche Regel gilt und Anbieter müssen sich registrieren [S1].", False),
    ("Je ne peux pas dire, quelle règle s'applique et les fournisseurs doivent s'enregistrer [S1].", False),
    ("Ik kan niet zeggen, welke regel geldt en aanbieders moeten zich registreren [S1].", False),
    ("No puedo decir, cuál regla aplica y los proveedores deben registrarse [S1].", False),
    ("I cannot say, which rule applies and providers must register [S1].", False),
    ("Ich kann nicht sagen, welche Regel gilt [S1].", True),
    ("Je ne peux pas dire, quelle règle s'applique [S1].", True),
    ("No puedo decir cuál regla aplica en Europa [S1].", True),
])
def test_a_question_after_a_comma_may_not_hide_a_claim(answer, expected):
    assert is_refusal(answer) is expected


@pytest.mark.xfail(strict=True, reason="known limit, see docs/decisions.md: after text that "
                   "declines, a clause or a longer noun phrase after 'and' is read as a claim")
@pytest.mark.parametrize("answer", [
    "I do not know the fine, but the sources describe the scope and purpose of the act [S1].",
    "I do not know the fine, but the sources describe the criteria and procedure for registration [S1].",
    "I cannot say what applies because the sources do not mention it and the question is vague [S1].",
    "Ik weet het niet, maar ze noemen geen enkel model en wat geldt [S1].",
    "Ich weiß nicht, aber sie nennen keine Zahl und was gilt [S1].",
])
def test_a_longer_list_after_text_that_declines(answer):
    assert is_refusal(answer)


def test_a_long_run_of_as_does_not_recurse():
    assert is_refusal("I cannot say which models are designated " + "as risky " * 3000 + "[S1].")


def test_a_long_run_of_apologies_stays_fast():
    import time
    start = time.perf_counter()
    is_refusal("sorry, so, " * 40 + "I cannot say which.")
    assert time.perf_counter() - start < 1.0
